#!/usr/bin/env python3
"""Task2 baseline inference with Qwen3-Omni using local vLLM.

Reads the official question/options JSONL and a wav.scp, runs local batched
vLLM inference, and writes the Codabench-required submission:

submission.zip
|-- hyp.txt

hyp.txt line format:
<sessionid> <questionid> <your_answer>
"""

from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from task2_inference_common import (
    CHOICES,
    VoteRequest,
    add_common_inference_arguments,
    add_legacy_api_arguments,
    append_jsonl,
    batched,
    build_prediction_record,
    collect_votes,
    create_vllm_engine,
    generate_with_vllm,
    load_mono_audio,
    make_output_paths,
    make_zip,
    validate_inference_args,
    write_hyp,
)

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable=None, **kwargs):
        return iterable


AUDIO_EXTS = (".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg")
AUDIO_TEMPLATE_PLACEHOLDER = "__local_audio__"
DEFAULT_TASK1_PREDICTIONS = Path(__file__).resolve().parents[1] / "data" / "task1_predictions.jsonl"
QWEN3_OMNI_MM_PROCESSOR_KWARGS = {"use_audio_in_video": True}
TASK2_PROMPT_INSTRUCTION_TEMPLATE = (
    "The lines above are an automatic transcript of the complete audio recording, "
    "with absolute timestamps and speaker labels. The transcript was generated "
    "by a model and may contain errors; rely on the audio itself, using the "
    "transcript only to help locate relevant parts.\n\n"
    "Answer the following single-choice question based on the complete audio, "
    "the time markers, and the automatic transcript. If the question contains "
    "timestamps, first locate the corresponding time range in the audio and "
    "transcript. Put the final answer option in \\boxed{}."
)
LANGUAGE_NAMES = (
    "English",
    "French",
    "German",
    "Italian",
    "Japanese",
    "Korean",
    "Portuguese",
    "Russian",
    "Spanish",
    "Tagalog",
    "Thai",
    "Turkish",
    "Urdu",
    "Vietnamese",
)


@dataclass
class Question:
    session_id: str
    question_id: str
    question_stem: str
    options: List[dict]


@dataclass(frozen=True)
class Task1Segment:
    start: float
    end: float
    speaker: str
    text: str


@dataclass(frozen=True)
class Task1Prediction:
    session_id: str
    wav: Optional[str]
    audio_duration: Optional[float]
    segments: List[Task1Segment]


@dataclass
class InferenceData:
    questions: List[Question]
    wav_map: Dict[str, Path]
    task1_predictions: Dict[str, Task1Prediction]
    finished: Dict[str, dict]
    records: Dict[str, dict]
    pending: List[Tuple[Question, Path]]


def read_questions(path: Path) -> List[Question]:
    questions: List[Question] = []
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            questions.append(
                Question(
                    session_id=str(item["session_id"]),
                    question_id=str(item["question_id"]),
                    question_stem=str(item["question_stem"]),
                    options=list(item["options"]),
                )
            )
    if not questions:
        raise ValueError(f"No questions found in {path}")
    return questions


def normalize_session_id(value: str) -> str:
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", value).strip("_")


def derive_session_id_from_path(path: str) -> str:
    """Derive official session id from an eval wav path."""

    p = Path(path)
    stem = p.stem
    parts = [part for part in p.parts if part not in ("/", "\\")]
    lowered = [part.lower() for part in parts]

    def has(*needles: str) -> bool:
        return all(any(needle.lower() in item for item in lowered) for needle in needles)

    if has("english", "american"):
        return f"English_American_{stem}"
    if has("english", "australian"):
        return f"English_Australian_{stem}"
    if has("english", "british"):
        return f"English_British_{stem}"
    if has("english", "filipino"):
        return f"English_Filipino_{stem}"
    if has("english", "indian"):
        return f"English_Indian_{stem}"
    if has("french", "canada"):
        return f"French_Canada_{stem}"
    if has("portuguese", "brazil"):
        return f"Portuguese_Brazil_{stem}"
    if has("spanish", "mexico"):
        return f"Spanish_Mexico_{stem}"

    language_map = {
        "english": "English",
        "french": "French",
        "german": "German",
        "italian": "Italian",
        "japanese": "Japanese",
        "korean": "Korean",
        "portuguese": "Portuguese",
        "russian": "Russian",
        "spanish": "Spanish",
        "tagalog": "Tagalog",
        "thai": "Thai",
        "turkish": "Turkish",
        "urdu": "Urdu",
        "vietnamese": "Vietnamese",
    }
    for key, official in language_map.items():
        if any(key in item for item in lowered):
            return f"{official}_{stem}"

    return normalize_session_id(stem)


def clean_scp_token(value: str) -> str:
    return value.strip().strip('"').strip("'")


def looks_like_audio_path(value: str) -> bool:
    clean = clean_scp_token(value)
    lower = clean.lower().split("?", 1)[0].split("#", 1)[0]
    return lower.endswith(AUDIO_EXTS)


def parse_wav_scp_line(line: str) -> Tuple[str, Path]:
    """Parse common wav.scp variants: utt path [extra] or path [extra]."""

    parts = [clean_scp_token(part) for part in line.split()]
    if not parts:
        raise ValueError("empty wav.scp line")

    audio_index = next(
        (index for index, part in enumerate(parts) if looks_like_audio_path(part)),
        None,
    )
    if audio_index is None:
        if len(parts) == 1:
            return Path(parts[0]).stem, Path(parts[0])
        return parts[0], Path(parts[1])

    wav = Path(parts[audio_index])
    if audio_index == 0:
        utt = wav.stem
    else:
        utt = parts[0]
    return utt, wav


def read_wav_scp(path: Path) -> Dict[str, Path]:
    mapping: Dict[str, Path] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            utt, wav = parse_wav_scp_line(line)

            candidates = {
                normalize_session_id(utt),
                normalize_session_id(Path(str(wav)).stem),
                derive_session_id_from_path(str(wav)),
            }
            for session_id in candidates:
                mapping[session_id] = wav
    if not mapping:
        raise ValueError(f"No audio entries found in {path}")
    return mapping


def parse_task1_speaker(value) -> str:
    raw = str(value).strip()
    if not raw:
        return "Speaker_1"
    try:
        return f"Speaker_{int(raw) + 1}"
    except Exception:
        pass

    match = re.fullmatch(r"speaker[_-]?(\d+)", raw, flags=re.IGNORECASE)
    if match:
        number = int(match.group(1))
        if number == 0:
            number = 1
        return f"Speaker_{number}"

    return raw


def task1_segments_from_record(record: dict) -> List[Task1Segment]:
    segments: List[Task1Segment] = []
    for index, item in enumerate(record.get("segments", [])):
        try:
            start = float(item.get("start", item.get("start_time", 0.0)))
            end = float(item.get("end", item.get("end_time", start)))
        except Exception:
            continue
        if end <= start:
            continue
        text = " ".join(str(item.get("text", item.get("words", ""))).split())
        if not text:
            continue
        segments.append(
            Task1Segment(
                start=start,
                end=end,
                speaker=parse_task1_speaker(item.get("speaker", 0)),
                text=text,
            )
        )
    return sorted(segments, key=lambda seg: (seg.start, seg.end, seg.speaker))


def task1_keys_for_record(record: dict, fallback_index: int) -> List[str]:
    raw_values = [
        record.get("session_id"),
        record.get("utt"),
        record.get("id"),
    ]
    wav = record.get("wav") or record.get("audio_path") or record.get("audio")
    if wav:
        raw_values.extend([Path(str(wav)).stem, derive_session_id_from_path(str(wav))])

    keys = []
    for value in raw_values:
        if value is None:
            continue
        normalized = normalize_session_id(str(value))
        if normalized and normalized not in keys:
            keys.append(normalized)
    if not keys:
        keys.append(f"task1_record_{fallback_index:06d}")
    return keys


def read_task1_predictions(path: Path) -> Dict[str, Task1Prediction]:
    mapping: Dict[str, Task1Prediction] = {}
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            keys = task1_keys_for_record(item, line_num)
            segments = task1_segments_from_record(item)
            try:
                audio_duration = float(item["audio_duration"]) if item.get("audio_duration") is not None else None
            except Exception:
                audio_duration = None
            prediction = Task1Prediction(
                session_id=keys[0],
                wav=str(item.get("wav") or item.get("audio_path") or item.get("audio") or "") or None,
                audio_duration=audio_duration,
                segments=segments,
            )
            for key in keys:
                mapping[key] = prediction
    if not mapping:
        raise ValueError(f"No Task1 prediction records found in {path}")
    return mapping


def load_finished(path: Path) -> Dict[str, dict]:
    done: Dict[str, dict] = {}
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
            except Exception:
                continue
            key = f"{item.get('session_id')}::{item.get('question_id')}"
            pred = item.get("pred")
            if pred in CHOICES and not item.get("error"):
                done[key] = item
    return done


def prepare_inference_data(
    args: argparse.Namespace,
    predictions_path: Path,
    require_task1: bool,
) -> InferenceData:
    """Load inputs, apply resume/limit options, and validate session coverage."""

    questions = read_questions(Path(args.questions))
    if args.shuffle:
        random.Random(args.seed).shuffle(questions)
    if args.limit > 0:
        questions = questions[: args.limit]

    wav_map = read_wav_scp(Path(args.wav_scp))
    task1_predictions: Dict[str, Task1Prediction] = {}
    if args.task1_predictions:
        task1_path = Path(args.task1_predictions)
        if task1_path.exists():
            task1_predictions = read_task1_predictions(task1_path)
        elif getattr(args, "allow_missing_task1_predictions", False):
            print(f"[WARN] Task1 predictions not found: {task1_path}", flush=True)
        else:
            raise FileNotFoundError(f"Task1 predictions not found: {task1_path}")

    finished = load_finished(predictions_path) if args.resume else {}
    if args.resume:
        finished = {
            key: value
            for key, value in finished.items()
            if len(value.get("votes", [])) >= args.num_votes
        }

    records = dict(finished)
    pending: List[Tuple[Question, Path]] = []
    missing_audio = []
    missing_task1 = []
    for question in questions:
        key = f"{question.session_id}::{question.question_id}"
        if key in records:
            continue

        wav_path = wav_map.get(question.session_id)
        if wav_path is None:
            missing_audio.append(question.session_id)
            continue
        if args.task1_predictions and question.session_id not in task1_predictions:
            missing_task1.append(question.session_id)
            if require_task1:
                continue
        pending.append((question, wav_path))

    if missing_audio:
        raise RuntimeError(_missing_sessions_message("audio", missing_audio))
    if missing_task1:
        message = _missing_sessions_message("Task1 predictions", missing_task1)
        if getattr(args, "allow_missing_task1_predictions", False):
            print(f"[WARN] {message}", flush=True)
        else:
            raise RuntimeError(message)

    return InferenceData(
        questions=questions,
        wav_map=wav_map,
        task1_predictions=task1_predictions,
        finished=finished,
        records=records,
        pending=pending,
    )


def _missing_sessions_message(kind: str, session_ids: Sequence[str]) -> str:
    unique = sorted(set(session_ids))
    suffix = " ..." if len(unique) > 20 else ""
    return f"Missing {kind} for session ids: {', '.join(unique[:20])}{suffix}"


def language_from_session_id(session_id: str) -> str:
    normalized = session_id.replace("-", "_").lower()
    for language in LANGUAGE_NAMES:
        if normalized.startswith(language.lower() + "_") or normalized == language.lower():
            return language
    return "multilingual"


def format_task1_time(seconds: float) -> str:
    return f"{max(0.0, seconds):.2f}s"


def task1_prompt_chunks(
    prediction: Task1Prediction,
    chunk_sec: float,
) -> List[Tuple[float, float, List[Task1Segment]]]:
    segments = prediction.segments
    if not segments:
        return []

    if chunk_sec <= 0:
        return [(seg.start, seg.end, [seg]) for seg in segments]

    max_segment_end = max(seg.end for seg in segments)
    duration = prediction.audio_duration or max_segment_end
    duration = max(duration, max_segment_end)
    chunks: List[Tuple[float, float, List[Task1Segment]]] = []
    start = 0.0
    while start < duration:
        end = min(duration, start + chunk_sec)
        chunk_segments = [
            seg
            for seg in segments
            if start <= seg.start < end
        ]
        if chunk_segments:
            chunks.append((start, end, chunk_segments))
        start = end
    return chunks


def format_task1_prompt_context(
    prediction: Task1Prediction,
    chunk_sec: float,
    max_chars: int,
) -> str:
    del chunk_sec
    lines = [
        f"[{format_task1_time(seg.start)}-{format_task1_time(seg.end)}] "
        f"{seg.speaker}: {seg.text}"
        for seg in prediction.segments
    ]
    context = "\n".join(lines) if lines else "[missing]"
    if max_chars > 0 and len(context) > max_chars:
        context = context[:max_chars].rstrip() + "\n[TRUNCATED]"
    return context


def format_task2_prompt_instruction(chunk_sec: float) -> str:
    del chunk_sec
    return TASK2_PROMPT_INSTRUCTION_TEMPLATE


def format_question(
    question: Question,
    task1_prediction: Optional[Task1Prediction] = None,
    task1_chunk_sec: float = 30.0,
    max_task1_context_chars: int = 120000,
) -> str:
    lines = [
        (
            format_task1_prompt_context(
                task1_prediction,
                chunk_sec=task1_chunk_sec,
                max_chars=max_task1_context_chars,
            )
            if task1_prediction is not None
            else "[missing]"
        ),
        "",
        format_task2_prompt_instruction(task1_chunk_sec),
        "",
        "question:",
        question.question_stem.strip(),
    ]
    for option in question.options:
        label = str(option.get("label", "")).strip().upper()
        text = str(option.get("text", "")).strip()
        lines.append(f"{label}. {text}")
    return "\n".join(lines)


def audio_url_for(path: Path, server_audio_root: Optional[str], local_audio_root: Optional[str]) -> str:
    resolved = path
    if server_audio_root and local_audio_root:
        try:
            rel = path.resolve().relative_to(Path(local_audio_root).resolve())
            resolved = Path(server_audio_root) / rel
        except Exception:
            resolved = path
    return resolved.resolve().as_uri()


def qwen3_omni_messages(
    question: Question,
    task1_prediction: Optional[Task1Prediction],
    task1_chunk_sec: float,
    max_task1_context_chars: int,
) -> List[dict]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": AUDIO_TEMPLATE_PLACEHOLDER},
                {
                    "type": "text",
                    "text": format_question(
                        question,
                        task1_prediction=task1_prediction,
                        task1_chunk_sec=task1_chunk_sec,
                        max_task1_context_chars=max_task1_context_chars,
                    ),
                },
            ],
        }
    ]


def load_qwen3_omni_processor(model: str, trust_remote_code: bool = True):
    """Load the official Qwen3-Omni processor when available."""

    def _from_pretrained(processor_cls):
        try:
            return processor_cls.from_pretrained(model, trust_remote_code=trust_remote_code)
        except TypeError:
            return processor_cls.from_pretrained(model)

    try:
        from transformers import Qwen3OmniMoeProcessor

        return _from_pretrained(Qwen3OmniMoeProcessor)
    except Exception:
        pass

    try:
        from transformers import AutoProcessor

        return _from_pretrained(AutoProcessor)
    except Exception:
        return None


def apply_qwen3_omni_chat_template(messages: List[dict], processor=None, tokenizer=None) -> Optional[str]:
    for template_owner in (processor, tokenizer):
        if template_owner is None or not hasattr(template_owner, "apply_chat_template"):
            continue
        try:
            return template_owner.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            continue
    return None


def format_local_vllm_prompt(
    question: Question,
    task1_prediction: Optional[Task1Prediction],
    task1_chunk_sec: float,
    max_task1_context_chars: int,
    processor=None,
    tokenizer=None,
) -> str:
    """Build the Qwen3-Omni chat prompt used by vLLM offline inference."""

    messages = qwen3_omni_messages(
        question,
        task1_prediction=task1_prediction,
        task1_chunk_sec=task1_chunk_sec,
        max_task1_context_chars=max_task1_context_chars,
    )
    templated_prompt = apply_qwen3_omni_chat_template(messages, processor=processor, tokenizer=tokenizer)
    if templated_prompt is not None:
        return templated_prompt

    user_text = format_question(
        question,
        task1_prediction=task1_prediction,
        task1_chunk_sec=task1_chunk_sec,
        max_task1_context_chars=max_task1_context_chars,
    )
    return (
        "<|im_start|>user\n"
        "<audio>\n"
        f"{user_text}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


load_audio_for_vllm = load_mono_audio


class Qwen3LocalVllmClient:
    """Local vLLM engine wrapper for batched Qwen3-Omni inference."""

    def __init__(
        self,
        args: argparse.Namespace,
        task1_predictions: Dict[str, Task1Prediction],
    ) -> None:
        self.args = args
        self.llm = create_vllm_engine(args, mm_audio_limit=1)
        self.processor = load_qwen3_omni_processor(args.model, trust_remote_code=args.trust_remote_code)
        self.tokenizer = self.llm.get_tokenizer() if hasattr(self.llm, "get_tokenizer") else None
        self.prompt_cache: Dict[str, str] = {}
        self.task1_predictions = task1_predictions

    def task1_prediction_for(self, question: Question) -> Optional[Task1Prediction]:
        return self.task1_predictions.get(question.session_id)

    def format_user_text(self, question: Question) -> str:
        return format_question(
            question,
            task1_prediction=self.task1_prediction_for(question),
            task1_chunk_sec=self.args.task1_prompt_chunk_sec,
            max_task1_context_chars=self.args.max_task1_context_chars,
        )

    def format_prompt(self, question: Question) -> str:
        key = f"{question.session_id}::{question.question_id}"
        if key not in self.prompt_cache:
            self.prompt_cache[key] = format_local_vllm_prompt(
                question,
                task1_prediction=self.task1_prediction_for(question),
                task1_chunk_sec=self.args.task1_prompt_chunk_sec,
                max_task1_context_chars=self.args.max_task1_context_chars,
                processor=self.processor,
                tokenizer=self.tokenizer,
            )
        return self.prompt_cache[key]

    def generate_batch(self, requests: Sequence[VoteRequest]) -> List[str]:
        audio_cache = {}
        prompts = []
        for request in requests:
            wav_key = str(request.wav_path.resolve())
            if wav_key not in audio_cache:
                audio_cache[wav_key] = load_audio_for_vllm(request.wav_path)

            prompts.append(
                {
                    "prompt": self.format_prompt(request.question),
                    "multi_modal_data": {"audio": audio_cache[wav_key]},
                    "mm_processor_kwargs": dict(QWEN3_OMNI_MM_PROCESSOR_KWARGS),
                }
            )
        return generate_with_vllm(self.llm, prompts, requests, self.args)


def infer_batch_local(
    client: Qwen3LocalVllmClient,
    batch: Sequence[Tuple[Question, Path]],
    args: argparse.Namespace,
) -> List[dict]:
    votes_by_key = collect_votes(client, batch, args)
    records: List[dict] = []
    for question, wav_path in batch:
        key = f"{question.session_id}::{question.question_id}"
        records.append(
            build_prediction_record(
                question,
                wav_path,
                votes_by_key[key],
                args.fallback_answer,
                prompt_text=client.format_user_text(question),
                local_vllm_prompt=client.format_prompt(question),
            )
        )
    return records


def dump_question_audio_map(
    path: Path,
    questions: Sequence[Question],
    wav_map: Dict[str, Path],
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for question in questions:
            wav = wav_map.get(question.session_id)
            item = {
                "session_id": question.session_id,
                "question_id": question.question_id,
                "wav": str(wav) if wav is not None else None,
                "audio_url": (
                    audio_url_for(
                        wav,
                        server_audio_root=args.server_audio_root,
                        local_audio_root=args.local_audio_root,
                    )
                    if wav is not None
                    else None
                ),
                "question_stem": question.question_stem,
                "options": question.options,
            }
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def model_input_record(
    question: Question,
    wav_path: Path,
    task1_predictions: Dict[str, Task1Prediction],
    args: argparse.Namespace,
) -> dict:
    task1_prediction = task1_predictions.get(question.session_id)
    prompt_text = format_question(
        question,
        task1_prediction=task1_prediction,
        task1_chunk_sec=args.task1_prompt_chunk_sec,
        max_task1_context_chars=args.max_task1_context_chars,
    )
    local_vllm_prompt = format_local_vllm_prompt(
        question,
        task1_prediction=task1_prediction,
        task1_chunk_sec=args.task1_prompt_chunk_sec,
        max_task1_context_chars=args.max_task1_context_chars,
        tokenizer=None,
    )
    return {
        "session_id": question.session_id,
        "question_id": question.question_id,
        "wav": str(wav_path),
        "audio_placeholder": AUDIO_TEMPLATE_PLACEHOLDER,
        "prompt": prompt_text,
        "local_vllm_prompt_without_tokenizer": local_vllm_prompt,
    }


def print_model_input_preview(records: Sequence[dict]) -> None:
    for index, item in enumerate(records, 1):
        print(f"\n=== MODEL INPUT {index}/{len(records)} ===")
        print(f"session_id: {item['session_id']}")
        print(f"question_id: {item['question_id']}")
        print(f"wav: {item['wav']}")
        print("--- prompt text ---")
        print(item["prompt"])
        print("--- local vLLM prompt without tokenizer ---")
        print(item["local_vllm_prompt_without_tokenizer"])


def dump_model_inputs(
    path: Path,
    items: Sequence[Tuple[Question, Path]],
    task1_predictions: Dict[str, Task1Prediction],
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for question, wav_path in items:
            record = model_input_record(question, wav_path, task1_predictions, args)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task2 Qwen3-Omni local vLLM baseline inference.")
    add_common_inference_arguments(parser, DEFAULT_TASK1_PREDICTIONS)
    parser.add_argument(
        "--allow-missing-task1-predictions",
        action="store_true",
        help="Continue with a placeholder transcript when a Task2 session is missing from --task1-predictions.",
    )
    parser.add_argument(
        "--task1-prompt-chunk-sec",
        type=float,
        default=30.0,
        help="Deprecated compatibility option; transcripts are now printed as plain timestamped lines.",
    )
    parser.add_argument(
        "--max-task1-context-chars",
        type=int,
        default=120000,
        help="Truncate the Task1 transcript section to this many characters. 0 disables truncation.",
    )
    parser.add_argument("--temperature", type=float, default=0.0, help=argparse.SUPPRESS)
    parser.add_argument(
        "--dump-map",
        help="Optional JSONL path to dump question -> wav/audio_url mapping before inference.",
    )
    add_legacy_api_arguments(parser, show_audio_mapping=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    validate_inference_args(args)
    output = make_output_paths(args.out_dir)
    data = prepare_inference_data(args, output.predictions, require_task1=False)
    questions = data.questions
    wav_map = data.wav_map
    task1_predictions = data.task1_predictions
    finished = data.finished
    records = data.records
    pending = data.pending

    if args.dump_map:
        dump_path = Path(args.dump_map)
        dump_question_audio_map(dump_path, questions, wav_map, args)
        print(f"Question/audio mapping dump: {dump_path}", flush=True)

    if args.print_model_inputs > 0 or args.dump_model_inputs:
        preview_items = pending if pending else [
            (question, wav_map[question.session_id])
            for question in questions
            if question.session_id in wav_map
        ]
        if args.dump_model_inputs:
            dump_path = Path(args.dump_model_inputs)
            dump_model_inputs(dump_path, preview_items, task1_predictions, args)
            print(f"Model input dump: {dump_path}", flush=True)
        if args.print_model_inputs > 0:
            preview_records = [
                model_input_record(question, wav_path, task1_predictions, args)
                for question, wav_path in preview_items[: args.print_model_inputs]
            ]
            print_model_input_preview(preview_records)
        return 0

    print(
        f"Questions: {len(questions)}; finished: {len(finished)}; "
        f"pending: {len(pending)}; local_batch_size: {args.local_batch_size}; "
        f"votes/question: {args.num_votes}; temperatures: {args.vote_temperatures_list}; "
        f"send_seed: {args.send_seed}; tensor_parallel_size: {args.tensor_parallel_size}; "
        f"task1_records: {len(set(id(value) for value in task1_predictions.values()))}; "
        f"task1_prompt_chunk_sec: {args.task1_prompt_chunk_sec}"
    )

    if pending:
        client = Qwen3LocalVllmClient(args, task1_predictions)

        pending_batches = list(batched(pending, args.local_batch_size))
        for batch in tqdm(pending_batches, desc="Task2 Qwen3-Omni local vLLM"):
            batch_records = infer_batch_local(client, batch, args)
            for record in batch_records:
                key = f"{record['session_id']}::{record['question_id']}"
                records[key] = record
                append_jsonl(output.predictions, record)

    final_records = [records[f"{q.session_id}::{q.question_id}"] for q in questions]
    write_hyp(output.hypothesis, final_records)
    make_zip(output.submission, output.hypothesis)

    print(f"Prediction debug JSONL: {output.predictions}")
    print(f"Codabench hyp.txt     : {output.hypothesis}")
    print(f"Codabench submission  : {output.submission}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
