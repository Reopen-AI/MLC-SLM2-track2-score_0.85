#!/usr/bin/env python3
"""Task2 inference with full transcript first and timestamp-selected audio.

For each Task2 question this variant:

1. prints the complete Task1 timestamped speaker transcript at the front;
2. extracts timestamp ranges from the question stem;
3. crops only timestamp-selected audio clips around those ranges;
4. asks Qwen3-Omni to answer the multiple-choice question.

The output format and voting logic match the other Task2 vLLM scripts.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from infer_task2_qwen3_vllm import (
    AUDIO_TEMPLATE_PLACEHOLDER,
    DEFAULT_TASK1_PREDICTIONS,
    QWEN3_OMNI_MM_PROCESSOR_KWARGS,
    Question,
    Task1Prediction,
    apply_qwen3_omni_chat_template,
    format_task1_time,
    load_qwen3_omni_processor,
    prepare_inference_data,
)
from task2_inference_common import (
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
    write_jsonl,
)

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable=None, **kwargs):
        return iterable


TIMESTAMP_PROMPT_INSTRUCTION = (
    "Above is the complete timestamped speaker transcript, followed by "
    "timestamp-selected audio clips cropped from the complete recording. Each "
    "audio clip keeps its absolute time range from the original recording and "
    "corresponds to exactly one timestamp range mentioned in the question. "
    "The transcript was generated automatically and may contain errors; use the "
    "selected audio clips as timestamped evidence when listening to the original "
    "recording is useful, and use the transcript and time markers to locate the "
    "relevant content.\n\n"
    "Answer the following single-choice question based on the selected audio "
    "clips, the complete timestamped transcript, and the time markers. If the "
    "question contains timestamps, first inspect the corresponding audio clip "
    "or clips. Put the final answer option in \\boxed{}."
)

RANGE_PATTERNS = (
    re.compile(
        r"[\[\(\uff08]\s*(?P<start>\d{1,5}(?:\.\d+)?)\s*"
        r"(?:,|[-\u2013\u2014]|to|and|until|through|\u81f3|\u5230|\u548c)\s*"
        r"(?P<end>\d{1,5}(?:\.\d+)?)\s*[\]\)\uff09]",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:between|from|during|around|sa pagitan ng|mula(?:\s+sa)?)\s+"
        r"(?P<start>\d{1,5}(?:\.\d+)?)\s*"
        r"(?:and|to|until|through|at|hanggang|[-\u2013\u2014])\s*"
        r"(?P<end>\d{1,5}(?:\.\d+)?)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\b(?P<start>\d{1,5}\.\d+)\s*(?:[-\u2013\u2014]|to|until|through)\s*"
        r"(?P<end>\d{1,5}\.\d+)\b",
        flags=re.IGNORECASE,
    ),
)
SINGLE_TIMESTAMP_RE = re.compile(
    r"\b(?:at|around|near|sa|noong|time)\s+"
    r"(?P<point>\d{1,5}\.\d+)\b",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class TimeRange:
    start: float
    end: float
    source: str


@dataclass(frozen=True)
class AudioChunk:
    index: int
    start: float
    end: float
    audio: object
    sample_rate: int
    overlapping_ranges: Tuple[TimeRange, ...]


def format_question_block(question: Question) -> str:
    lines = ["question:", question.question_stem.strip()]
    for option in question.options:
        label = str(option.get("label", "")).strip().upper()
        text = str(option.get("text", "")).strip()
        lines.append(f"{label}. {text}")
    return "\n".join(lines)


def format_full_transcript(
    prediction: Task1Prediction,
    max_chars: int,
) -> str:
    lines = ["Complete timestamped automatic transcript with speaker labels:"]
    if prediction.segments:
        lines.extend(
            f"[{format_task1_time(seg.start)}-{format_task1_time(seg.end)}] "
            f"{seg.speaker}: {seg.text}"
            for seg in prediction.segments
        )
    else:
        lines.append("[missing]")

    context = "\n".join(lines)
    if max_chars > 0 and len(context) > max_chars:
        context = context[:max_chars].rstrip() + "\n[TRUNCATED]"
    return context


def duration_from_prediction(prediction: Task1Prediction) -> Optional[float]:
    candidates = []
    if prediction.audio_duration is not None:
        candidates.append(float(prediction.audio_duration))
    if prediction.segments:
        candidates.append(max(seg.end for seg in prediction.segments))
    return max(candidates) if candidates else None


def clean_time_range(start: float, end: float, source: str) -> Optional[TimeRange]:
    if end < 0:
        return None
    if end < start:
        start, end = end, start
    start = max(0.0, start)
    if end <= start:
        return None
    return TimeRange(start=start, end=end, source=source)


def extract_timestamp_ranges(question_stem: str, single_window_sec: float) -> List[TimeRange]:
    ranges: List[TimeRange] = []
    seen = set()

    def add(start_text: str, end_text: str, source: str) -> None:
        try:
            start = float(start_text)
            end = float(end_text)
        except Exception:
            return
        item = clean_time_range(start, end, source)
        if item is None:
            return
        key = (round(item.start, 3), round(item.end, 3))
        if key not in seen:
            seen.add(key)
            ranges.append(item)

    for pattern in RANGE_PATTERNS:
        for match in pattern.finditer(question_stem):
            add(match.group("start"), match.group("end"), match.group(0))

    for match in SINGLE_TIMESTAMP_RE.finditer(question_stem):
        try:
            point = float(match.group("point"))
        except Exception:
            continue
        if any(item.start <= point <= item.end for item in ranges):
            continue
        half = max(0.0, single_window_sec) / 2.0
        item = clean_time_range(point - half, point + half, match.group(0))
        if item is None:
            continue
        key = (round(item.start, 3), round(item.end, 3))
        if key not in seen:
            seen.add(key)
            ranges.append(item)

    return sorted(ranges, key=lambda item: (item.start, item.end))


def clamp_range(item: TimeRange, duration: float, pad_left: float, pad_right: float) -> Optional[TimeRange]:
    start = max(0.0, item.start - max(0.0, pad_left))
    end = min(duration, item.end + max(0.0, pad_right))
    if end <= start:
        return None
    return TimeRange(start=start, end=end, source=item.source)


def overlapping_ranges(
    start: float,
    end: float,
    ranges: Sequence[TimeRange],
) -> Tuple[TimeRange, ...]:
    return tuple(item for item in ranges if item.start < end and item.end > start)


def clip_label(index: int) -> str:
    if index < 1:
        raise ValueError("clip index must be >= 1")
    label = ""
    value = index
    while value:
        value -= 1
        label = chr(ord("A") + (value % 26)) + label
        value //= 26
    return label


def chunk_windows_for_ranges(
    ranges: Sequence[TimeRange],
    duration: float,
    args: argparse.Namespace,
) -> List[Tuple[float, float, Tuple[TimeRange, ...]]]:
    chunk_sec = float(args.chunk_sec)
    if chunk_sec <= 0:
        raise ValueError("--chunk-sec must be > 0")

    if not ranges:
        if args.no_timestamp_audio == "none":
            return []
        if args.no_timestamp_audio == "first":
            end = min(duration, chunk_sec)
            return [(0.0, end, tuple())] if end > 0 else []

        windows = []
        start = 0.0
        while start < duration:
            end = min(duration, start + chunk_sec)
            windows.append((start, end, tuple()))
            start = end
        return windows

    raw_windows: List[Tuple[float, float, Tuple[TimeRange, ...]]] = []
    for original in ranges:
        item = clamp_range(original, duration, args.pad_left, args.pad_right)
        if item is None:
            continue
        if args.snap_to_chunk_grid:
            start = int(item.start // chunk_sec) * chunk_sec
            end = min(duration, (int((item.end + chunk_sec - 1e-9) // chunk_sec)) * chunk_sec)
            if end <= start:
                end = min(duration, start + chunk_sec)
            raw_windows.append((start, end, (original,)))
        else:
            raw_windows.append((item.start, item.end, (original,)))

    windows = [item for item in raw_windows if item[1] > item[0]]
    if args.max_audio_chunks > 0 and len(windows) > args.max_audio_chunks:
        if not args.truncate_audio_chunks:
            raise ValueError(
                f"Question needs {len(windows)} audio clips, exceeding "
                f"--max-audio-chunks {args.max_audio_chunks}. Raise the limit or pass "
                "--truncate-audio-chunks."
            )
        windows = windows[: args.max_audio_chunks]
    return windows


def crop_audio_chunks(
    wav_path: Path,
    prediction: Task1Prediction,
    question: Question,
    args: argparse.Namespace,
) -> Tuple[List[AudioChunk], List[TimeRange]]:
    audio, sample_rate = load_mono_audio(wav_path)
    duration = max(len(audio) / float(sample_rate), duration_from_prediction(prediction) or 0.0)
    ranges = extract_timestamp_ranges(question.question_stem, args.single_timestamp_window_sec)
    windows = chunk_windows_for_ranges(ranges, duration, args)

    chunks: List[AudioChunk] = []
    total_samples = len(audio)
    for index, (start, end, overlap) in enumerate(windows, 1):
        start_sample = max(0, min(total_samples, int(start * sample_rate)))
        end_sample = max(start_sample + 1, min(total_samples, int(end * sample_rate + 0.999)))
        if start_sample >= total_samples:
            continue
        chunks.append(
            AudioChunk(
                index=index,
                start=start,
                end=min(end, total_samples / float(sample_rate)),
                audio=audio[start_sample:end_sample],
                sample_rate=sample_rate,
                overlapping_ranges=overlap,
            )
        )
    return chunks, ranges


def audio_chunk_header(chunk: AudioChunk) -> str:
    label = clip_label(chunk.index)
    ranges = ", ".join(
        f"[{format_task1_time(item.start)}-{format_task1_time(item.end)}]"
        for item in chunk.overlapping_ranges
    )
    suffix = f" for question range: {ranges}" if ranges else " no explicit question timestamp"
    return (
        f"Clip {label} "
        f"[{format_task1_time(chunk.start)}-{format_task1_time(chunk.end)}];{suffix}"
    )


def selected_ranges_text(ranges: Sequence[TimeRange]) -> str:
    if not ranges:
        return (
            "Question timestamp ranges extracted for audio cropping: none. "
            "No timestamp-selected audio clip is shown unless --no-timestamp-audio "
            "is set to first or full."
        )
    lines = ["Question timestamp ranges extracted for audio cropping:"]
    for item in ranges:
        lines.append(
            f"- [{format_task1_time(item.start)}-{format_task1_time(item.end)}] "
            f"from {item.source!r}"
        )
    return "\n".join(lines)


def format_user_text_preview(
    question: Question,
    prediction: Task1Prediction,
    chunks: Sequence[AudioChunk],
    ranges: Sequence[TimeRange],
    args: argparse.Namespace,
) -> str:
    lines = [
        format_full_transcript(prediction, args.max_task1_context_chars),
        "",
        selected_ranges_text(ranges),
        "",
    ]
    if chunks:
        for chunk in chunks:
            lines.append(audio_chunk_header(chunk))
            lines.append(f"[AUDIO_CLIP_{clip_label(chunk.index)}]")
            lines.append("")
    else:
        lines.append("[NO_TIMESTAMP_SELECTED_AUDIO_CLIPS]")
        lines.append("")

    lines.extend([TIMESTAMP_PROMPT_INSTRUCTION, "", format_question_block(question)])
    return "\n".join(lines)


def qwen3_omni_timestamp_messages(
    question: Question,
    prediction: Task1Prediction,
    chunks: Sequence[AudioChunk],
    ranges: Sequence[TimeRange],
    args: argparse.Namespace,
) -> List[dict]:
    content = [
        {
            "type": "text",
            "text": "\n\n".join(
                [
                    format_full_transcript(prediction, args.max_task1_context_chars),
                    selected_ranges_text(ranges),
                    "",
                ]
            ),
        }
    ]
    for chunk in chunks:
        content.append({"type": "text", "text": f"{audio_chunk_header(chunk)}\n"})
        content.append(
            {
                "type": "audio",
                "audio": f"{AUDIO_TEMPLATE_PLACEHOLDER}_{clip_label(chunk.index)}",
            }
        )
        content.append({"type": "text", "text": "\n\n"})

    if not chunks:
        content.append({"type": "text", "text": "[NO_TIMESTAMP_SELECTED_AUDIO_CLIPS]\n\n"})

    content.append(
        {
            "type": "text",
            "text": "\n".join([TIMESTAMP_PROMPT_INSTRUCTION, "", format_question_block(question)]),
        }
    )
    return [{"role": "user", "content": content}]


def format_local_vllm_prompt_timestamp(
    question: Question,
    prediction: Task1Prediction,
    chunks: Sequence[AudioChunk],
    ranges: Sequence[TimeRange],
    args: argparse.Namespace,
    processor=None,
    tokenizer=None,
) -> str:
    messages = qwen3_omni_timestamp_messages(question, prediction, chunks, ranges, args)
    templated_prompt = apply_qwen3_omni_chat_template(messages, processor=processor, tokenizer=tokenizer)
    if templated_prompt is not None:
        return templated_prompt

    parts = ["<|im_start|>user\n"]
    parts.append(format_full_transcript(prediction, args.max_task1_context_chars))
    parts.append("\n\n")
    parts.append(selected_ranges_text(ranges))
    parts.append("\n\n")
    if chunks:
        for chunk in chunks:
            parts.append(f"{audio_chunk_header(chunk)}\n<audio>\n\n")
    else:
        parts.append("[NO_TIMESTAMP_SELECTED_AUDIO_CLIPS]\n\n")
    parts.append(TIMESTAMP_PROMPT_INSTRUCTION)
    parts.append("\n\n")
    parts.append(format_question_block(question))
    parts.append("<|im_end|>\n<|im_start|>assistant\n")
    return "".join(parts)


def audio_payload(chunks: Sequence[AudioChunk]):
    payload = [(chunk.audio, chunk.sample_rate) for chunk in chunks]
    if not payload:
        return None
    return payload[0] if len(payload) == 1 else payload


def effective_audio_count(
    question: Question,
    prediction: Task1Prediction,
    args: argparse.Namespace,
) -> int:
    ranges = extract_timestamp_ranges(question.question_stem, args.single_timestamp_window_sec)
    range_duration = max((item.end + args.pad_right for item in ranges), default=0.0)
    duration = max(duration_from_prediction(prediction) or 0.0, range_duration)
    if duration <= 0:
        duration = args.default_audio_duration_sec
    if duration <= 0:
        duration = args.chunk_sec
    return len(chunk_windows_for_ranges(ranges, duration, args))


class Qwen3TimestampLocalVllmClient:
    def __init__(
        self,
        args: argparse.Namespace,
        task1_predictions: Dict[str, Task1Prediction],
        mm_audio_limit: int,
    ) -> None:
        self.llm = create_vllm_engine(args, mm_audio_limit)
        self.processor = load_qwen3_omni_processor(
            args.model,
            trust_remote_code=args.trust_remote_code,
        )
        self.tokenizer = self.llm.get_tokenizer() if hasattr(self.llm, "get_tokenizer") else None
        self.args = args
        self.task1_predictions = task1_predictions
        self.audio_cache: Dict[str, Tuple[List[AudioChunk], List[TimeRange]]] = {}
        self.prompt_cache: Dict[str, str] = {}
        self.preview_cache: Dict[str, str] = {}

    def task1_prediction_for(self, question: Question) -> Task1Prediction:
        prediction = self.task1_predictions.get(question.session_id)
        if prediction is None:
            raise KeyError(f"Missing Task1 prediction for {question.session_id}")
        return prediction

    def chunks_for(self, question: Question, wav_path: Path) -> Tuple[List[AudioChunk], List[TimeRange]]:
        key = f"{question.session_id}::{question.question_id}::{wav_path.resolve()}"
        if key not in self.audio_cache:
            self.audio_cache[key] = crop_audio_chunks(
                wav_path=wav_path,
                prediction=self.task1_prediction_for(question),
                question=question,
                args=self.args,
            )
        return self.audio_cache[key]

    def format_user_text(self, question: Question, wav_path: Path) -> str:
        key = f"{question.session_id}::{question.question_id}"
        if key not in self.preview_cache:
            chunks, ranges = self.chunks_for(question, wav_path)
            self.preview_cache[key] = format_user_text_preview(
                question,
                self.task1_prediction_for(question),
                chunks,
                ranges,
                self.args,
            )
        return self.preview_cache[key]

    def format_prompt(self, question: Question, wav_path: Path) -> str:
        key = f"{question.session_id}::{question.question_id}"
        if key not in self.prompt_cache:
            chunks, ranges = self.chunks_for(question, wav_path)
            self.prompt_cache[key] = format_local_vllm_prompt_timestamp(
                question,
                self.task1_prediction_for(question),
                chunks,
                ranges,
                self.args,
                processor=self.processor,
                tokenizer=self.tokenizer,
            )
        return self.prompt_cache[key]

    def generate_batch(self, requests: Sequence[VoteRequest]) -> List[str]:
        prompts = []
        for request in requests:
            chunks, _ = self.chunks_for(request.question, request.wav_path)
            prompt_item = {
                "prompt": self.format_prompt(request.question, request.wav_path),
            }
            payload = audio_payload(chunks)
            if payload is not None:
                prompt_item["multi_modal_data"] = {"audio": payload}
                prompt_item["mm_processor_kwargs"] = dict(QWEN3_OMNI_MM_PROCESSOR_KWARGS)
            prompts.append(prompt_item)
        return generate_with_vllm(self.llm, prompts, requests, self.args)


def infer_batch_local(
    client: Qwen3TimestampLocalVllmClient,
    batch: Sequence[Tuple[Question, Path]],
    args: argparse.Namespace,
) -> List[dict]:
    votes_by_key = collect_votes(client, batch, args)

    records = []
    for question, wav_path in batch:
        key = f"{question.session_id}::{question.question_id}"
        chunks, ranges = client.chunks_for(question, wav_path)
        records.append(
            build_prediction_record(
                question,
                wav_path,
                votes_by_key[key],
                args.fallback_answer,
                prompt_text=client.format_user_text(question, wav_path),
                local_vllm_prompt=client.format_prompt(question, wav_path),
                extra_fields={
                    "timestamp_ranges": [
                        {"start": item.start, "end": item.end, "source": item.source}
                        for item in ranges
                    ],
                    "num_audio_chunks": len(chunks),
                    "audio_chunks": [
                        {
                            "index": chunk.index,
                            "label": clip_label(chunk.index),
                            "start": chunk.start,
                            "end": chunk.end,
                            "question_ranges": [
                                {"start": item.start, "end": item.end, "source": item.source}
                                for item in chunk.overlapping_ranges
                            ],
                        }
                        for chunk in chunks
                    ],
                },
            )
        )
    return records


def model_input_record(
    question: Question,
    wav_path: Path,
    prediction: Task1Prediction,
    args: argparse.Namespace,
) -> dict:
    chunks, ranges = crop_audio_chunks(wav_path, prediction, question, args)
    return {
        "session_id": question.session_id,
        "question_id": question.question_id,
        "wav": str(wav_path),
        "timestamp_ranges": [
            {"start": item.start, "end": item.end, "source": item.source}
            for item in ranges
        ],
        "num_audio_chunks": len(chunks),
        "audio_chunks": [
            {
                "index": item.index,
                "label": clip_label(item.index),
                "start": item.start,
                "end": item.end,
                "question_ranges": [
                    {"start": value.start, "end": value.end, "source": value.source}
                    for value in item.overlapping_ranges
                ],
            }
            for item in chunks
        ],
        "prompt": format_user_text_preview(question, prediction, chunks, ranges, args),
        "local_vllm_prompt_without_tokenizer": format_local_vllm_prompt_timestamp(
            question,
            prediction,
            chunks,
            ranges,
            args,
            tokenizer=None,
        ),
    }


def print_model_input_preview(records: Sequence[dict]) -> None:
    for index, item in enumerate(records, 1):
        print(f"\n=== TIMESTAMP MODEL INPUT {index}/{len(records)} ===")
        print(f"session_id: {item['session_id']}")
        print(f"question_id: {item['question_id']}")
        print(f"wav: {item['wav']}")
        print(f"timestamp_ranges: {item['timestamp_ranges']}")
        print(f"num_audio_chunks: {item['num_audio_chunks']}")
        print("--- prompt text preview ---")
        print(item["prompt"])
        print("--- local vLLM prompt without tokenizer ---")
        print(item["local_vllm_prompt_without_tokenizer"])


def dump_model_inputs(path: Path, records: Sequence[dict]) -> None:
    write_jsonl(path, records)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Task2 Qwen3-Omni local vLLM inference with timestamp-selected audio clips."
    )
    add_common_inference_arguments(parser, DEFAULT_TASK1_PREDICTIONS)
    parser.add_argument("--chunk-sec", type=float, default=30.0)
    parser.add_argument("--pad-left", type=float, default=2.0)
    parser.add_argument("--pad-right", type=float, default=2.0)
    parser.add_argument(
        "--single-timestamp-window-sec",
        type=float,
        default=8.0,
        help="Window size used when a question mentions one timestamp rather than a range.",
    )
    parser.add_argument(
        "--snap-to-chunk-grid",
        action="store_true",
        dest="snap_to_chunk_grid",
        help="Snap selected timestamp ranges outward to --chunk-sec grid boundaries.",
    )
    parser.add_argument(
        "--no-snap-to-chunk-grid",
        action="store_false",
        dest="snap_to_chunk_grid",
        help="Use exact padded timestamp windows instead of grid-aligned chunks. This is the default.",
    )
    parser.set_defaults(snap_to_chunk_grid=False)
    parser.add_argument(
        "--no-timestamp-audio",
        choices=("none", "first", "full"),
        default="none",
        help="Audio fallback for questions where no timestamp range can be extracted.",
    )
    parser.add_argument(
        "--max-audio-chunks",
        type=int,
        default=0,
        help="Maximum audio clips per prompt. 0 disables the limit.",
    )
    parser.add_argument(
        "--truncate-audio-chunks",
        action="store_true",
        help="If --max-audio-chunks is exceeded, keep the first clips instead of failing.",
    )
    parser.add_argument(
        "--limit-mm-audio",
        type=int,
        default=0,
        help="Override vLLM limit_mm_per_prompt['audio']. 0 uses the max needed by pending records.",
    )
    parser.add_argument(
        "--max-task1-context-chars",
        type=int,
        default=120000,
        help="Truncate the full Task1 transcript section to this many characters. 0 disables truncation.",
    )
    parser.add_argument(
        "--default-audio-duration-sec",
        type=float,
        default=3600.0,
        help="Fallback duration used only when Task1 has no duration or segment end time.",
    )
    add_legacy_api_arguments(parser)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    validate_inference_args(args)
    if args.chunk_sec <= 0:
        raise ValueError("--chunk-sec must be > 0")
    output = make_output_paths(args.out_dir)
    data = prepare_inference_data(args, output.predictions, require_task1=True)
    questions = data.questions
    wav_map = data.wav_map
    task1_predictions = data.task1_predictions
    finished = data.finished
    records = data.records
    pending = data.pending

    if args.print_model_inputs > 0 or args.dump_model_inputs:
        preview_items = pending if pending else [
            (question, wav_map[question.session_id])
            for question in questions
            if question.session_id in wav_map and question.session_id in task1_predictions
        ]
        preview_records = [
            model_input_record(question, wav_path, task1_predictions[question.session_id], args)
            for question, wav_path in preview_items[: args.print_model_inputs or len(preview_items)]
        ]
        if args.print_model_inputs > 0:
            print_model_input_preview(preview_records[: args.print_model_inputs])
        if args.dump_model_inputs:
            dump_model_inputs(Path(args.dump_model_inputs), preview_records)
            print(f"Timestamp model input dump: {args.dump_model_inputs}", flush=True)
        return 0

    if pending:
        needed_audio_limits = [
            effective_audio_count(question, task1_predictions[question.session_id], args)
            for question, _ in pending
        ]
        mm_audio_limit = args.limit_mm_audio or max(1, max(needed_audio_limits))
    else:
        mm_audio_limit = args.limit_mm_audio or 1
    if mm_audio_limit < 1:
        raise ValueError("--limit-mm-audio must be >= 1 when provided")

    print(
        f"Questions: {len(questions)}; finished: {len(finished)}; pending: {len(pending)}; "
        f"local_batch_size: {args.local_batch_size}; votes/question: {args.num_votes}; "
        f"temperatures: {args.vote_temperatures_list}; tensor_parallel_size: {args.tensor_parallel_size}; "
        f"mm_audio_limit: {mm_audio_limit}; chunk_sec: {args.chunk_sec}; "
        f"no_timestamp_audio: {args.no_timestamp_audio}"
    )

    if pending:
        client = Qwen3TimestampLocalVllmClient(args, task1_predictions, mm_audio_limit)
        for batch in tqdm(list(batched(pending, args.local_batch_size)), desc="Task2 timestamp-audio vLLM"):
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
