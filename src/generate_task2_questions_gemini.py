#!/usr/bin/env python3
"""Generate MLC-SLM Task2 training MCQs with Gemini.

Use this only on the released training set. Commercial APIs are allowed for
constructing Task2 training questions, not for evaluation-set inference.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable=None, **kwargs):
        return iterable


QUESTION_SCHEMA = {
    "type": "object",
    "properties": {
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question_stem": {"type": "string"},
                    "options": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 4,
                        "items": {
                            "type": "object",
                            "properties": {
                                "label": {"type": "string", "enum": ["A", "B", "C", "D"]},
                                "text": {"type": "string"},
                            },
                            "required": ["label", "text"],
                        },
                    },
                    "answer": {"type": "string", "enum": ["A", "B", "C", "D"]},
                    "category": {
                        "type": "string",
                        "enum": ["Acoustic", "Semantic", "Acoustic-Semantic"],
                    },
                    "subtype": {"type": "string"},
                    "difficulty": {"type": "string", "enum": ["Easy", "Medium", "Hard"]},
                    "referenced_spans": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "start": {"type": "number"},
                                "end": {"type": "number"},
                                "speaker": {"type": "integer"},
                            },
                            "required": ["start", "end"],
                        },
                    },
                    "evidence": {"type": "string"},
                },
                "required": [
                    "question_stem",
                    "options",
                    "answer",
                    "category",
                    "subtype",
                    "difficulty",
                    "referenced_spans",
                    "evidence",
                ],
            },
        }
    },
    "required": ["questions"],
}


SUBTYPES = {
    "Acoustic": [
        "speaker distinction",
        "tone/emotion distinction",
        "speaking rate change",
        "hesitation/pause",
        "non-speech vocal sound",
        "pitch/intonation",
        "turn-taking/overlap",
    ],
    "Semantic": [
        "dialogue information extraction",
        "speaker intention judgment",
        "cause/motivation understanding",
        "relationship between speakers",
        "implicit conclusion",
    ],
    "Acoustic-Semantic": [
        "mismatch literal vs true attitude",
        "delivery supports intention",
        "hesitation aligns with meaning",
        "emotion changes interpretation",
        "speaker identity plus content",
    ],
}


def read_json_or_jsonl(path: Path) -> List[dict]:
    records: List[dict] = []
    if path.is_dir():
        for child in sorted(path.rglob("*.json")):
            records.extend(read_json_or_jsonl(child))
        for child in sorted(path.rglob("*.jsonl")):
            records.extend(read_json_or_jsonl(child))
        return records

    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    item = json.loads(line)
                    item["_source_file"] = str(path)
                    records.append(item)
        return records

    obj = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(obj, list):
        for item in obj:
            item["_source_file"] = str(path)
            records.append(item)
    elif isinstance(obj, dict):
        obj["_source_file"] = str(path)
        records.append(obj)
    return records


def session_id_for(record: dict, index: int) -> str:
    value = (
        record.get("session_id")
        or record.get("utt")
        or record.get("id")
        or record.get("audio_path")
        or record.get("wav")
        or f"session_{index:06d}"
    )
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", Path(str(value)).stem).strip("_")


def resolve_audio_path(record: dict, audio_root: Optional[Path]) -> Optional[Path]:
    value = record.get("audio_path") or record.get("wav") or record.get("audio")
    if not value:
        return None
    path = Path(str(value))
    if path.is_absolute():
        return path
    if audio_root:
        return audio_root / path
    source = record.get("_source_file")
    if source:
        return Path(source).parent / path
    return path


def format_transcript(record: dict, max_chars: int) -> str:
    lines = []
    for seg in record.get("segments", []):
        try:
            start = float(seg.get("start", seg.get("start_time", 0.0)))
            end = float(seg.get("end", seg.get("end_time", start)))
        except Exception:
            continue
        speaker = int(seg.get("speaker", 0))
        text = " ".join(str(seg.get("text", "")).split())
        if not text:
            continue
        lines.append(f"[{start:.2f}-{end:.2f}] speaker_{speaker}: {text}")

    transcript = "\n".join(lines)
    if len(transcript) > max_chars:
        transcript = transcript[:max_chars] + "\n[TRUNCATED]"
    return transcript


def category_instruction(mode: str) -> str:
    if mode == "mixed":
        return (
            "Generate a balanced mix: about 40% Acoustic, 35% Semantic, "
            "25% Acoustic-Semantic."
        )
    allowed = SUBTYPES[mode]
    return f"Generate only {mode} questions. Use these subtype ideas: {', '.join(allowed)}."


def build_prompt(record: dict, session_id: str, args: argparse.Namespace) -> str:
    transcript = format_transcript(record, args.max_transcript_chars)
    context = record.get("customized_context") or record.get("context") or []
    if isinstance(context, list):
        context_text = "\n".join(f"- {x}" for x in context)
    else:
        context_text = str(context)

    return f"""
You are creating training data for the MLC-SLM Task2 multilingual conversational speech understanding challenge.

Goal:
Generate {args.questions_per_session} single-choice multiple-choice questions for one two-speaker conversation.

Official-style constraints:
- Each question must have 2 to 4 options.
- Exactly one option must be correct.
- Questions should test acoustic understanding, semantic understanding, or acoustic-semantic integration.
- Use timestamps in the question when helpful, especially for acoustic questions.
- Do not ask questions that require external world knowledge.
- Do not mention that the question was generated from a transcript.
- Distractors must be plausible but clearly wrong from the provided conversation/audio.
- Avoid ambiguous questions and avoid duplicate questions.
- Use the same language as the conversation when it is natural; otherwise English is acceptable.
- The answer field must be only A, B, C, or D.

Category plan:
{category_instruction(args.category_mode)}

Target difficulty mix:
Easy 30%, Medium 50%, Hard 20%.

Session ID:
{session_id}

Optional glossary/context:
{context_text or "[none]"}

Speaker-aware transcript with timestamps:
{transcript}

Return JSON only, matching the schema. Include concise evidence explaining why the answer is correct.
""".strip()


def parse_response(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
        text = re.sub(r"```$", "", text).strip()
    return json.loads(text)


def validate_question(q: dict) -> Optional[str]:
    options = q.get("options") or []
    labels = [o.get("label") for o in options]
    answer = q.get("answer")
    if len(options) < 2 or len(options) > 4:
        return "option count must be 2..4"
    if len(set(labels)) != len(labels):
        return "duplicate option labels"
    if answer not in labels:
        return "answer not in option labels"
    if q.get("category") not in SUBTYPES:
        return "bad category"
    if not q.get("question_stem"):
        return "empty question"
    for option in options:
        if not option.get("text"):
            return "empty option text"
    return None


def normalize_options(options: Sequence[dict]) -> List[dict]:
    out = []
    for idx, option in enumerate(options):
        label = chr(ord("A") + idx)
        out.append({"label": label, "text": str(option.get("text", "")).strip()})
    return out


def normalize_question(q: dict, session_id: str, qid: str, record: dict, model: str, audio_path: Optional[Path]) -> dict:
    original_answer = str(q.get("answer", "")).strip().upper()
    original_options = q.get("options") or []
    label_to_index = {str(o.get("label", "")).strip().upper(): i for i, o in enumerate(original_options)}
    options = normalize_options(original_options)
    answer = original_answer
    if original_answer in label_to_index:
        answer = chr(ord("A") + label_to_index[original_answer])

    return {
        "session_id": session_id,
        "question_id": qid,
        "question_stem": str(q.get("question_stem", "")).strip(),
        "options": options,
        "answer": answer,
        "category": q.get("category"),
        "subtype": q.get("subtype"),
        "difficulty": q.get("difficulty"),
        "referenced_spans": q.get("referenced_spans", []),
        "evidence": str(q.get("evidence", "")).strip(),
        "audio_path": str(audio_path) if audio_path else None,
        "source_model": model,
        "source_record": record.get("_source_file"),
    }


def baseline_user_content(q: dict) -> str:
    lines = [f"<audio>{q['question_stem']}"]
    for option in q["options"]:
        lines.append(f"{option['label']}. {option['text']}")
    return "\n".join(lines)


def to_baseline_record(q: dict) -> dict:
    return {
        "messages": [
            {"role": "user", "content": baseline_user_content(q)},
            {"role": "assistant", "content": q["answer"]},
        ],
        "audios": [q["audio_path"]] if q.get("audio_path") else [],
        "metadata": {
            "session_id": q["session_id"],
            "question_id": q["question_id"],
            "category": q["category"],
            "subtype": q["subtype"],
            "difficulty": q["difficulty"],
        },
    }


def append_jsonl(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def load_finished(path: Path) -> set:
    done = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
            except Exception:
                continue
            if item.get("session_id"):
                done.add(item["session_id"])
    return done


def call_gemini(client, record: dict, session_id: str, audio_path: Optional[Path], args: argparse.Namespace) -> dict:
    from google.genai import types

    prompt = build_prompt(record, session_id, args)
    contents = [prompt]
    uploaded = None
    if args.include_audio:
        if not audio_path or not audio_path.exists():
            raise FileNotFoundError(f"Audio missing for {session_id}: {audio_path}")
        uploaded = client.files.upload(file=str(audio_path))
        contents.append(uploaded)

    config = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "response_format": {
            "text": {
                "mime_type": "application/json",
                "schema": QUESTION_SCHEMA,
            }
        },
    }

    # Some installed google-genai versions use response_mime_type/response_schema.
    # Try the current documented format first, then the older SDK shape.
    try:
        response = client.models.generate_content(
            model=args.model,
            contents=contents,
            config=config,
        )
    except TypeError:
        response = client.models.generate_content(
            model=args.model,
            contents=contents,
            config=types.GenerateContentConfig(
                temperature=args.temperature,
                top_p=args.top_p,
                response_mime_type="application/json",
                response_schema=QUESTION_SCHEMA,
            ),
        )
    return parse_response(response.text)


def process_record(client, record: dict, index: int, args: argparse.Namespace, out_paths: Dict[str, Path]) -> int:
    session_id = session_id_for(record, index)
    audio_path = resolve_audio_path(record, Path(args.audio_root) if args.audio_root else None)

    last_error = None
    for attempt in range(args.max_retries):
        try:
            raw = call_gemini(client, record, session_id, audio_path, args)
            questions = raw.get("questions", [])
            written = 0
            for q_index, q in enumerate(questions, 1):
                error = validate_question(q)
                if error:
                    append_jsonl(out_paths["rejected"], {"session_id": session_id, "error": error, "question": q})
                    continue
                normalized = normalize_question(
                    q=q,
                    session_id=session_id,
                    qid=f"Q{q_index:03d}",
                    record=record,
                    model=args.model,
                    audio_path=audio_path,
                )
                append_jsonl(out_paths["questions"], normalized)
                append_jsonl(out_paths["swift"], to_baseline_record(normalized))
                written += 1
            return written
        except Exception as exc:
            last_error = repr(exc)
            time.sleep(args.retry_sleep * (attempt + 1))

    append_jsonl(out_paths["failures"], {"session_id": session_id, "error": last_error})
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate MLC-SLM Task2 training MCQs with Gemini.")
    parser.add_argument("--input", required=True, help="Training JSON/JSONL file or directory.")
    parser.add_argument("--audio-root", help="Root directory for relative audio_path values.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model", default="gemini-2.5-pro")
    parser.add_argument("--questions-per-session", type=int, default=12)
    parser.add_argument("--category-mode", choices=["mixed", "Acoustic", "Semantic", "Acoustic-Semantic"], default="mixed")
    parser.add_argument("--include-audio", dest="include_audio", action="store_true", default=True)
    parser.add_argument("--no-include-audio", dest="include_audio", action="store_false")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-transcript-chars", type=int, default=120000)
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--sleep", type=float, default=0.0, help="Sleep seconds after each successful API call.")
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-sleep", type=float, default=5.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not os.environ.get("GEMINI_API_KEY") and not os.environ.get("GOOGLE_API_KEY"):
        print("Set GEMINI_API_KEY or GOOGLE_API_KEY before running.", file=sys.stderr)
        return 2

    from google import genai

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_paths = {
        "questions": out_dir / "questions_with_answers.jsonl",
        "swift": out_dir / "swift_train.jsonl",
        "rejected": out_dir / "rejected.jsonl",
        "failures": out_dir / "failures.jsonl",
    }

    records = read_json_or_jsonl(Path(args.input))
    if args.shuffle:
        random.Random(args.seed).shuffle(records)
    if args.max_records > 0:
        records = records[: args.max_records]

    finished = load_finished(out_paths["questions"]) if args.resume else set()
    pending = [(i, r) for i, r in enumerate(records) if session_id_for(r, i) not in finished]
    print(f"Loaded {len(records)} records; pending {len(pending)}.")

    client = genai.Client()
    total = 0
    for index, record in tqdm(pending, desc="Generating Task2 QA"):
        total += process_record(client, record, index, args, out_paths)
        if args.sleep > 0:
            time.sleep(args.sleep)

    print(f"Wrote {total} accepted questions.")
    print(f"Questions: {out_paths['questions']}")
    print(f"Training : {out_paths['swift']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
