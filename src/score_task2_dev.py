#!/usr/bin/env python3
"""Prepare and score Task2 dev QA annotations.

The public dev QA file is nested by audio session and contains gold answers.
This tool can flatten it into the no-answer question format used by the local
inference scripts, then score either Codabench-style hyp.txt/submission.zip or
debug predictions.jsonl outputs.
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


CHOICES = ("A", "B", "C", "D")
TRACK2_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEV_GOLD = TRACK2_ROOT / "data" / "dev_qa_gold.jsonl"
DEFAULT_DEV_RUN_DIR = TRACK2_ROOT / "runs" / "dev"


@dataclass(frozen=True)
class GoldQuestion:
    session_id: str
    question_id: str
    question_stem: str
    options: List[dict]
    correct_answer: str
    wav: str


def normalize_session_id(value: str) -> str:
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", value).strip("_")


def derive_session_id_from_path(path: str) -> str:
    """Derive the official Task2 session id from a dev wav path."""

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


def language_from_session_id(session_id: str) -> str:
    return session_id.split("_", 1)[0] if "_" in session_id else "Unknown"


def normalize_choice(value) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip().upper()
    if text in CHOICES:
        return text
    match = re.search(r"\b([ABCD])\b", text)
    return match.group(1) if match else None


def iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {path}:{line_num}: {exc}") from exc


def read_gold(path: Path) -> Tuple[List[GoldQuestion], Dict[str, str]]:
    questions: List[GoldQuestion] = []
    wav_by_session: Dict[str, str] = {}
    seen = set()

    for item in iter_jsonl(path):
        wav = str(item.get("path") or item.get("wav") or item.get("audio_path") or "")
        if not wav:
            raise ValueError("Gold record is missing path/wav/audio_path")
        session_id = normalize_session_id(str(item.get("session_id") or derive_session_id_from_path(wav)))
        wav_by_session.setdefault(session_id, wav)

        for question in item.get("questions", []):
            question_id = str(question.get("question_id", "")).strip()
            correct_answer = normalize_choice(question.get("correct_answer"))
            if not question_id:
                raise ValueError(f"Gold question in {session_id} is missing question_id")
            if correct_answer not in CHOICES:
                raise ValueError(f"Gold answer for {session_id} {question_id} is invalid: {question.get('correct_answer')!r}")

            key = (session_id, question_id)
            if key in seen:
                raise ValueError(f"Duplicate gold question: {session_id} {question_id}")
            seen.add(key)

            questions.append(
                GoldQuestion(
                    session_id=session_id,
                    question_id=question_id,
                    question_stem=str(question.get("question_stem", "")),
                    options=list(question.get("options", [])),
                    correct_answer=correct_answer,
                    wav=wav,
                )
            )

    if not questions:
        raise ValueError(f"No gold questions found in {path}")
    return questions, wav_by_session


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def prepare_dev(args: argparse.Namespace) -> int:
    gold, wav_by_session = read_gold(Path(args.gold))
    out_dir = Path(args.out_dir)
    questions_path = Path(args.questions_out) if args.questions_out else out_dir / "dev_questions_options.jsonl"
    wav_scp_path = Path(args.wav_scp_out) if args.wav_scp_out else out_dir / "dev_wav.scp"

    question_records = (
        {
            "session_id": item.session_id,
            "question_id": item.question_id,
            "question_stem": item.question_stem,
            "options": item.options,
        }
        for item in gold
    )
    write_jsonl(questions_path, question_records)

    wav_scp_path.parent.mkdir(parents=True, exist_ok=True)
    with wav_scp_path.open("w", encoding="utf-8", newline="\n") as f:
        for session_id, wav in sorted(wav_by_session.items()):
            f.write(f"{session_id} {wav}\n")

    print(f"Gold sessions : {len(wav_by_session)}")
    print(f"Gold questions: {len(gold)}")
    print(f"Questions     : {questions_path}")
    print(f"wav.scp       : {wav_scp_path}")
    return 0


def read_hyp_lines(lines: Iterable[str], source: str) -> Dict[Tuple[str, str], Optional[str]]:
    predictions: Dict[Tuple[str, str], Optional[str]] = {}
    for line_num, line in enumerate(lines, 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 3:
            raise ValueError(f"Invalid hyp line in {source}:{line_num}: {line!r}")
        session_id = normalize_session_id(parts[0])
        question_id = parts[1]
        predictions[(session_id, question_id)] = normalize_choice(parts[2])
    return predictions


def read_predictions(path: Path) -> Dict[Tuple[str, str], Optional[str]]:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            try:
                data = zf.read("hyp.txt").decode("utf-8")
            except KeyError as exc:
                raise ValueError(f"{path} does not contain hyp.txt") from exc
        return read_hyp_lines(data.splitlines(), f"{path}!hyp.txt")

    if path.suffix.lower() == ".jsonl":
        predictions: Dict[Tuple[str, str], Optional[str]] = {}
        for item in iter_jsonl(path):
            session_id = normalize_session_id(str(item.get("session_id", "")))
            question_id = str(item.get("question_id", "")).strip()
            if not session_id or not question_id:
                continue
            raw_pred = (
                item.get("pred")
                if "pred" in item
                else item.get("answer", item.get("prediction", item.get("choice")))
            )
            predictions[(session_id, question_id)] = normalize_choice(raw_pred)
        if not predictions:
            raise ValueError(f"No predictions found in {path}")
        return predictions

    return read_hyp_lines(path.read_text(encoding="utf-8").splitlines(), str(path))


def score_dev(args: argparse.Namespace) -> int:
    gold, _ = read_gold(Path(args.gold))
    gold_by_key = {(item.session_id, item.question_id): item for item in gold}
    predictions = read_predictions(Path(args.predictions))

    total = len(gold)
    correct = 0
    missing = 0
    invalid = 0
    wrong = 0
    by_language = defaultdict(lambda: {"total": 0, "correct": 0, "missing": 0, "invalid": 0})
    error_rows = []

    for item in gold:
        key = (item.session_id, item.question_id)
        pred = predictions.get(key)
        language = language_from_session_id(item.session_id)
        by_language[language]["total"] += 1

        if pred is None:
            status = "missing" if key not in predictions else "invalid"
            if status == "missing":
                missing += 1
                by_language[language]["missing"] += 1
            else:
                invalid += 1
                by_language[language]["invalid"] += 1
        elif pred == item.correct_answer:
            status = "correct"
            correct += 1
            by_language[language]["correct"] += 1
        else:
            status = "wrong"
            wrong += 1

        if status != "correct":
            error_rows.append(
                {
                    "session_id": item.session_id,
                    "question_id": item.question_id,
                    "status": status,
                    "gold": item.correct_answer,
                    "pred": pred,
                    "question_stem": item.question_stem,
                    "options": item.options,
                    "wav": item.wav,
                }
            )

    extra = len(set(predictions) - set(gold_by_key))
    accuracy = correct / total if total else 0.0
    answered = total - missing - invalid
    answered_accuracy = correct / answered if answered else 0.0

    print(f"Gold questions   : {total}")
    print(f"Predictions      : {len(predictions)}")
    print(f"Correct          : {correct}")
    print(f"Wrong            : {wrong}")
    print(f"Missing          : {missing}")
    print(f"Invalid          : {invalid}")
    print(f"Extra predictions: {extra}")
    print(f"Accuracy         : {accuracy:.6f} ({accuracy * 100:.2f}%)")
    if missing or invalid:
        print(f"Answered accuracy: {answered_accuracy:.6f} ({answered_accuracy * 100:.2f}%)")

    if args.by_language:
        print("\nBy language:")
        for language in sorted(by_language):
            row = by_language[language]
            row_acc = row["correct"] / row["total"] if row["total"] else 0.0
            print(
                f"  {language:12s} "
                f"{row['correct']:4d}/{row['total']:<4d} "
                f"{row_acc * 100:6.2f}% "
                f"missing={row['missing']} invalid={row['invalid']}"
            )

    if args.errors_jsonl:
        write_jsonl(Path(args.errors_jsonl), error_rows)
        print(f"\nErrors JSONL     : {args.errors_jsonl}")

    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare and score Task2 dev QA annotations.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="Flatten dev gold into inference inputs.")
    prepare.add_argument("--gold", default=str(DEFAULT_DEV_GOLD))
    prepare.add_argument("--out-dir", default=str(DEFAULT_DEV_RUN_DIR))
    prepare.add_argument("--questions-out", help="Optional output path for dev_questions_options.jsonl.")
    prepare.add_argument("--wav-scp-out", help="Optional output path for dev_wav.scp.")
    prepare.set_defaults(func=prepare_dev)

    score = subparsers.add_parser("score", help="Score predictions against dev gold.")
    score.add_argument("--gold", default=str(DEFAULT_DEV_GOLD))
    score.add_argument("--predictions", required=True, help="hyp.txt, submission.zip, or predictions.jsonl.")
    score.add_argument("--errors-jsonl", help="Optional JSONL path for missing/wrong/invalid cases.")
    score.add_argument("--by-language", action="store_true", help="Print accuracy grouped by language prefix.")
    score.set_defaults(func=score_dev)

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
