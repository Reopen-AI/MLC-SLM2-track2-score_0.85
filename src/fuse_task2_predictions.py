#!/usr/bin/env python3
"""Fuse multiple Task2 predictions.jsonl files.

The first predictions file can be a complete baseline, while later files may be
partial runs. For each question, the script sums per-choice vote counts across
all available valid records and writes fused predictions.jsonl, hyp.txt and
submission.zip.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from infer_task2_qwen3_vllm import Question, read_questions
from task2_inference_common import (
    CHOICES,
    make_output_paths,
    make_zip,
    write_hyp,
    write_jsonl,
)


@dataclass(frozen=True)
class SourceVote:
    source_index: int
    source_path: str
    line_num: int
    pred: str
    counts: Dict[str, float]
    record: dict


def normalize_choice(value) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip().upper()
    return text if text in CHOICES else None


def empty_counts() -> Dict[str, float]:
    return {choice: 0.0 for choice in CHOICES}


def counts_from_record(record: dict) -> Dict[str, float]:
    counts = empty_counts()

    raw_vote_counts = record.get("vote_counts")
    if isinstance(raw_vote_counts, dict):
        used = False
        for choice in CHOICES:
            try:
                value = float(raw_vote_counts.get(choice, 0) or 0)
            except Exception:
                value = 0.0
            if value > 0:
                counts[choice] += value
                used = True
        if used:
            return counts

    raw_votes = record.get("votes")
    if isinstance(raw_votes, list):
        used = False
        for vote in raw_votes:
            if isinstance(vote, dict):
                pred = normalize_choice(vote.get("pred"))
            else:
                pred = normalize_choice(vote)
            if pred:
                counts[pred] += 1.0
                used = True
        if used:
            return counts

    pred = normalize_choice(record.get("pred", record.get("answer", record.get("prediction"))))
    if pred:
        counts[pred] = 1.0
    return counts


def key_from_record(record: dict) -> Optional[Tuple[str, str]]:
    session_id = str(record.get("session_id", "")).strip()
    question_id = str(record.get("question_id", "")).strip()
    if not session_id or not question_id:
        return None
    return session_id, question_id


def iter_jsonl(path: Path) -> Iterable[Tuple[int, dict]]:
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield line_num, json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_num}: {exc}") from exc


def read_source_votes(
    path: Path,
    source_index: int,
    skip_error_records: bool,
) -> Dict[Tuple[str, str], SourceVote]:
    by_key: Dict[Tuple[str, str], SourceVote] = {}
    for line_num, record in iter_jsonl(path):
        key = key_from_record(record)
        if key is None:
            continue
        if record.get("error") and skip_error_records:
            continue

        pred = normalize_choice(record.get("pred", record.get("answer", record.get("prediction"))))
        if pred is None:
            continue

        counts = counts_from_record(record)
        if not any(value > 0 for value in counts.values()):
            continue
        by_key[key] = SourceVote(
            source_index=source_index,
            source_path=str(path),
            line_num=line_num,
            pred=pred,
            counts=counts,
            record=record,
        )
    return by_key


def parse_weights(value: Optional[str], count: int) -> List[float]:
    if not value:
        return [1.0] * count
    weights = [float(item.strip()) for item in value.split(",") if item.strip()]
    if len(weights) != count:
        raise ValueError(f"--weights must contain {count} values, got {len(weights)}")
    return weights


def question_order(questions: Sequence[Question]) -> List[Tuple[str, str]]:
    return [(question.session_id, question.question_id) for question in questions]


def choose_prediction(
    scores: Dict[str, float],
    source_votes: Sequence[SourceVote],
    tie_break: str,
    fallback_answer: str,
) -> str:
    best_score = max(scores.values()) if scores else 0.0
    if best_score <= 0:
        return fallback_answer

    tied = {choice for choice, value in scores.items() if value == best_score}
    ordered_sources = sorted(source_votes, key=lambda item: item.source_index)
    if tie_break == "later":
        ordered_sources = list(reversed(ordered_sources))
    for item in ordered_sources:
        if item.pred in tied:
            return item.pred

    for choice in CHOICES:
        if choice in tied:
            return choice
    return fallback_answer


def fuse_records(args: argparse.Namespace) -> List[dict]:
    paths = [Path(item) for item in args.predictions]
    weights = parse_weights(args.weights, len(paths))
    source_maps = [
        read_source_votes(path, source_index=index, skip_error_records=args.skip_error_records)
        for index, path in enumerate(paths)
    ]

    questions: List[Question] = read_questions(Path(args.questions)) if args.questions else []
    if questions:
        keys = question_order(questions)
    else:
        keys = sorted(set().union(*(set(source_map) for source_map in source_maps)))

    fused = []
    missing = []
    for key in keys:
        source_votes = [
            source_map[key]
            for source_map in source_maps
            if key in source_map
        ]
        if not source_votes:
            if args.allow_missing:
                session_id, question_id = key
                fused.append(
                    {
                        "session_id": session_id,
                        "question_id": question_id,
                        "pred": args.fallback_answer,
                        "vote_counts": empty_counts(),
                        "fused_sources": [],
                        "error": "Missing from all prediction files; used fallback_answer",
                    }
                )
                continue
            missing.append(key)
            continue

        scores = empty_counts()
        for source_vote in source_votes:
            weight = weights[source_vote.source_index]
            for choice in CHOICES:
                scores[choice] += source_vote.counts.get(choice, 0.0) * weight

        pred = choose_prediction(scores, source_votes, args.tie_break, args.fallback_answer)
        selected = next((item for item in source_votes if item.pred == pred), source_votes[0])
        session_id, question_id = key
        fused.append(
            {
                "session_id": session_id,
                "question_id": question_id,
                "pred": pred,
                "vote_counts": scores,
                "fused_sources": [
                    {
                        "source_index": item.source_index,
                        "source_path": item.source_path,
                        "line_num": item.line_num,
                        "pred": item.pred,
                        "vote_counts": item.counts,
                        "weight": weights[item.source_index],
                        "error": item.record.get("error"),
                    }
                    for item in source_votes
                ],
                "selected_source_index": selected.source_index,
                "selected_source_path": selected.source_path,
                "selected_response": selected.record.get("response"),
                "error": None,
            }
        )

    if missing:
        preview = ", ".join(f"{session_id}::{question_id}" for session_id, question_id in missing[:20])
        raise RuntimeError(
            f"Missing {len(missing)} questions from all prediction files: "
            + preview
            + (" ..." if len(missing) > 20 else "")
        )
    return fused


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fuse multiple Task2 predictions.jsonl files.")
    parser.add_argument(
        "--predictions",
        nargs="+",
        required=True,
        help="Input predictions.jsonl files. Later files may be partial.",
    )
    parser.add_argument(
        "--questions",
        help="Optional official questions_options JSONL. When provided, output follows this question set.",
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--weights",
        help="Comma-separated source weights, one per --predictions file. Default: all 1.",
    )
    parser.add_argument(
        "--tie-break",
        choices=("earlier", "later"),
        default="earlier",
        help="Which source order to prefer when fused vote scores tie.",
    )
    parser.add_argument(
        "--include-error-records",
        action="store_true",
        help="Deprecated compatibility flag; valid predictions with error fields are included by default.",
    )
    parser.add_argument(
        "--skip-error-records",
        action="store_true",
        help="Strict mode: skip records with a non-empty error field even if they contain a valid pred.",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="If --questions has keys missing from all sources, write --fallback-answer instead of failing.",
    )
    parser.add_argument("--fallback-answer", choices=CHOICES, default="A")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = make_output_paths(args.out_dir)
    records = fuse_records(args)
    write_jsonl(output.predictions, records)
    write_hyp(output.hypothesis, records)
    make_zip(output.submission, output.hypothesis)

    print(f"Fused records          : {len(records)}")
    print(f"Fused predictions JSONL: {output.predictions}")
    print(f"Codabench hyp.txt      : {output.hypothesis}")
    print(f"Codabench submission   : {output.submission}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
