#!/usr/bin/env python3
"""Shared runtime helpers for the three Task 2 inference strategies."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


CHOICES = ("A", "B", "C", "D")
DEFAULT_MODEL = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
DEFAULT_VOTE_TEMPERATURES = "0.0,0.05,0.1,0.15,0.2"


@dataclass(frozen=True)
class VoteRequest:
    question: Any
    wav_path: Path
    vote_index: int
    temperature: float
    seed: int
    attempt: int = 0

    @property
    def key(self) -> str:
        return question_key(self.question)

    @property
    def attempt_seed(self) -> int:
        return retry_seed(self.seed, self.attempt)

    def for_attempt(self, attempt: int) -> "VoteRequest":
        return VoteRequest(
            question=self.question,
            wav_path=self.wav_path,
            vote_index=self.vote_index,
            temperature=self.temperature,
            seed=self.seed,
            attempt=attempt,
        )


@dataclass(frozen=True)
class OutputPaths:
    directory: Path
    predictions: Path
    hypothesis: Path
    submission: Path


def question_key(question: Any) -> str:
    return f"{question.session_id}::{question.question_id}"


def extract_choice(text: str) -> Optional[str]:
    """Extract a stable A-D answer without guessing from arbitrary prose."""

    if not text:
        return None
    patterns = (
        r"\\?boxed\{\s*([A-D])\s*\}",
        r"(?:answer|choice|option)\s*(?:is|:)?\s*([A-D])\b",
        r"^\s*([A-D])\s*$",
    )
    for pattern in patterns:
        match = re.search(pattern, text.strip(), flags=re.IGNORECASE | re.MULTILINE)
        if match:
            return match.group(1).upper()
    return None


def parse_temperature_list(value: str) -> List[float]:
    temperatures = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not temperatures:
        raise ValueError("--vote-temperatures must contain at least one value")
    return temperatures


def vote_seed_for(question: Any, vote_index: int, seed_base: int) -> int:
    key = f"{question_key(question)}::{vote_index}".encode("utf-8")
    offset = int(hashlib.sha256(key).hexdigest()[:8], 16)
    return (seed_base + offset + vote_index) % 2_147_483_647


def retry_seed(seed: int, attempt: int) -> int:
    return (seed + attempt * 1_000_003) % 2_147_483_647


def majority_vote(votes: Sequence[dict]) -> Optional[str]:
    counts = {choice: 0 for choice in CHOICES}
    for vote in votes:
        if vote.get("pred") in CHOICES:
            counts[vote["pred"]] += 1

    best_count = max(counts.values())
    if best_count == 0:
        return None

    tied = {choice for choice, count in counts.items() if count == best_count}
    return next((vote.get("pred") for vote in votes if vote.get("pred") in tied), None)


def add_common_inference_arguments(
    parser: argparse.ArgumentParser,
    default_task1_predictions: Path,
) -> None:
    """Add options shared by full, segmented, and timestamp inference."""

    parser.add_argument("--questions", required=True, help="Official questions_options JSONL.")
    parser.add_argument("--wav-scp", required=True, help="Evaluation wav.scp.")
    parser.add_argument("--task1-predictions", default=str(default_task1_predictions))
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--num-votes", type=int, default=5)
    parser.add_argument("--vote-temperatures", default=DEFAULT_VOTE_TEMPERATURES)
    parser.add_argument("--vote-seed-base", type=int, default=1997)
    parser.add_argument("--send-seed", action="store_true")
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Compatibility fallback used when --batch-size is 0.",
    )
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--max-model-len", type=int, default=0)
    parser.add_argument("--max-num-seqs", type=int, default=0)
    parser.add_argument("--max-num-batched-tokens", type=int, default=0)
    parser.add_argument("--trust-remote-code", action="store_true", default=True)
    parser.add_argument("--no-trust-remote-code", action="store_false", dest="trust_remote_code")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    parser.add_argument("--fallback-answer", choices=CHOICES, default="A")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--print-model-inputs", type=int, default=0)
    parser.add_argument("--dump-model-inputs")


def add_legacy_api_arguments(parser: argparse.ArgumentParser, show_audio_mapping: bool = False) -> None:
    """Accept old API-server options without cluttering normal help output."""

    mapping_help = "Local root used with --server-audio-root when dumping audio mappings."
    server_help = "Server root used with --local-audio-root when dumping audio mappings."
    parser.add_argument(
        "--local-audio-root",
        help=mapping_help if show_audio_mapping else argparse.SUPPRESS,
    )
    parser.add_argument(
        "--server-audio-root",
        help=server_help if show_audio_mapping else argparse.SUPPRESS,
    )
    parser.add_argument("--vllm-base-url", help=argparse.SUPPRESS)
    parser.add_argument("--api-key", help=argparse.SUPPRESS)
    parser.add_argument("--timeout", type=float, help=argparse.SUPPRESS)


def validate_inference_args(args: argparse.Namespace) -> None:
    if args.num_votes < 1:
        raise ValueError("--num-votes must be >= 1")
    if args.max_retries < 1:
        raise ValueError("--max-retries must be >= 1")
    if args.tensor_parallel_size < 1:
        raise ValueError("--tensor-parallel-size must be >= 1")

    temperatures = parse_temperature_list(args.vote_temperatures)
    if len(temperatures) < args.num_votes:
        raise ValueError("--vote-temperatures must provide at least --num-votes values")
    args.vote_temperatures_list = temperatures[: args.num_votes]
    args.local_batch_size = args.batch_size if args.batch_size > 0 else args.num_workers
    if args.local_batch_size < 1:
        raise ValueError("--batch-size must be >= 1")


def load_mono_audio(path: Path):
    """Read audio once and normalize either channel layout to mono."""

    try:
        import numpy as np
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError("Audio inference requires numpy and soundfile.") from exc

    data, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
    audio = np.asarray(data, dtype=np.float32)
    if audio.ndim == 2:
        channel_axis = 0 if audio.shape[0] <= 8 and audio.shape[1] > audio.shape[0] else 1
        audio = audio.mean(axis=channel_axis)
    if audio.ndim != 1:
        raise ValueError(f"Unsupported audio shape for {path}: {audio.shape}")
    return audio, int(sample_rate)


def create_vllm_engine(args: argparse.Namespace, mm_audio_limit: int):
    """Create the local vLLM engine from shared command-line options."""

    os.environ.setdefault("VLLM_USE_V1", "0")
    from vllm import LLM

    kwargs = {
        "model": args.model,
        "trust_remote_code": args.trust_remote_code,
        "tensor_parallel_size": args.tensor_parallel_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "dtype": args.dtype,
        "limit_mm_per_prompt": {"audio": mm_audio_limit},
        "seed": args.seed,
    }
    for name in ("max_model_len", "max_num_seqs", "max_num_batched_tokens"):
        if getattr(args, name):
            kwargs[name] = getattr(args, name)
    if args.enforce_eager:
        kwargs["enforce_eager"] = True
    return LLM(**kwargs)


def generate_with_vllm(
    llm: Any,
    prompts: Sequence[dict],
    requests: Sequence[VoteRequest],
    args: argparse.Namespace,
) -> List[str]:
    from vllm import SamplingParams

    sampling_params = []
    for request in requests:
        kwargs = {
            "temperature": request.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
        }
        if args.send_seed:
            kwargs["seed"] = request.attempt_seed
        sampling_params.append(SamplingParams(**kwargs))

    try:
        outputs = llm.generate(prompts, sampling_params=sampling_params, use_tqdm=False)
    except TypeError:
        outputs = llm.generate(prompts, sampling_params=sampling_params)
    return [output.outputs[0].text if output.outputs else "" for output in outputs]


def build_vote_request(
    question: Any,
    wav_path: Path,
    args: argparse.Namespace,
    vote_index: int,
) -> VoteRequest:
    return VoteRequest(
        question=question,
        wav_path=wav_path,
        vote_index=vote_index,
        temperature=args.vote_temperatures_list[vote_index],
        seed=vote_seed_for(question, vote_index, args.vote_seed_base),
    )


def generate_batch_safely(client: Any, requests: Sequence[VoteRequest]) -> List[Tuple[Optional[str], Optional[str]]]:
    """Split a failed batch recursively so one bad item does not lose the rest."""

    if not requests:
        return []
    try:
        texts = client.generate_batch(requests)
        if len(texts) != len(requests):
            raise RuntimeError(f"vLLM returned {len(texts)} results for {len(requests)} requests")
        return [(text, None) for text in texts]
    except Exception as exc:
        if len(requests) == 1:
            return [(None, repr(exc))]
        middle = len(requests) // 2
        return generate_batch_safely(client, requests[:middle]) + generate_batch_safely(client, requests[middle:])


def collect_votes(
    client: Any,
    batch: Sequence[Tuple[Any, Path]],
    args: argparse.Namespace,
) -> Dict[str, List[dict]]:
    """Generate, retry, parse, and group all votes for one question batch."""

    votes_by_key = {question_key(question): [] for question, _ in batch}
    remaining = [
        build_vote_request(question, wav_path, args, vote_index)
        for question, wav_path in batch
        for vote_index in range(args.num_votes)
    ]

    for attempt in range(args.max_retries):
        if not remaining:
            break
        current = [request.for_attempt(attempt) for request in remaining]
        retry = []
        for request, (response, generation_error) in zip(current, generate_batch_safely(client, current)):
            pred = extract_choice(response or "") if response is not None else None
            error = generation_error
            if response is not None and not pred:
                error = f"No A/B/C/D found in response: {response!r}"

            if pred or attempt + 1 == args.max_retries:
                votes_by_key[request.key].append(
                    {
                        "vote_index": request.vote_index,
                        "attempt": attempt,
                        "temperature": request.temperature,
                        "seed": request.seed,
                        "attempt_seed": request.attempt_seed,
                        "seed_sent": args.send_seed,
                        "pred": pred,
                        "response": response,
                        "error": error if not pred else None,
                    }
                )
            else:
                retry.append(request)

        remaining = retry
        if remaining and attempt + 1 < args.max_retries:
            time.sleep(args.retry_sleep * (attempt + 1))
    return votes_by_key


def build_prediction_record(
    question: Any,
    wav_path: Path,
    votes: Sequence[dict],
    fallback_answer: str,
    prompt_text: str,
    local_vllm_prompt: str,
    extra_fields: Optional[dict] = None,
) -> dict:
    """Build the common predictions.jsonl shape and attach strategy metadata."""

    sorted_votes = sorted(votes, key=lambda item: item["vote_index"])
    vote_counts = {choice: 0 for choice in CHOICES}
    for vote in sorted_votes:
        if vote.get("pred") in CHOICES:
            vote_counts[vote["pred"]] += 1

    pred = majority_vote(sorted_votes) or fallback_answer
    selected = next((vote for vote in sorted_votes if vote.get("pred") == pred), None)
    record = {
        "session_id": question.session_id,
        "question_id": question.question_id,
        "pred": pred,
        "vote_counts": vote_counts,
        "votes": sorted_votes,
        "wav": str(wav_path),
        "audio_url": wav_path.resolve().as_uri(),
    }
    record.update(extra_fields or {})
    record.update(
        {
            "prompt": prompt_text,
            "local_vllm_prompt": local_vllm_prompt,
            "response": selected["response"] if selected else None,
            "error": None if selected else "No valid vote response",
        }
    )
    return record


def make_output_paths(out_dir: str) -> OutputPaths:
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    return OutputPaths(
        directory=directory,
        predictions=directory / "predictions.jsonl",
        hypothesis=directory / "hyp.txt",
        submission=directory / "submission.zip",
    )


def append_jsonl(path: Path, item: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_hyp(path: Path, records: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records, key=lambda item: (item["session_id"], item["question_id"]))
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for item in ordered:
            pred = item.get("pred") if item.get("pred") in CHOICES else "A"
            handle.write(f"{item['session_id']} {item['question_id']} {pred}\n")


def make_zip(zip_path: Path, hyp_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(hyp_path, arcname="hyp.txt")


def batched(items: Sequence[Any], batch_size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]
