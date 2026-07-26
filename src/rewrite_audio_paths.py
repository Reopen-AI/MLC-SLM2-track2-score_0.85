#!/usr/bin/env python3
"""Rewrite one top-level path field in JSONL records without changing the input."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Tuple


def rewrite_record(record: dict, field: str, old_prefix: str, new_prefix: str) -> Tuple[dict, bool]:
    value = record.get(field)
    if not isinstance(value, str) or not value.startswith(old_prefix):
        return record, False
    updated = dict(record)
    updated[field] = new_prefix + value[len(old_prefix) :]
    return updated, True


def iter_jsonl(path: Path) -> Iterable[Tuple[int, dict]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected an object in {path}:{line_number}")
            yield line_number, value


def rewrite_file(
    input_path: Path,
    output_path: Path,
    field: str,
    old_prefix: str,
    new_prefix: str,
    overwrite: bool = False,
) -> Tuple[int, int]:
    if input_path.resolve() == output_path.resolve():
        raise ValueError("--output must differ from --input; in-place rewriting is disabled")
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {output_path}; pass --overwrite to replace it")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    changed = 0
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for _, record in iter_jsonl(input_path):
            record, was_changed = rewrite_record(record, field, old_prefix, new_prefix)
            total += 1
            changed += int(was_changed)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return total, changed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Source JSONL file.")
    parser.add_argument("--output", required=True, type=Path, help="New JSONL file.")
    parser.add_argument("--field", default="path", help="Top-level path field to rewrite.")
    parser.add_argument("--old-prefix", required=True)
    parser.add_argument("--new-prefix", required=True)
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing an existing output file.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    total, changed = rewrite_file(
        args.input,
        args.output,
        field=args.field,
        old_prefix=args.old_prefix,
        new_prefix=args.new_prefix,
        overwrite=args.overwrite,
    )
    print(f"Records: {total}; rewritten: {changed}; output: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
