#!/usr/bin/env python
"""Prepare train/eval splits for Medical-CXR-VQA with optional image-level isolation."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


IMAGE_FIELDS = ["image", "image_path", "img", "path", "filename", "file_name"]


def load_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        records: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records
    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8-sig") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and isinstance(data.get("data"), list):
            return data["data"]
    raise ValueError("Split preparation currently supports local .jsonl or .json inputs")


def dump_records(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".jsonl":
        with path.open("w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return
    with path.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def detect_image_field(records: list[dict[str, Any]]) -> str | None:
    columns = {key for record in records for key in record.keys()}
    for field in IMAGE_FIELDS:
        if field in columns:
            return field
    return None


def image_key(record: dict[str, Any], image_field: str | None) -> str:
    if image_field is None:
        return f"row:{id(record)}"
    value = record.get(image_field)
    if isinstance(value, list):
        value = value[0] if value else ""
    return str(value)


def image_level_split(
    records: list[dict[str, Any]],
    image_field: str | None,
    train_size: int,
    eval_size: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[image_key(record, image_field)].append(record)

    rng = random.Random(seed)
    keys = list(groups.keys())
    rng.shuffle(keys)

    eval_records: list[dict[str, Any]] = []
    train_records: list[dict[str, Any]] = []

    for key in keys:
        target = eval_records if len(eval_records) < eval_size else train_records
        target.extend(groups[key])
        if len(eval_records) >= eval_size and len(train_records) >= train_size:
            break

    eval_records = eval_records[:eval_size]
    train_records = train_records[:train_size]

    train_images = {image_key(record, image_field) for record in train_records}
    eval_images = {image_key(record, image_field) for record in eval_records}
    meta = {
        "image_level_split": True,
        "image_field": image_field,
        "train_images": len(train_images),
        "eval_images": len(eval_images),
        "overlap_images": sorted(train_images & eval_images),
    }
    return train_records, eval_records, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--image-root", default=None, help="Recorded in split metadata; paths are not rewritten here")
    parser.add_argument("--train-output", default="data_processed/medical_cxr_vqa_train_15k.jsonl")
    parser.add_argument("--eval-output", default="data_processed/medical_cxr_vqa_eval_500.jsonl")
    parser.add_argument("--train-size", type=int, default=15000)
    parser.add_argument("--eval-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-output", default="reports/medical_cxr_vqa_split_report.json")
    args = parser.parse_args()

    records = load_records(Path(args.input))
    rng = random.Random(args.seed)
    rng.shuffle(records)
    image_field = detect_image_field(records)
    train_records, eval_records, split_meta = image_level_split(
        records, image_field, args.train_size, args.eval_size, args.seed
    )

    dump_records(Path(args.train_output), train_records)
    dump_records(Path(args.eval_output), eval_records)

    report = {
        "input": args.input,
        "image_root": args.image_root,
        "seed": args.seed,
        "requested_train_size": args.train_size,
        "requested_eval_size": args.eval_size,
        "actual_train_size": len(train_records),
        "actual_eval_size": len(eval_records),
        **split_meta,
    }
    report_path = Path(args.report_output)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Wrote train split to {args.train_output}")
    print(f"Wrote eval split to {args.eval_output}")
    print(f"Wrote split report to {report_path}")


if __name__ == "__main__":
    main()

