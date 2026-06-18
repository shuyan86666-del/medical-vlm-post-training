#!/usr/bin/env python
"""Build a targeted CXR VQA SFT subset for location/type/level enhancement."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DEFAULT_QUOTAS = {
    "location": 1500,
    "level": 1250,
    "type": 1000,
    "abnormality": 750,
    "presence_negative": 500,
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def answer_is_no(row: dict[str, Any]) -> bool:
    return str(row.get("answer", "")).strip().lower().rstrip(".。") == "no"


def sample_bucket(rows: list[dict[str, Any]], quota: int, rng: random.Random) -> list[dict[str, Any]]:
    if not rows:
        return []
    if len(rows) >= quota:
        return rng.sample(rows, quota)
    return [rng.choice(rows) for _ in range(quota)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="data_processed/medical_cxr_vqa_targeted_5k.jsonl")
    parser.add_argument("--report-output", default="reports/targeted_5k_subset_report.json")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--location", type=int, default=DEFAULT_QUOTAS["location"])
    parser.add_argument("--level", type=int, default=DEFAULT_QUOTAS["level"])
    parser.add_argument("--type", type=int, default=DEFAULT_QUOTAS["type"])
    parser.add_argument("--abnormality", type=int, default=DEFAULT_QUOTAS["abnormality"])
    parser.add_argument("--presence-negative", type=int, default=DEFAULT_QUOTAS["presence_negative"])
    args = parser.parse_args()

    rows = load_jsonl(Path(args.input))
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        qtype = str(row.get("question_type", "UNKNOWN"))
        if qtype == "presence" and answer_is_no(row):
            buckets["presence_negative"].append(row)
        else:
            buckets[qtype].append(row)

    quotas = {
        "location": args.location,
        "level": args.level,
        "type": args.type,
        "abnormality": args.abnormality,
        "presence_negative": args.presence_negative,
    }
    rng = random.Random(args.seed)
    selected: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}
    sampled_counts: dict[str, int] = {}
    oversampled: dict[str, bool] = {}

    for bucket_name, quota in quotas.items():
        bucket_rows = buckets[bucket_name]
        source_counts[bucket_name] = len(bucket_rows)
        sampled = sample_bucket(bucket_rows, quota, rng)
        selected.extend(sampled)
        sampled_counts[bucket_name] = len(sampled)
        oversampled[bucket_name] = len(bucket_rows) < quota

    rng.shuffle(selected)
    write_jsonl(Path(args.output), selected)

    qtype_counter = Counter(str(row.get("question_type", "UNKNOWN")) for row in selected)
    image_counter = Counter(str(row.get("path", "")) for row in selected)
    report = {
        "input": args.input,
        "output": args.output,
        "seed": args.seed,
        "rows": len(selected),
        "quotas": quotas,
        "source_counts": source_counts,
        "sampled_counts": sampled_counts,
        "oversampled": oversampled,
        "question_type_distribution": qtype_counter.most_common(),
        "unique_images": len(image_counter),
        "top_images": image_counter.most_common(20),
    }

    report_path = Path(args.report_output)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

