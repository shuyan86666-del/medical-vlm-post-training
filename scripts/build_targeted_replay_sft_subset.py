#!/usr/bin/env python
"""Build a targeted SFT subset with general replay to reduce forgetting."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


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


def sample(rows: list[dict[str, Any]], n: int, rng: random.Random) -> list[dict[str, Any]]:
    if not rows or n <= 0:
        return []
    if len(rows) >= n:
        return rng.sample(rows, n)
    return [rng.choice(rows) for _ in range(n)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="data_processed/medical_cxr_vqa_targeted_replay_6k.jsonl")
    parser.add_argument("--report-output", default="reports/targeted_replay_6k_subset_report.json")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--location", type=int, default=1200)
    parser.add_argument("--level", type=int, default=900)
    parser.add_argument("--type", type=int, default=900)
    parser.add_argument("--abnormality", type=int, default=500)
    parser.add_argument("--presence-negative", type=int, default=300)
    parser.add_argument("--general-replay", type=int, default=2200)
    args = parser.parse_args()

    rows = load_jsonl(Path(args.input))
    rng = random.Random(args.seed)
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        qtype = str(row.get("question_type", "UNKNOWN"))
        if qtype == "presence" and answer_is_no(row):
            buckets["presence_negative"].append(row)
        buckets[qtype].append(row)

    selected: list[dict[str, Any]] = []
    quotas = {
        "location": args.location,
        "level": args.level,
        "type": args.type,
        "abnormality": args.abnormality,
        "presence_negative": args.presence_negative,
    }
    source_counts = {name: len(buckets[name]) for name in quotas}
    sampled_counts = {}
    selected_ids = set()

    for name, quota in quotas.items():
        chosen = sample(buckets[name], quota, rng)
        selected.extend(chosen)
        sampled_counts[name] = len(chosen)
        selected_ids.update(id(row) for row in chosen)

    replay_pool = [row for row in rows if id(row) not in selected_ids]
    replay = sample(replay_pool, args.general_replay, rng)
    selected.extend(replay)
    rng.shuffle(selected)

    write_jsonl(Path(args.output), selected)
    qtype_counter = Counter(str(row.get("question_type", "UNKNOWN")) for row in selected)
    answer_counter = Counter(str(row.get("answer", "")).strip().lower() for row in selected)
    image_counter = Counter(str(row.get("path", "")) for row in selected)

    report = {
        "input": args.input,
        "output": args.output,
        "seed": args.seed,
        "rows": len(selected),
        "hard_quotas": quotas,
        "general_replay": args.general_replay,
        "source_counts": source_counts,
        "sampled_counts": sampled_counts,
        "question_type_distribution": qtype_counter.most_common(),
        "top_answers": answer_counter.most_common(30),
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

