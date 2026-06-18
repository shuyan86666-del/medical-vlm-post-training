#!/usr/bin/env python
"""Build a presence-balanced replay SFT subset from the 15k training split."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


QUESTION_TYPE_FIELDS = ["question_type", "type", "category", "question_category"]
YES_VALUES = {"yes", "y", "true"}
NO_VALUES = {"no", "n", "false"}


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


def normalize(text: Any) -> str:
    text = str(text or "").strip().lower()
    text = re.sub(r"[_/-]+", " ", text)
    text = re.sub(r"[^a-z0-9,\s]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def pick_question_type(row: dict[str, Any]) -> str:
    for field in QUESTION_TYPE_FIELDS:
        if row.get(field):
            return str(row[field])
    return "UNKNOWN"


def yes_no_label(text: Any) -> str | None:
    norm = normalize(text)
    first = norm.split(" ")[0] if norm else ""
    if first in YES_VALUES:
        return "yes"
    if first in NO_VALUES:
        return "no"
    return None


def stable_key(row: dict[str, Any]) -> str:
    keys = ["subject_id", "study_id", "dicom_id", "question", "answer", "path"]
    return "||".join(str(row.get(key, "")) for key in keys)


def contains_target_finding(row: dict[str, Any], targets: set[str]) -> bool:
    question = normalize(row.get("question", ""))
    return any(target in question for target in targets)


def sample_rows(rows: list[dict[str, Any]], n: int, rng: random.Random) -> list[dict[str, Any]]:
    if n <= 0 or not rows:
        return []
    if len(rows) >= n:
        return rng.sample(rows, n)
    return [rng.choice(rows) for _ in range(n)]


def add_bucket(
    selected: list[dict[str, Any]],
    bucket_name: str,
    rows: list[dict[str, Any]],
    quota: int,
    rng: random.Random,
    sampled_counts: Counter,
) -> None:
    chosen = sample_rows(rows, quota, rng)
    for row in chosen:
        copied = dict(row)
        copied["_subset_source"] = bucket_name
        selected.append(copied)
    sampled_counts[bucket_name] += len(chosen)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="data_processed/medical_cxr_vqa_presence_balanced_replay_6k.jsonl")
    parser.add_argument("--report-output", default="reports/presence_balanced_replay_6k_subset_report.json")
    parser.add_argument("--seed", type=int, default=2028)
    parser.add_argument(
        "--target-findings",
        default="pneumothorax,pleural effusion,effusion,edema,consolidation,pneumonia,fracture,lymphadenopathy,atelectasis,opacity",
    )
    parser.add_argument("--target-positive-presence", type=int, default=1800)
    parser.add_argument("--other-positive-presence", type=int, default=600)
    parser.add_argument("--negative-presence", type=int, default=1200)
    parser.add_argument("--abnormality-yes", type=int, default=500)
    parser.add_argument("--abnormality-no", type=int, default=500)
    parser.add_argument("--view-replay", type=int, default=300)
    parser.add_argument("--general-replay", type=int, default=1100)
    args = parser.parse_args()

    rows = load_jsonl(Path(args.input))
    rng = random.Random(args.seed)
    targets = {normalize(item) for item in args.target_findings.split(",") if normalize(item)}

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        qtype = pick_question_type(row)
        yn = yes_no_label(row.get("answer"))
        if qtype == "presence" and yn == "yes" and contains_target_finding(row, targets):
            buckets["target_positive_presence"].append(row)
        elif qtype == "presence" and yn == "yes":
            buckets["other_positive_presence"].append(row)
        elif qtype == "presence" and yn == "no":
            buckets["negative_presence"].append(row)
        elif qtype == "abnormality" and yn == "yes":
            buckets["abnormality_yes"].append(row)
        elif qtype == "abnormality" and yn == "no":
            buckets["abnormality_no"].append(row)
        elif qtype == "view":
            buckets["view_replay"].append(row)
        buckets["all"].append(row)

    selected: list[dict[str, Any]] = []
    sampled_counts: Counter = Counter()
    quotas = {
        "target_positive_presence": args.target_positive_presence,
        "other_positive_presence": args.other_positive_presence,
        "negative_presence": args.negative_presence,
        "abnormality_yes": args.abnormality_yes,
        "abnormality_no": args.abnormality_no,
        "view_replay": args.view_replay,
    }
    for bucket_name, quota in quotas.items():
        add_bucket(selected, bucket_name, buckets[bucket_name], quota, rng, sampled_counts)

    selected_keys = {stable_key(row) for row in selected}
    replay_pool = [row for row in rows if stable_key(row) not in selected_keys]
    add_bucket(selected, "general_replay", replay_pool, args.general_replay, rng, sampled_counts)
    rng.shuffle(selected)

    write_jsonl(Path(args.output), selected)
    qtype_counter = Counter(pick_question_type(row) for row in selected)
    answer_counter = Counter(normalize(row.get("answer")) for row in selected)
    source_counter = Counter(str(row.get("_subset_source", "UNKNOWN")) for row in selected)
    key_counter = Counter(stable_key(row) for row in selected)
    duplicate_rows = sum(count - 1 for count in key_counter.values() if count > 1)
    image_counter = Counter(str(row.get("path", "")) for row in selected)

    report = {
        "input": args.input,
        "output": args.output,
        "seed": args.seed,
        "target_findings": sorted(targets),
        "rows": len(selected),
        "quotas": quotas | {"general_replay": args.general_replay},
        "source_counts": {name: len(buckets[name]) for name in quotas},
        "replay_pool_count": len(replay_pool),
        "sampled_counts": dict(sampled_counts),
        "duplicate_rows_due_to_oversampling": duplicate_rows,
        "question_type_distribution": qtype_counter.most_common(),
        "answer_distribution_top30": answer_counter.most_common(30),
        "subset_source_distribution": source_counter.most_common(),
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
