#!/usr/bin/env python
"""Audit Medical-CXR-VQA from local files or a Hugging Face dataset name."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


QUESTION_FIELDS = ["question", "query", "instruction", "prompt"]
ANSWER_FIELDS = ["answer", "response", "output"]
IMAGE_FIELDS = ["image", "image_path", "img", "path", "filename", "file_name"]
QUESTION_TYPE_FIELDS = ["question_type", "type", "category", "question_category"]
YES_VALUES = {"yes", "y", "true"}
NO_VALUES = {"no", "n", "false"}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_no}: {exc}") from exc
    return rows


def read_json(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ["data", "train", "validation", "test"]:
            if isinstance(data.get(key), list):
                return data[key]
    raise ValueError("JSON input must be a list or a dict containing a list under data/train/validation/test")


def load_rows(input_arg: str, split: str | None) -> list[dict[str, Any]]:
    path = Path(input_arg)
    if path.exists():
        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            return read_jsonl(path)
        if suffix == ".json":
            return read_json(path)
        if suffix == ".parquet":
            try:
                import pandas as pd
            except ImportError as exc:
                raise RuntimeError("Reading parquet requires pandas and pyarrow/fastparquet") from exc
            return pd.read_parquet(path).to_dict(orient="records")
        if suffix == ".csv":
            try:
                import pandas as pd
            except ImportError as exc:
                raise RuntimeError("Reading csv requires pandas") from exc
            return pd.read_csv(path).to_dict(orient="records")
        raise ValueError(f"Unsupported local input suffix: {suffix}")

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("HF dataset loading requires the datasets package") from exc

    dataset = load_dataset(input_arg, split=split or "train")
    return [dict(row) for row in dataset]


def pick_field(columns: Iterable[str], candidates: list[str]) -> str | None:
    column_set = set(columns)
    for candidate in candidates:
        if candidate in column_set:
            return candidate
    return None


def answer_token(text: Any) -> str:
    return str(text).strip().lower().rstrip(".。")


def summarize_lengths(lengths: list[int]) -> dict[str, Any]:
    if not lengths:
        return {"count": 0}
    sorted_lengths = sorted(lengths)
    return {
        "count": len(lengths),
        "min": min(lengths),
        "max": max(lengths),
        "mean": round(statistics.mean(lengths), 2),
        "median": statistics.median(sorted_lengths),
        "p90": sorted_lengths[int(0.9 * (len(sorted_lengths) - 1))],
        "p95": sorted_lengths[int(0.95 * (len(sorted_lengths) - 1))],
    }


def resolve_image_path(value: Any, image_root: Path | None) -> Path | None:
    if value is None:
        return None
    if isinstance(value, list):
        value = value[0] if value else None
    if value is None:
        return None
    path = Path(str(value))
    if path.is_absolute():
        return path
    if image_root is not None:
        return image_root / path
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="HF dataset name or local json/jsonl/parquet/csv path")
    parser.add_argument("--split", default=None, help="HF split name when --input is a dataset name")
    parser.add_argument("--image-root", default=None)
    parser.add_argument("--output", default="reports/medical_cxr_vqa_audit.json")
    args = parser.parse_args()

    rows = load_rows(args.input, args.split)
    columns = sorted({key for row in rows for key in row.keys()})
    question_field = pick_field(columns, QUESTION_FIELDS)
    answer_field = pick_field(columns, ANSWER_FIELDS)
    image_field = pick_field(columns, IMAGE_FIELDS)
    question_type_field = pick_field(columns, QUESTION_TYPE_FIELDS)
    image_root = Path(args.image_root) if args.image_root else None

    answer_lengths: list[int] = []
    question_type_counter: Counter[str] = Counter()
    yes_no_counter: Counter[str] = Counter()
    image_counter: Counter[str] = Counter()
    image_exists = 0
    image_checked = 0
    missing_required = defaultdict(int)

    for row in rows:
        if question_field is None or not str(row.get(question_field, "")).strip():
            missing_required["question"] += 1
        if answer_field is None or not str(row.get(answer_field, "")).strip():
            missing_required["answer"] += 1
        if answer_field is not None:
            answer = str(row.get(answer_field, ""))
            answer_lengths.append(len(answer.split()))
            token = answer_token(answer)
            if token in YES_VALUES:
                yes_no_counter["yes"] += 1
            elif token in NO_VALUES:
                yes_no_counter["no"] += 1
            else:
                yes_no_counter["other"] += 1
        if question_type_field is not None:
            question_type_counter[str(row.get(question_type_field, "UNKNOWN") or "UNKNOWN")] += 1
        if image_field is not None:
            raw_image = row.get(image_field)
            if isinstance(raw_image, list):
                image_key = str(raw_image[0]) if raw_image else ""
            else:
                image_key = str(raw_image) if raw_image is not None else ""
            if image_key:
                image_counter[image_key] += 1
            image_path = resolve_image_path(raw_image, image_root)
            if image_path is not None:
                image_checked += 1
                if image_path.exists():
                    image_exists += 1

    repeated_counts = list(image_counter.values())
    report = {
        "input": args.input,
        "split": args.split,
        "image_root": args.image_root,
        "rows": len(rows),
        "columns": columns,
        "detected_fields": {
            "question": question_field,
            "answer": answer_field,
            "image": image_field,
            "question_type": question_type_field,
        },
        "missing_required": dict(missing_required),
        "question_type_distribution": question_type_counter.most_common(),
        "answer_length_distribution": summarize_lengths(answer_lengths),
        "yes_no_distribution": dict(yes_no_counter),
        "image_path_availability": {
            "checked": image_checked,
            "exists": image_exists,
            "available_rate": round(image_exists / image_checked, 4) if image_checked else None,
        },
        "qa_per_image": {
            "unique_images": len(image_counter),
            "distribution": summarize_lengths(repeated_counts),
            "top_images": image_counter.most_common(20),
        },
        "split_recommendation": {
            "train_size": 15000,
            "eval_size": 500,
            "seed": 42,
            "prefer_image_level_split": True,
            "needs_field_confirmation": any(
                field is None for field in [question_field, answer_field, image_field]
            ),
        },
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Wrote audit report to {output_path}")


if __name__ == "__main__":
    main()

