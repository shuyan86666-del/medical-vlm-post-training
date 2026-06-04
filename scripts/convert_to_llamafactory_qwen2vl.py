#!/usr/bin/env python
"""Convert CXR VQA samples to LLaMA-Factory Qwen2.5-VL SFT format."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


QUESTION_FIELDS = ["question", "query", "instruction", "prompt"]
ANSWER_FIELDS = ["answer", "response", "output"]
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
    raise ValueError("Conversion currently supports local .jsonl or .json inputs")


def pick_field(records: list[dict[str, Any]], candidates: list[str], explicit: str | None) -> str:
    if explicit:
        return explicit
    columns = {key for record in records for key in record.keys()}
    for candidate in candidates:
        if candidate in columns:
            return candidate
    raise ValueError(f"Could not detect field from candidates: {candidates}. Available columns: {sorted(columns)}")


def normalize_image_value(value: Any, image_root: str | None) -> list[str]:
    values = value if isinstance(value, list) else [value]
    images: list[str] = []
    for item in values:
        if item is None or str(item).strip() == "":
            continue
        path = Path(str(item))
        if image_root and not path.is_absolute():
            path = Path(image_root) / path
        images.append(str(path))
    return images


def convert_record(
    record: dict[str, Any],
    question_field: str,
    answer_field: str,
    image_field: str,
    image_root: str | None,
) -> dict[str, Any]:
    question = str(record.get(question_field, "")).strip()
    answer = str(record.get(answer_field, "")).strip()
    images = normalize_image_value(record.get(image_field), image_root)
    if not question or not answer or not images:
        raise ValueError("Record is missing question, answer, or image")

    # LLaMA-Factory image datasets require images and <image> tags to have the same count.
    image_tags = " ".join(["<image>"] * len(images))
    return {
        "instruction": f"{image_tags}\n{question}",
        "input": "",
        "output": answer,
        "images": images,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--image-root", default=None)
    parser.add_argument("--question-field", default=None)
    parser.add_argument("--answer-field", default=None)
    parser.add_argument("--image-field", default=None)
    parser.add_argument("--dataset-info-output", default=None)
    parser.add_argument("--dataset-name", default="cxr_vqa_train")
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    records = load_records(Path(args.input))
    if args.max_samples is not None:
        records = records[: args.max_samples]
    question_field = pick_field(records, QUESTION_FIELDS, args.question_field)
    answer_field = pick_field(records, ANSWER_FIELDS, args.answer_field)
    image_field = pick_field(records, IMAGE_FIELDS, args.image_field)

    converted = [
        convert_record(record, question_field, answer_field, image_field, args.image_root)
        for record in records
    ]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(converted, f, ensure_ascii=False, indent=2)

    if args.dataset_info_output:
        dataset_info_path = Path(args.dataset_info_output)
        if dataset_info_path.exists():
            with dataset_info_path.open("r", encoding="utf-8-sig") as f:
                dataset_info = json.load(f)
        else:
            dataset_info = {}
        dataset_info = {
            **dataset_info,
            args.dataset_name: {
                "file_name": output_path.name,
                "columns": {
                    "prompt": "instruction",
                    "query": "input",
                    "response": "output",
                    "images": "images",
                },
            }
        }
        dataset_info_path.parent.mkdir(parents=True, exist_ok=True)
        with dataset_info_path.open("w", encoding="utf-8") as f:
            json.dump(dataset_info, f, ensure_ascii=False, indent=2)

    print(f"Wrote LLaMA-Factory data to {output_path}")
    if args.dataset_info_output:
        print(f"Wrote dataset_info entry to {args.dataset_info_output}")


if __name__ == "__main__":
    main()
