#!/usr/bin/env python
"""Build a required image manifest from CXR VQA split files."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


IMAGE_FIELDS = ["image", "image_path", "img", "path", "filename", "file_name"]


def load_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    with path.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("data"), list):
        return data["data"]
    raise ValueError(f"Unsupported JSON shape: {path}")


def detect_image_field(records: list[dict[str, Any]], explicit: str | None) -> str:
    if explicit:
        return explicit
    columns = {key for record in records for key in record.keys()}
    for field in IMAGE_FIELDS:
        if field in columns:
            return field
    raise ValueError(f"Could not detect image field. Available columns: {sorted(columns)}")


def iter_image_values(record: dict[str, Any], image_field: str) -> list[str]:
    value = record.get(image_field)
    values = value if isinstance(value, list) else [value]
    return [str(item).strip() for item in values if item is not None and str(item).strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True, help="Train/eval JSONL or JSON files")
    parser.add_argument("--image-field", default=None)
    parser.add_argument("--image-root", default=None)
    parser.add_argument("--manifest-output", default="data_processed/required_images.txt")
    parser.add_argument("--missing-output", default="reports/required_images_missing.txt")
    parser.add_argument("--report-output", default="reports/required_images_manifest_report.json")
    args = parser.parse_args()

    all_records: list[dict[str, Any]] = []
    per_file_rows: dict[str, int] = {}
    for input_path_str in args.inputs:
        input_path = Path(input_path_str)
        records = load_records(input_path)
        all_records.extend(records)
        per_file_rows[str(input_path)] = len(records)

    image_field = detect_image_field(all_records, args.image_field)
    counter: Counter[str] = Counter()
    for record in all_records:
        for image in iter_image_values(record, image_field):
            counter[image] += 1

    images = sorted(counter)
    image_root = Path(args.image_root) if args.image_root else None
    missing: list[str] = []
    existing = 0
    if image_root is not None:
        for image in images:
            if (image_root / image).exists():
                existing += 1
            else:
                missing.append(image)

    manifest_path = Path(args.manifest_output)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as f:
        for image in images:
            f.write(image + "\n")

    missing_path = Path(args.missing_output)
    missing_path.parent.mkdir(parents=True, exist_ok=True)
    with missing_path.open("w", encoding="utf-8") as f:
        for image in missing:
            f.write(image + "\n")

    report = {
        "inputs": per_file_rows,
        "image_field": image_field,
        "image_root": args.image_root,
        "rows": len(all_records),
        "unique_images": len(images),
        "existing_images": existing if image_root is not None else None,
        "missing_images": len(missing) if image_root is not None else None,
        "available_rate": round(existing / len(images), 4) if image_root is not None and images else None,
        "manifest_output": str(manifest_path),
        "missing_output": str(missing_path),
        "top_images_by_qa_count": counter.most_common(20),
    }

    report_path = Path(args.report_output)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Wrote image manifest to {manifest_path}")
    print(f"Wrote missing image list to {missing_path}")
    print(f"Wrote report to {report_path}")


if __name__ == "__main__":
    main()

