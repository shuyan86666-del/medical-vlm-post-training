#!/usr/bin/env python
"""Export Medical-CXR-VQA metadata from HF dataset or local files into JSONL."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


SUPPORTED_SUFFIXES = {".jsonl", ".json", ".parquet", ".csv"}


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
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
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
    raise ValueError(f"Unsupported JSON shape: {path}")


def read_local_file(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return read_jsonl(path)
    if suffix == ".json":
        return read_json(path)
    if suffix == ".parquet":
        import pandas as pd

        return pd.read_parquet(path).to_dict(orient="records")
    if suffix == ".csv":
        import pandas as pd

        return pd.read_csv(path).to_dict(orient="records")
    raise ValueError(f"Unsupported suffix: {path}")


def iter_local_files(path: Path) -> Iterable[Path]:
    if path.is_file():
        if path.suffix.lower() in SUPPORTED_SUFFIXES:
            yield path
        return
    for file_path in sorted(path.rglob("*")):
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_SUFFIXES:
            yield file_path


def load_local(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    files: list[str] = []
    for file_path in iter_local_files(path):
        loaded = read_local_file(file_path)
        rows.extend(loaded)
        files.append(str(file_path))
    if not rows:
        raise ValueError(f"No supported data files found under {path}")
    return rows, files


def load_hf(dataset_name: str, split: str | None) -> list[dict[str, Any]]:
    from datasets import load_dataset

    dataset = load_dataset(dataset_name, split=split or "train")
    return [dict(row) for row in dataset]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--hf-dataset", default=None)
    source.add_argument("--local-input", default=None)
    parser.add_argument("--split", default="train")
    parser.add_argument("--output", default="data_raw/medical_cxr_vqa.jsonl")
    parser.add_argument("--report", default="reports/medical_cxr_vqa_export_report.json")
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()

    source_files: list[str] = []
    if args.hf_dataset:
        rows = load_hf(args.hf_dataset, args.split)
        source_type = "hf_dataset"
    else:
        rows, source_files = load_local(Path(args.local_input))
        source_type = "local"

    if args.max_rows is not None:
        rows = rows[: args.max_rows]

    output_path = Path(args.output)
    write_jsonl(output_path, rows)

    columns = sorted({key for row in rows for key in row.keys()})
    report = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "source_type": source_type,
        "hf_dataset": args.hf_dataset,
        "local_input": args.local_input,
        "source_files": source_files,
        "split": args.split,
        "rows": len(rows),
        "columns": columns,
        "output": str(output_path),
        "max_rows": args.max_rows,
    }

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Wrote {len(rows)} rows to {output_path}")
    print(f"Wrote export report to {report_path}")


if __name__ == "__main__":
    main()

