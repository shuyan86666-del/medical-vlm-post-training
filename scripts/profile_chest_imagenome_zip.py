#!/usr/bin/env python
"""Profile chest-imagenome-dataset zip files before writing task-specific parsers."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import re
import zipfile
from collections import Counter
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


def suffix_of(name: str) -> str:
    lower = name.lower()
    for suffix in [".csv.gz", ".json.gz", ".jsonl.gz"]:
        if lower.endswith(suffix):
            return suffix
    return Path(lower).suffix or "<none>"


def read_member_text(zf: zipfile.ZipFile, info: zipfile.ZipInfo, max_bytes: int) -> str:
    data = zf.read(info)
    if info.filename.lower().endswith(".gz"):
        data = gzip.decompress(data)
    data = data[:max_bytes]
    for encoding in ["utf-8", "utf-8-sig", "latin-1"]:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def sample_csv(text: str) -> dict[str, Any]:
    reader = csv.reader(io.StringIO(text))
    rows = []
    for idx, row in enumerate(reader):
        rows.append(row)
        if idx >= 5:
            break
    return {
        "header": rows[0] if rows else [],
        "sample_rows": rows[1:4] if len(rows) > 1 else [],
    }


def sample_json(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if not stripped:
        return {"kind": "empty"}
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError:
        first_line = stripped.splitlines()[0]
        try:
            obj = json.loads(first_line)
        except json.JSONDecodeError:
            return {"kind": "unparsed", "preview": stripped[:500]}
    if isinstance(obj, dict):
        return {"kind": "dict", "keys": sorted(list(obj.keys()))[:80], "preview": {key: str(obj[key])[:120] for key in list(obj)[:10]}}
    if isinstance(obj, list):
        first = obj[0] if obj else None
        return {
            "kind": "list",
            "length_in_sample": len(obj),
            "first_type": type(first).__name__,
            "first_keys": sorted(list(first.keys()))[:80] if isinstance(first, dict) else None,
        }
    return {"kind": type(obj).__name__, "preview": str(obj)[:500]}


def collect_vqa_ids(path: Path | None) -> dict[str, set[str]]:
    if path is None:
        return {"dicom_ids": set(), "study_ids": set(), "path_basenames": set()}
    rows = load_jsonl(path)
    return {
        "dicom_ids": {str(row.get("dicom_id")) for row in rows if row.get("dicom_id")},
        "study_ids": {str(row.get("study_id")) for row in rows if row.get("study_id")},
        "path_basenames": {Path(str(row.get("path"))).stem for row in rows if row.get("path")},
    }


def profile(zip_path: Path, vqa_input: Path | None, max_files: int, max_bytes: int) -> dict[str, Any]:
    vqa_ids = collect_vqa_ids(vqa_input)
    with zipfile.ZipFile(zip_path) as zf:
        infos = [info for info in zf.infolist() if not info.is_dir()]
        suffix_counts = Counter(suffix_of(info.filename) for info in infos)
        candidate_infos = [
            info
            for info in infos
            if suffix_of(info.filename) in {".json", ".json.gz", ".jsonl", ".jsonl.gz", ".csv", ".csv.gz"}
        ]
        candidate_infos.sort(key=lambda info: (info.filename.count("/"), info.filename))

        member_name_hits = []
        for info in infos:
            stem = Path(info.filename).stem
            lower = info.filename.lower()
            hit_dicom = any(dicom_id and dicom_id in lower for dicom_id in list(vqa_ids["dicom_ids"])[:1000])
            hit_path_stem = stem in vqa_ids["path_basenames"]
            if hit_dicom or hit_path_stem:
                member_name_hits.append(info.filename)
                if len(member_name_hits) >= 30:
                    break

        samples = []
        for info in candidate_infos[:max_files]:
            item: dict[str, Any] = {
                "name": info.filename,
                "size_mb": round(info.file_size / 1024 / 1024, 3),
                "suffix": suffix_of(info.filename),
            }
            try:
                text = read_member_text(zf, info, max_bytes)
                if item["suffix"] in {".csv", ".csv.gz"}:
                    item["sample"] = sample_csv(text)
                else:
                    item["sample"] = sample_json(text)
                item["mentions_eval_dicom_in_sample"] = sum(1 for dicom_id in vqa_ids["dicom_ids"] if dicom_id and dicom_id in text)
                item["mentions_eval_study_in_sample"] = sum(1 for study_id in vqa_ids["study_ids"] if study_id and study_id in text)
            except Exception as exc:  # noqa: BLE001
                item["error"] = repr(exc)
            samples.append(item)

    return {
        "zip": str(zip_path),
        "vqa_input": str(vqa_input) if vqa_input else None,
        "file_count": len(infos),
        "suffix_counts": suffix_counts.most_common(),
        "structured_candidate_count": len(candidate_infos),
        "structured_samples": samples,
        "member_name_hits_against_vqa": member_name_hits,
        "vqa_id_counts": {key: len(value) for key, value in vqa_ids.items()},
        "next_step": "Use this profile to identify the scene graph / attribute files, then write a dedicated dicom_id-level aligner.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", required=True)
    parser.add_argument("--vqa-input", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-files", type=int, default=40)
    parser.add_argument("--max-bytes", type=int, default=200000)
    args = parser.parse_args()

    report = profile(Path(args.zip), Path(args.vqa_input) if args.vqa_input else None, args.max_files, args.max_bytes)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Wrote Chest ImaGenome profile to {output}")


if __name__ == "__main__":
    main()
