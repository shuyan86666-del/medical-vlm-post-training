#!/usr/bin/env python
"""Inspect auxiliary MIMIC-CXR zip archives without extracting them."""

from __future__ import annotations

import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any


CANDIDATE_KEYWORDS = [
    "report",
    "scene",
    "graph",
    "attribute",
    "object",
    "bbox",
    "relation",
    "silver",
    "gold",
    "csv",
    "json",
    "txt",
]


def suffix_of(name: str) -> str:
    lower = name.lower()
    for suffix in [".csv.gz", ".json.gz", ".txt.gz"]:
        if lower.endswith(suffix):
            return suffix
    return Path(lower).suffix or "<none>"


def inspect_archive(path: Path, max_candidates: int) -> dict[str, Any]:
    with zipfile.ZipFile(path) as zf:
        infos = [info for info in zf.infolist() if not info.is_dir()]
        suffix_counts = Counter(suffix_of(info.filename) for info in infos)
        top_counts = Counter(info.filename.split("/", 1)[0] for info in infos)
        total_size = sum(info.file_size for info in infos)
        compressed_size = sum(info.compress_size for info in infos)

        candidates = []
        for info in infos:
            lower = info.filename.lower()
            if any(keyword in lower for keyword in CANDIDATE_KEYWORDS):
                candidates.append(
                    {
                        "name": info.filename,
                        "size_mb": round(info.file_size / 1024 / 1024, 3),
                        "compressed_mb": round(info.compress_size / 1024 / 1024, 3),
                    }
                )
        candidates.sort(key=lambda item: (-item["size_mb"], item["name"]))

        largest = sorted(infos, key=lambda info: info.file_size, reverse=True)[:max_candidates]

        return {
            "archive": str(path),
            "exists": path.exists(),
            "file_count": len(infos),
            "total_uncompressed_gb": round(total_size / 1024 / 1024 / 1024, 4),
            "total_compressed_gb": round(compressed_size / 1024 / 1024 / 1024, 4),
            "suffix_counts": suffix_counts.most_common(),
            "top_level_counts": top_counts.most_common(30),
            "largest_files": [
                {
                    "name": info.filename,
                    "size_mb": round(info.file_size / 1024 / 1024, 3),
                    "compressed_mb": round(info.compress_size / 1024 / 1024, 3),
                }
                for info in largest
            ],
            "candidate_files": candidates[:max_candidates],
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archives", nargs="+", required=True, help="One or more zip archive paths.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-candidates", type=int, default=80)
    args = parser.parse_args()

    reports = []
    for archive in args.archives:
        path = Path(archive)
        if not path.exists():
            reports.append({"archive": str(path), "exists": False, "error": "file not found"})
            continue
        reports.append(inspect_archive(path, args.max_candidates))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump({"archives": reports}, f, ensure_ascii=False, indent=2)
    print(f"Wrote archive inventory to {output}")


if __name__ == "__main__":
    main()
