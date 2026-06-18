#!/usr/bin/env python
"""Copy required MIMIC-CXR-JPG images from a larger local tree into project image root."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def read_manifest(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig") as f:
        return [line.strip().replace("\\", "/") for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, help="Text file with one relative image path per line")
    parser.add_argument("--source-root", required=True, help="Root containing files/pXX/... image paths")
    parser.add_argument("--dest-root", required=True, help="Destination root, usually /root/yijia-tmp/datasets/MIMIC-CXR-JPG")
    parser.add_argument("--report-output", default="reports/copy_required_images_report.json")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    manifest = read_manifest(Path(args.manifest))
    source_root = Path(args.source_root)
    dest_root = Path(args.dest_root)

    copied = 0
    already_exists = 0
    missing: list[str] = []
    failed: list[dict[str, str]] = []

    for rel_path in manifest:
        src = source_root / rel_path
        dst = dest_root / rel_path
        if not src.exists():
            missing.append(rel_path)
            continue
        if dst.exists() and dst.stat().st_size > 0:
            already_exists += 1
            continue
        if args.dry_run:
            continue
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied += 1
        except Exception as exc:  # noqa: BLE001
            failed.append({"path": rel_path, "error": repr(exc)})

    report = {
        "manifest": args.manifest,
        "source_root": str(source_root),
        "dest_root": str(dest_root),
        "dry_run": args.dry_run,
        "requested_images": len(manifest),
        "copied": copied,
        "already_exists": already_exists,
        "missing": len(missing),
        "failed": failed,
        "missing_examples": missing[:100],
    }

    report_path = Path(args.report_output)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

