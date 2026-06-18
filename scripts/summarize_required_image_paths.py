#!/usr/bin/env python
"""Summarize required MIMIC image paths by p-folder, subject, and study."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--report-output", default="reports/required_image_path_summary.json")
    args = parser.parse_args()

    with Path(args.manifest).open("r", encoding="utf-8-sig") as f:
        paths = [line.strip().replace("\\", "/") for line in f if line.strip()]

    p_folder = Counter()
    subject = Counter()
    study = Counter()
    malformed = []
    for path in paths:
        parts = path.split("/")
        if len(parts) < 5 or parts[0] != "files":
            malformed.append(path)
            continue
        p_folder[parts[1]] += 1
        subject["/".join(parts[:3])] += 1
        study["/".join(parts[:4])] += 1

    report = {
        "manifest": args.manifest,
        "images": len(paths),
        "p_folders": p_folder.most_common(),
        "unique_subjects": len(subject),
        "unique_studies": len(study),
        "top_subjects": subject.most_common(30),
        "top_studies": study.most_common(30),
        "malformed_count": len(malformed),
        "malformed_examples": malformed[:20],
    }

    output_path = Path(args.report_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

