#!/usr/bin/env python
"""Build a study_id keyed text index from mimic-cxr-reports.zip."""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any


SECTION_NAMES = ["findings", "impression"]


def decode_bytes(data: bytes) -> str:
    for encoding in ["utf-8", "utf-8-sig", "latin-1"]:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_ids(member: str) -> tuple[str | None, str | None]:
    subject_id = None
    study_id = None
    subject_match = re.search(r"/p?(\d{7,8})(?:/|$)", "/" + member)
    study_match = re.search(r"/s?(\d{8})(?:\.txt|/|$)", "/" + member)
    if subject_match:
        subject_id = subject_match.group(1)
    if study_match:
        study_id = study_match.group(1)
    return subject_id, study_id


def extract_section(text: str, section: str) -> str:
    pattern = rf"(?is)\b{re.escape(section)}\s*:\s*(.*?)(?=\n\s*[A-Z][A-Z /_-]{{2,}}\s*:|\Z)"
    match = re.search(pattern, text)
    if not match:
        return ""
    return clean_text(match.group(1))


def iter_report_rows(zip_path: Path, max_files: int | None) -> tuple[list[dict[str, Any]], Counter]:
    rows: list[dict[str, Any]] = []
    stats = Counter()
    with zipfile.ZipFile(zip_path) as zf:
        txt_members = [info for info in zf.infolist() if (not info.is_dir()) and info.filename.lower().endswith(".txt")]
        txt_members.sort(key=lambda info: info.filename)
        for info in txt_members:
            if max_files is not None and len(rows) >= max_files:
                break
            subject_id, study_id = parse_ids(info.filename)
            if not study_id:
                stats["skipped_no_study_id"] += 1
                continue
            text = clean_text(decode_bytes(zf.read(info)))
            findings = extract_section(text, "findings")
            impression = extract_section(text, "impression")
            row = {
                "subject_id": subject_id,
                "study_id": study_id,
                "member": info.filename,
                "text": text,
                "findings": findings,
                "impression": impression,
                "text_chars": len(text),
                "findings_chars": len(findings),
                "impression_chars": len(impression),
            }
            rows.append(row)
            stats["reports"] += 1
            stats["with_findings"] += int(bool(findings))
            stats["with_impression"] += int(bool(impression))
    return rows, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports-zip", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--report-output", required=True)
    parser.add_argument("--max-files", type=int, default=None)
    args = parser.parse_args()

    zip_path = Path(args.reports_zip)
    rows, stats = iter_report_rows(zip_path, args.max_files)

    output_jsonl = Path(args.output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    unique_studies = len({row["study_id"] for row in rows})
    report = {
        "reports_zip": str(zip_path),
        "output_jsonl": str(output_jsonl),
        "rows": len(rows),
        "unique_studies": unique_studies,
        "duplicates_by_study_id": len(rows) - unique_studies,
        "stats": dict(stats),
        "examples": [
            {
                "study_id": row["study_id"],
                "member": row["member"],
                "findings_preview": row["findings"][:240],
                "impression_preview": row["impression"][:240],
            }
            for row in rows[:5]
        ],
    }

    report_output = Path(args.report_output)
    report_output.parent.mkdir(parents=True, exist_ok=True)
    with report_output.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Wrote {len(rows)} report rows to {output_jsonl}")
    print(f"Wrote report index summary to {report_output}")


if __name__ == "__main__":
    main()
