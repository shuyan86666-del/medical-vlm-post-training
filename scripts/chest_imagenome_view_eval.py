#!/usr/bin/env python
"""Evaluate view questions against Chest ImaGenome ViewPosition metadata."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import zipfile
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


def normalize(text: Any) -> str:
    text = str(text or "").strip().lower()
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def yes_no_label(text: Any) -> str | None:
    norm = normalize(text)
    if not norm:
        return None
    first = norm.split(" ")[0]
    if first in YES_VALUES:
        return "yes"
    if first in NO_VALUES:
        return "no"
    return None


def pick_question_type(row: dict[str, Any]) -> str:
    for field in QUESTION_TYPE_FIELDS:
        if row.get(field):
            return str(row[field])
    return "UNKNOWN"


def expected_view_from_question(question: Any) -> str | None:
    q = normalize(question)
    if re.search(r"\bpa\b", q):
        return "PA"
    if re.search(r"\bap\b", q):
        return "AP"
    if "lateral" in q:
        return "LATERAL"
    if "portable" in q:
        return "PORTABLE"
    return None


def find_view_csv_member(zip_path: Path, member_hint: str | None) -> str:
    with zipfile.ZipFile(zip_path) as zf:
        names = [name for name in zf.namelist() if name.lower().endswith(".csv")]
        if member_hint:
            matches = [name for name in names if member_hint in name]
            if matches:
                return matches[0]
        preferred = [name for name in names if name.endswith("utils/cxr-record-list_view.csv")]
        if preferred:
            return preferred[0]
        matches = [name for name in names if "record-list_view" in name.lower() or "view" in name.lower()]
        if matches:
            return matches[0]
    raise FileNotFoundError("Could not find a Chest ImaGenome ViewPosition CSV inside the zip.")


def load_view_index(zip_path: Path, member_hint: str | None) -> tuple[dict[str, dict[str, str]], str]:
    member = find_view_csv_member(zip_path, member_hint)
    index: dict[str, dict[str, str]] = {}
    with zipfile.ZipFile(zip_path) as zf:
        text = zf.read(member).decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    for row in reader:
        dicom_id = str(row.get("dicom_id") or "").strip()
        if not dicom_id:
            continue
        index[dicom_id] = {
            "subject_id": str(row.get("subject_id") or ""),
            "study_id": str(row.get("study_id") or ""),
            "dicom_id": dicom_id,
            "path": str(row.get("path") or ""),
            "ViewPosition": str(row.get("ViewPosition") or "").upper(),
        }
    return index, member


def gold_from_view_position(expected_view: str | None, view_position: str) -> str | None:
    if not expected_view or not view_position:
        return None
    view = view_position.upper()
    if expected_view == "PA":
        return "yes" if view == "PA" else "no"
    if expected_view == "AP":
        return "yes" if view == "AP" else "no"
    if expected_view == "LATERAL":
        return "yes" if "LATERAL" in view or view in {"LL", "LATERAL"} else "no"
    if expected_view == "PORTABLE":
        return "yes" if "PORTABLE" in view else "no"
    return None


def summarize(rows: list[dict[str, Any]], view_index: dict[str, dict[str, str]], max_examples: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    counts = Counter()
    by_expected_view: dict[str, Counter] = defaultdict(Counter)
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cases: list[dict[str, Any]] = []

    for row in rows:
        if pick_question_type(row) != "view":
            continue
        counts["view_rows"] += 1
        dicom_id = str(row.get("dicom_id") or "")
        meta = view_index.get(dicom_id)
        expected_view = expected_view_from_question(row.get("question"))
        answer = yes_no_label(row.get("answer"))
        prediction = yes_no_label(row.get("prediction"))
        if not meta:
            counts["missing_view_meta"] += 1
            continue
        metadata_gold = gold_from_view_position(expected_view, meta["ViewPosition"])
        item = {
            "question": row.get("question"),
            "answer": row.get("answer"),
            "prediction": row.get("prediction"),
            "dicom_id": dicom_id,
            "path": row.get("path"),
            "expected_view": expected_view,
            "metadata_view_position": meta["ViewPosition"],
            "metadata_gold": metadata_gold,
            "answer_label": answer,
            "prediction_label": prediction,
            "answer_matches_metadata": answer == metadata_gold if metadata_gold and answer else None,
            "prediction_matches_metadata": prediction == metadata_gold if metadata_gold and prediction else None,
        }
        cases.append(item)

        if metadata_gold is None:
            counts["unscored_view_meta"] += 1
            continue
        counts["scored_view_rows"] += 1
        counts["answer_matches_metadata"] += int(answer == metadata_gold)
        counts["prediction_matches_metadata"] += int(prediction == metadata_gold)
        by_expected_view[expected_view or "UNKNOWN"]["rows"] += 1
        by_expected_view[expected_view or "UNKNOWN"]["answer_matches_metadata"] += int(answer == metadata_gold)
        by_expected_view[expected_view or "UNKNOWN"]["prediction_matches_metadata"] += int(prediction == metadata_gold)

        if answer != metadata_gold and len(examples["vqa_answer_metadata_mismatch"]) < max_examples:
            examples["vqa_answer_metadata_mismatch"].append(item)
        if prediction != metadata_gold and len(examples["prediction_metadata_mismatch"]) < max_examples:
            examples["prediction_metadata_mismatch"].append(item)

    def ratio(num: int, den: int) -> float | None:
        return round(num / den, 4) if den else None

    report = {
        "overall": {
            "view_rows": counts["view_rows"],
            "missing_view_meta": counts["missing_view_meta"],
            "unscored_view_meta": counts["unscored_view_meta"],
            "scored_view_rows": counts["scored_view_rows"],
            "metadata_coverage": ratio(counts["view_rows"] - counts["missing_view_meta"], counts["view_rows"]),
            "vqa_answer_matches_metadata_rate": ratio(counts["answer_matches_metadata"], counts["scored_view_rows"]),
            "prediction_matches_metadata_rate": ratio(counts["prediction_matches_metadata"], counts["scored_view_rows"]),
        },
        "by_expected_view": {
            view: {
                "rows": counter["rows"],
                "vqa_answer_matches_metadata_rate": ratio(counter["answer_matches_metadata"], counter["rows"]),
                "prediction_matches_metadata_rate": ratio(counter["prediction_matches_metadata"], counter["rows"]),
            }
            for view, counter in sorted(by_expected_view.items())
        },
        "examples": examples,
    }
    return report, cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chest-imagenome-zip", required=True)
    parser.add_argument("--vqa-input", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-jsonl", default=None)
    parser.add_argument("--view-member-hint", default=None)
    parser.add_argument("--max-examples", type=int, default=20)
    args = parser.parse_args()

    view_index, member = load_view_index(Path(args.chest_imagenome_zip), args.view_member_hint)
    rows = load_jsonl(Path(args.vqa_input))
    report, cases = summarize(rows, view_index, args.max_examples)
    report["view_csv_member"] = member
    report["view_index_rows"] = len(view_index)

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    if args.output_jsonl:
        output_jsonl = Path(args.output_jsonl)
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with output_jsonl.open("w", encoding="utf-8") as f:
            for case in cases:
                f.write(json.dumps(case, ensure_ascii=False) + "\n")

    print(f"Wrote Chest ImaGenome view eval to {output_json}")
    if args.output_jsonl:
        print(f"Wrote view cases to {args.output_jsonl}")


if __name__ == "__main__":
    main()
