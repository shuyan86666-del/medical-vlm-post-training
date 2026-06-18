#!/usr/bin/env python
"""Build a compact Markdown gallery for CXR VQA improvements, regressions, and hallucinations."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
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
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[.;:!?]+$", "", text)
    return text


def relaxed_match(prediction: Any, reference: Any) -> bool:
    pred = normalize(prediction)
    ref = normalize(reference)
    if pred == ref:
        return True
    if len(ref) >= 3 and ref in pred:
        return True
    if len(pred) >= 3 and pred in ref:
        return True
    return False


def yes_no_label(text: Any) -> str | None:
    norm = normalize(text)
    first = norm.split(" ")[0] if norm else ""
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


def row_key(row: dict[str, Any], index: int) -> str:
    keys = ["subject_id", "study_id", "dicom_id", "question"]
    if all(key in row for key in keys):
        return "||".join(str(row.get(key, "")) for key in keys)
    return str(index)


def flags_for(row: dict[str, Any], prediction_field: str = "prediction") -> list[str]:
    qtype = pick_question_type(row)
    answer = normalize(row.get("answer"))
    prediction = normalize(row.get(prediction_field))
    answer_yn = yes_no_label(answer)
    pred_yn = yes_no_label(prediction)
    flags: list[str] = []

    if answer_yn == "no" and pred_yn == "yes":
        flags.append("false_positive_yes_no")
    if answer_yn == "yes" and pred_yn == "no":
        flags.append("false_negative_yes_no")
    if qtype == "location" and not relaxed_match(prediction, answer):
        flags.append("location_mismatch")
    if qtype == "level" and not relaxed_match(prediction, answer):
        flags.append("severity_level_mismatch")
    if qtype == "type" and not relaxed_match(prediction, answer):
        flags.append("finding_type_mismatch")
    if len(prediction.split()) > 12:
        flags.append("verbose_answer")
    return flags


def case_entry(row: dict[str, Any], base_row: dict[str, Any] | None, sft_name: str) -> dict[str, Any]:
    return {
        "question_type": pick_question_type(row),
        "question": row.get("question"),
        "answer": row.get("answer"),
        "base_prediction": base_row.get("prediction") if base_row else None,
        f"{sft_name}_prediction": row.get("prediction"),
        "image": row.get("path"),
        "flags": flags_for(row),
    }


def pick_cases(
    base_rows: list[dict[str, Any]],
    sft_rows: list[dict[str, Any]],
    sft_name: str,
    max_per_section: int,
) -> dict[str, list[dict[str, Any]]]:
    base_by_key = {row_key(row, idx): row for idx, row in enumerate(base_rows)}
    sections: dict[str, list[dict[str, Any]]] = defaultdict(list)

    priority_qtypes = ["presence", "view", "location", "level", "abnormality", "type"]

    def add(section: str, case: dict[str, Any]) -> None:
        if len(sections[section]) < max_per_section:
            sections[section].append(case)

    for idx, row in enumerate(sft_rows):
        base_row = base_by_key.get(row_key(row, idx))
        if base_row is None:
            continue
        base_ok = relaxed_match(base_row.get("prediction", ""), row.get("answer", ""))
        sft_ok = relaxed_match(row.get("prediction", ""), row.get("answer", ""))
        qtype = pick_question_type(row)
        case = case_entry(row, base_row, sft_name)
        flags = flags_for(row)

        if not base_ok and sft_ok:
            add("improvements", case)
            if qtype in priority_qtypes:
                add(f"improvements_{qtype}", case)
        elif base_ok and not sft_ok:
            add("regressions", case)
            if qtype in priority_qtypes:
                add(f"regressions_{qtype}", case)
        elif not sft_ok and flags:
            add("hallucination_or_risk_cases", case)
            for flag in flags:
                add(f"flag_{flag}", case)

    return dict(sections)


def write_gallery(
    sections: dict[str, list[dict[str, Any]]],
    output_path: Path,
    base_name: str,
    sft_name: str,
) -> None:
    lines = [
        "# CXR VQA Badcase Gallery",
        "",
        f"- base run: `{base_name}`",
        f"- compared run: `{sft_name}`",
        "",
        "This gallery is for project reporting, interview discussion, and annotation QA review.",
        "",
    ]

    section_order = [
        ("improvements", "Representative Improvements"),
        ("improvements_presence", "Presence Improvements"),
        ("improvements_view", "View Improvements"),
        ("improvements_location", "Location Improvements"),
        ("regressions", "Regressions"),
        ("regressions_location", "Location Regressions"),
        ("regressions_level", "Level Regressions"),
        ("hallucination_or_risk_cases", "Hallucination Or Risk Cases"),
        ("flag_false_positive_yes_no", "False Positive Yes/No"),
        ("flag_false_negative_yes_no", "False Negative Yes/No"),
        ("flag_verbose_answer", "Verbose Answer"),
    ]

    for key, title in section_order:
        cases = sections.get(key, [])
        if not cases:
            continue
        lines.extend(["", f"## {title}", ""])
        for idx, case in enumerate(cases, start=1):
            compared_prediction = case.get(f"{sft_name}_prediction")
            lines.extend(
                [
                    f"### Case {idx}",
                    "",
                    f"- question_type: `{case.get('question_type')}`",
                    f"- question: {case.get('question')}",
                    f"- answer: `{case.get('answer')}`",
                    f"- base_prediction: `{case.get('base_prediction')}`",
                    f"- {sft_name}_prediction: `{compared_prediction}`",
                    f"- flags: {', '.join(case.get('flags') or [])}",
                    f"- image: `{case.get('image')}`",
                    "",
                ]
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-outputs", required=True)
    parser.add_argument("--sft-outputs", required=True)
    parser.add_argument("--base-name", default="base")
    parser.add_argument("--sft-name", default="sft")
    parser.add_argument("--output-md", default="reports/badcase_gallery.md")
    parser.add_argument("--output-json", default="reports/badcase_gallery.json")
    parser.add_argument("--max-per-section", type=int, default=8)
    args = parser.parse_args()

    base_rows = load_jsonl(Path(args.base_outputs))
    sft_rows = load_jsonl(Path(args.sft_outputs))
    sections = pick_cases(base_rows, sft_rows, args.sft_name, args.max_per_section)

    json_path = Path(args.output_json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "base_outputs": args.base_outputs,
                "sft_outputs": args.sft_outputs,
                "base_name": args.base_name,
                "sft_name": args.sft_name,
                "sections": sections,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    write_gallery(sections, Path(args.output_md), args.base_name, args.sft_name)
    print(f"Wrote JSON gallery to {json_path}")
    print(f"Wrote Markdown gallery to {args.output_md}")


if __name__ == "__main__":
    main()
