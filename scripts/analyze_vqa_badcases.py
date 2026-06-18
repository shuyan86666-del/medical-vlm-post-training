#!/usr/bin/env python
"""Analyze base vs SFT CXR VQA badcases and lightweight hallucination flags."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


YES_VALUES = {"yes", "y", "true"}
NO_VALUES = {"no", "n", "false"}
NEGATIVE_ANSWERS = {"no", "none", "normal", "negative", "no finding", "no findings"}
QUESTION_TYPE_FIELDS = ["question_type", "type", "category", "question_category"]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize(text: Any) -> str:
    text = str(text).strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[。！？!?;:]+$", "", text)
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
    token = norm.split(" ")[0] if norm else ""
    if token in YES_VALUES:
        return "yes"
    if token in NO_VALUES:
        return "no"
    return None


def split_findings(text: Any) -> set[str]:
    norm = normalize(text)
    parts = re.split(r"[,/;]| and | with ", norm)
    return {part.strip() for part in parts if part.strip()}


def row_id(row: dict[str, Any], index: int) -> str:
    keys = ["subject_id", "study_id", "dicom_id", "question"]
    if all(key in row for key in keys):
        return "||".join(str(row.get(key, "")) for key in keys)
    return str(index)


def qtype(row: dict[str, Any]) -> str:
    for field in QUESTION_TYPE_FIELDS:
        if row.get(field):
            return str(row[field])
    return "UNKNOWN"


def correctness(row: dict[str, Any], prediction_field: str = "prediction") -> dict[str, Any]:
    answer = row.get("answer", "")
    prediction = row.get(prediction_field, "")
    exact = normalize(prediction) == normalize(answer)
    relaxed = relaxed_match(prediction, answer)
    answer_yn = yes_no_label(answer)
    pred_yn = yes_no_label(prediction)
    return {
        "exact": exact,
        "relaxed": relaxed,
        "answer_yn": answer_yn,
        "pred_yn": pred_yn,
        "yes_no_applicable": answer_yn is not None,
        "yes_no_correct": answer_yn is not None and answer_yn == pred_yn,
    }


def hallucination_flags(row: dict[str, Any], prediction_field: str = "prediction") -> list[str]:
    answer = normalize(row.get("answer", ""))
    prediction = normalize(row.get(prediction_field, ""))
    question = normalize(row.get("question", ""))
    qt = qtype(row)
    flags: list[str] = []

    answer_yn = yes_no_label(answer)
    pred_yn = yes_no_label(prediction)
    if answer_yn == "no" and pred_yn == "yes":
        flags.append("false_positive_yes_no")
    if answer_yn == "yes" and pred_yn == "no":
        flags.append("false_negative_yes_no")

    if answer in NEGATIVE_ANSWERS and prediction not in NEGATIVE_ANSWERS and pred_yn != "no":
        flags.append("normal_or_negative_answer_predicted_abnormal")

    if qt == "abnormality":
        answer_findings = split_findings(answer)
        pred_findings = split_findings(prediction)
        unsupported = pred_findings - answer_findings
        missing = answer_findings - pred_findings
        if answer_findings and unsupported:
            flags.append("unsupported_finding")
        if answer_findings and missing:
            flags.append("missing_reference_finding")

    if qt == "location" and prediction and not relaxed_match(prediction, answer):
        flags.append("location_mismatch")

    if qt == "level" and prediction and not relaxed_match(prediction, answer):
        flags.append("severity_level_mismatch")

    if qt == "type" and prediction and not relaxed_match(prediction, answer):
        flags.append("finding_type_mismatch")

    if len(prediction.split()) > 20:
        flags.append("overlong_answer")

    if "is there" in question and answer_yn == "no" and pred_yn not in {"no", None}:
        flags.append("presence_question_overcall")

    return flags


def compact_case(row: dict[str, Any], base_row: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "subject_id": row.get("subject_id"),
        "study_id": row.get("study_id"),
        "dicom_id": row.get("dicom_id"),
        "question_type": qtype(row),
        "question": row.get("question"),
        "answer": row.get("answer"),
        "base_prediction": base_row.get("prediction") if base_row else None,
        "sft_prediction": row.get("prediction"),
        "image": row.get("path"),
        "flags": hallucination_flags(row),
    }


def metric_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter()
    grouped = defaultdict(Counter)
    for row in rows:
        c = correctness(row)
        qt = qtype(row)
        counts["total"] += 1
        counts["exact"] += int(c["exact"])
        counts["relaxed"] += int(c["relaxed"])
        counts["yes_no_total"] += int(c["yes_no_applicable"])
        counts["yes_no_correct"] += int(c["yes_no_correct"])
        grouped[qt]["total"] += 1
        grouped[qt]["exact"] += int(c["exact"])
        grouped[qt]["relaxed"] += int(c["relaxed"])
        grouped[qt]["yes_no_total"] += int(c["yes_no_applicable"])
        grouped[qt]["yes_no_correct"] += int(c["yes_no_correct"])

    def ratio(num: int, den: int) -> float | None:
        return round(num / den, 4) if den else None

    return {
        "rows": counts["total"],
        "exact_match": ratio(counts["exact"], counts["total"]),
        "relaxed_accuracy": ratio(counts["relaxed"], counts["total"]),
        "yes_no_accuracy": ratio(counts["yes_no_correct"], counts["yes_no_total"]),
        "question_type_grouped": {
            qt: {
                "rows": c["total"],
                "exact_match": ratio(c["exact"], c["total"]),
                "relaxed_accuracy": ratio(c["relaxed"], c["total"]),
                "yes_no_accuracy": ratio(c["yes_no_correct"], c["yes_no_total"]),
            }
            for qt, c in sorted(grouped.items())
        },
    }


def write_markdown(report: dict[str, Any], output_path: Path) -> None:
    base = report["metrics"]["base"]
    sft = report["metrics"]["sft"]
    lines = [
        "# VQA Badcase And Hallucination Analysis",
        "",
        "## Overall",
        "",
        "| Metric | Base | SFT | Delta |",
        "|---|---:|---:|---:|",
    ]
    for key in ["exact_match", "relaxed_accuracy", "yes_no_accuracy"]:
        b = base.get(key)
        s = sft.get(key)
        d = round(s - b, 4) if b is not None and s is not None else None
        lines.append(f"| {key} | {b} | {s} | {d} |")

    lines.extend(
        [
            "",
            "## Buckets",
            "",
            f"- base wrong, SFT right: {report['bucket_counts']['base_wrong_sft_right']}",
            f"- base right, SFT wrong: {report['bucket_counts']['base_right_sft_wrong']}",
            f"- both wrong: {report['bucket_counts']['both_wrong']}",
            f"- both right: {report['bucket_counts']['both_right']}",
            "",
            "## Hallucination Flag Counts",
            "",
        ]
    )
    for flag, count in report["hallucination_flag_counts"]:
        lines.append(f"- `{flag}`: {count}")

    sections = [
        ("Representative Improvements", "base_wrong_sft_right_examples"),
        ("SFT Regressions", "base_right_sft_wrong_examples"),
        ("SFT Badcases", "sft_badcase_examples"),
        ("Hallucination Flag Examples", "hallucination_examples"),
    ]
    for title, key in sections:
        lines.extend(["", f"## {title}", ""])
        for idx, case in enumerate(report[key], start=1):
            lines.extend(
                [
                    f"### Case {idx}",
                    "",
                    f"- question_type: `{case.get('question_type')}`",
                    f"- question: {case.get('question')}",
                    f"- answer: `{case.get('answer')}`",
                    f"- base_prediction: `{case.get('base_prediction')}`",
                    f"- sft_prediction: `{case.get('sft_prediction')}`",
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
    parser.add_argument("--json-output", default="reports/vqa_badcase_analysis.json")
    parser.add_argument("--md-output", default="reports/vqa_badcase_analysis.md")
    parser.add_argument("--max-examples", type=int, default=20)
    args = parser.parse_args()

    base_rows = load_jsonl(Path(args.base_outputs))
    sft_rows = load_jsonl(Path(args.sft_outputs))
    base_by_id = {row_id(row, idx): row for idx, row in enumerate(base_rows)}

    bucket_counts = Counter()
    base_wrong_sft_right: list[dict[str, Any]] = []
    base_right_sft_wrong: list[dict[str, Any]] = []
    both_wrong: list[dict[str, Any]] = []
    hallucination_examples: list[dict[str, Any]] = []
    flag_counts = Counter()

    for idx, sft_row in enumerate(sft_rows):
        rid = row_id(sft_row, idx)
        base_row = base_by_id.get(rid)
        if base_row is None:
            continue
        base_correct = correctness(base_row)["relaxed"]
        sft_correct = correctness(sft_row)["relaxed"]
        flags = hallucination_flags(sft_row)
        flag_counts.update(flags)
        case = compact_case(sft_row, base_row)

        if not base_correct and sft_correct:
            bucket_counts["base_wrong_sft_right"] += 1
            if len(base_wrong_sft_right) < args.max_examples:
                base_wrong_sft_right.append(case)
        elif base_correct and not sft_correct:
            bucket_counts["base_right_sft_wrong"] += 1
            if len(base_right_sft_wrong) < args.max_examples:
                base_right_sft_wrong.append(case)
        elif not base_correct and not sft_correct:
            bucket_counts["both_wrong"] += 1
            if len(both_wrong) < args.max_examples:
                both_wrong.append(case)
        else:
            bucket_counts["both_right"] += 1

        if flags and not sft_correct and len(hallucination_examples) < args.max_examples:
            hallucination_examples.append(case)

    report = {
        "base_outputs": args.base_outputs,
        "sft_outputs": args.sft_outputs,
        "metrics": {
            "base": metric_summary(base_rows),
            "sft": metric_summary(sft_rows),
        },
        "bucket_counts": dict(bucket_counts),
        "hallucination_flag_counts": flag_counts.most_common(),
        "base_wrong_sft_right_examples": base_wrong_sft_right,
        "base_right_sft_wrong_examples": base_right_sft_wrong,
        "sft_badcase_examples": both_wrong,
        "hallucination_examples": hallucination_examples,
    }

    json_path = Path(args.json_output)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    write_markdown(report, Path(args.md_output))
    print(f"Wrote JSON report to {json_path}")
    print(f"Wrote Markdown report to {args.md_output}")


if __name__ == "__main__":
    main()

