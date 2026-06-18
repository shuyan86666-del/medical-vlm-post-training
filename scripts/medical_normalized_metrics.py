#!/usr/bin/env python
"""Evaluate CXR VQA outputs with lightweight medical label normalization."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


YES_VALUES = {"yes", "y", "true"}
NO_VALUES = {"no", "n", "false"}
QUESTION_TYPE_FIELDS = ["question_type", "type", "category", "question_category"]

SEVERITY_SYNONYMS = {
    "trace": "minimal",
    "tiny": "minimal",
    "minimal": "minimal",
    "slight": "mild",
    "mild": "mild",
    "small": "mild",
    "minor": "mild",
    "moderate": "moderate",
    "medium": "moderate",
    "large": "large",
    "severe": "large",
    "marked": "large",
    "extensive": "large",
}

SIDE_TERMS = {
    "left": "left",
    "lt": "left",
    "right": "right",
    "rt": "right",
    "bilateral": "bilateral",
    "both": "bilateral",
    "bibasal": "bilateral",
    "bibasilar": "bilateral",
}

REGION_TERMS = {
    "apex": "apical",
    "apical": "apical",
    "upper": "upper",
    "suprahilar": "upper",
    "mid": "middle",
    "middle": "middle",
    "lower": "lower",
    "base": "base",
    "basal": "base",
    "basilar": "base",
    "costophrenic": "base",
    "hilar": "hilar",
    "hilum": "hilar",
    "perihilar": "hilar",
    "retrocardiac": "retrocardiac",
    "cardiac": "cardiac",
    "pleural": "pleural",
    "lung": "lung",
    "lobe": "lung",
    "area": "area",
}

FINDING_SYNONYMS = {
    "airspace opacity": "opacity",
    "opacification": "opacity",
    "infiltrate": "opacity",
    "infiltration": "opacity",
    "consolidation": "opacity",
    "effusion": "pleural effusion",
    "pleural effusions": "pleural effusion",
    "pneumothoraces": "pneumothorax",
    "atelectatic": "atelectasis",
    "enlarged cardiac silhouette": "cardiomegaly",
    "enlarged heart": "cardiomegaly",
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_text(text: Any) -> str:
    text = str(text or "").strip().lower()
    text = re.sub(r"[_/-]+", " ", text)
    text = re.sub(r"[^a-z0-9,\s]+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokens(text: Any) -> list[str]:
    return normalize_text(text).split()


def relaxed_match(prediction: Any, reference: Any) -> bool:
    pred = normalize_text(prediction)
    ref = normalize_text(reference)
    if pred == ref:
        return True
    if len(ref) >= 3 and ref in pred:
        return True
    if len(pred) >= 3 and pred in ref:
        return True
    return False


def yes_no_label(text: Any) -> str | None:
    toks = tokens(text)
    if not toks:
        return None
    if toks[0] in YES_VALUES:
        return "yes"
    if toks[0] in NO_VALUES:
        return "no"
    return None


def pick_question_type(row: dict[str, Any]) -> str:
    for field in QUESTION_TYPE_FIELDS:
        if row.get(field):
            return str(row[field])
    return "UNKNOWN"


def normalize_severity(text: Any) -> str:
    toks = tokens(text)
    for tok in toks:
        if tok in SEVERITY_SYNONYMS:
            return SEVERITY_SYNONYMS[tok]
    return normalize_text(text)


def location_components(text: Any) -> set[str]:
    comps: set[str] = set()
    for tok in tokens(text):
        if tok in SIDE_TERMS:
            comps.add(f"side:{SIDE_TERMS[tok]}")
        if tok in REGION_TERMS:
            comps.add(f"region:{REGION_TERMS[tok]}")
    return comps


def normalize_location_match(prediction: Any, reference: Any) -> bool:
    if relaxed_match(prediction, reference):
        return True
    pred = location_components(prediction)
    ref = location_components(reference)
    if not pred or not ref:
        return False
    ref_sides = {x for x in ref if x.startswith("side:")}
    pred_sides = {x for x in pred if x.startswith("side:")}
    ref_regions = {x for x in ref if x.startswith("region:")}
    pred_regions = {x for x in pred if x.startswith("region:")}

    side_ok = not ref_sides or bool(ref_sides & pred_sides)
    region_ok = not ref_regions or bool(ref_regions & pred_regions)
    return side_ok and region_ok


def normalize_finding_phrase(text: str) -> str:
    norm = normalize_text(text)
    for source, target in sorted(FINDING_SYNONYMS.items(), key=lambda item: len(item[0]), reverse=True):
        norm = re.sub(rf"\b{re.escape(source)}\b", target, norm)
    norm = re.sub(r"\bpleural pleural effusion\b", "pleural effusion", norm)
    return norm.strip()


def split_labels(text: Any) -> set[str]:
    norm = normalize_text(text)
    parts = re.split(r",| and | with ", norm)
    labels = {normalize_finding_phrase(part) for part in parts if normalize_finding_phrase(part)}
    return labels


def f1_score(prediction: Any, reference: Any) -> tuple[float | None, int, int, int]:
    pred = split_labels(prediction)
    ref = split_labels(reference)
    if not ref:
        return None, 0, 0, 0
    tp = len(pred & ref)
    fp = len(pred - ref)
    fn = len(ref - pred)
    if tp == 0:
        return 0.0, tp, fp, fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return f1, tp, fp, fn


def normalized_match(row: dict[str, Any], prediction_field: str, answer_field: str) -> bool:
    qtype = pick_question_type(row)
    prediction = row.get(prediction_field, "")
    answer = row.get(answer_field, "")
    if relaxed_match(prediction, answer):
        return True
    if qtype == "level":
        return normalize_severity(prediction) == normalize_severity(answer)
    if qtype == "location":
        return normalize_location_match(prediction, answer)
    if qtype in {"abnormality", "type"}:
        pred_labels = split_labels(prediction)
        ref_labels = split_labels(answer)
        return bool(ref_labels) and bool(pred_labels & ref_labels)
    return False


def summarize(rows: list[dict[str, Any]], prediction_field: str, answer_field: str) -> dict[str, Any]:
    counts = Counter()
    grouped = defaultdict(Counter)
    f1_by_type = defaultdict(list)
    component_examples: list[dict[str, Any]] = []

    for row in rows:
        qtype = pick_question_type(row)
        exact = normalize_text(row.get(prediction_field, "")) == normalize_text(row.get(answer_field, ""))
        relaxed = relaxed_match(row.get(prediction_field, ""), row.get(answer_field, ""))
        norm_ok = normalized_match(row, prediction_field, answer_field)
        answer_yn = yes_no_label(row.get(answer_field, ""))
        pred_yn = yes_no_label(row.get(prediction_field, ""))
        yes_no_applicable = answer_yn is not None
        yes_no_correct = yes_no_applicable and answer_yn == pred_yn

        counts["rows"] += 1
        counts["exact"] += int(exact)
        counts["relaxed"] += int(relaxed)
        counts["normalized"] += int(norm_ok)
        counts["yes_no_total"] += int(yes_no_applicable)
        counts["yes_no_correct"] += int(yes_no_correct)

        grouped[qtype]["rows"] += 1
        grouped[qtype]["exact"] += int(exact)
        grouped[qtype]["relaxed"] += int(relaxed)
        grouped[qtype]["normalized"] += int(norm_ok)
        grouped[qtype]["yes_no_total"] += int(yes_no_applicable)
        grouped[qtype]["yes_no_correct"] += int(yes_no_correct)

        if qtype in {"abnormality", "type"}:
            f1, tp, fp, fn = f1_score(row.get(prediction_field, ""), row.get(answer_field, ""))
            if f1 is not None:
                f1_by_type[qtype].append(f1)
                grouped[qtype]["label_tp"] += tp
                grouped[qtype]["label_fp"] += fp
                grouped[qtype]["label_fn"] += fn

        if not relaxed and norm_ok and len(component_examples) < 20:
            component_examples.append(
                {
                    "question_type": qtype,
                    "question": row.get("question"),
                    "answer": row.get(answer_field),
                    "prediction": row.get(prediction_field),
                    "image": row.get("path"),
                }
            )

    def ratio(num: int, den: int) -> float | None:
        return round(num / den, 4) if den else None

    def macro_f1(values: list[float]) -> float | None:
        return round(sum(values) / len(values), 4) if values else None

    grouped_report = {}
    for qtype, c in sorted(grouped.items()):
        item = {
            "rows": c["rows"],
            "exact_match": ratio(c["exact"], c["rows"]),
            "relaxed_accuracy": ratio(c["relaxed"], c["rows"]),
            "medical_normalized_accuracy": ratio(c["normalized"], c["rows"]),
            "yes_no_accuracy": ratio(c["yes_no_correct"], c["yes_no_total"]),
        }
        if qtype in f1_by_type:
            tp = c["label_tp"]
            fp = c["label_fp"]
            fn = c["label_fn"]
            precision = ratio(tp, tp + fp)
            recall = ratio(tp, tp + fn)
            f1 = (
                round(2 * precision * recall / (precision + recall), 4)
                if precision is not None and recall is not None and precision + recall
                else None
            )
            item["label_macro_f1"] = macro_f1(f1_by_type[qtype])
            item["label_micro_precision"] = precision
            item["label_micro_recall"] = recall
            item["label_micro_f1"] = f1
        grouped_report[qtype] = item

    return {
        "rows": counts["rows"],
        "exact_match": ratio(counts["exact"], counts["rows"]),
        "relaxed_accuracy": ratio(counts["relaxed"], counts["rows"]),
        "medical_normalized_accuracy": ratio(counts["normalized"], counts["rows"]),
        "yes_no_accuracy": ratio(counts["yes_no_correct"], counts["yes_no_total"]),
        "question_type_grouped": grouped_report,
        "normalization_only_correct_examples": component_examples,
    }


def write_markdown(report: dict[str, Any], output_path: Path) -> None:
    lines = [
        "# Medical Normalized VQA Metrics",
        "",
        "These metrics add lightweight normalization for severity, location, and multi-label finding answers.",
        "",
        "## Overall",
        "",
        "| Rows | Exact | Relaxed | Medical normalized | Yes/No |",
        "|---:|---:|---:|---:|---:|",
        (
            f"| {report['rows']} | {report['exact_match']} | {report['relaxed_accuracy']} | "
            f"{report['medical_normalized_accuracy']} | {report['yes_no_accuracy']} |"
        ),
        "",
        "## Question Types",
        "",
        "| Type | Rows | Exact | Relaxed | Medical normalized | Yes/No | Label micro F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for qtype, item in report["question_type_grouped"].items():
        lines.append(
            "| "
            f"{qtype} | {item['rows']} | {item['exact_match']} | {item['relaxed_accuracy']} | "
            f"{item['medical_normalized_accuracy']} | {item['yes_no_accuracy']} | {item.get('label_micro_f1')} |"
        )

    lines.extend(["", "## Normalization-Only Correct Examples", ""])
    for idx, case in enumerate(report["normalization_only_correct_examples"], start=1):
        lines.extend(
            [
                f"### Case {idx}",
                "",
                f"- question_type: `{case.get('question_type')}`",
                f"- question: {case.get('question')}",
                f"- answer: `{case.get('answer')}`",
                f"- prediction: `{case.get('prediction')}`",
                f"- image: `{case.get('image')}`",
                "",
            ]
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--answer-field", default="answer")
    parser.add_argument("--prediction-field", default="prediction")
    parser.add_argument("--output-json", default="reports/medical_normalized_metrics.json")
    parser.add_argument("--output-md", default="reports/medical_normalized_metrics.md")
    args = parser.parse_args()

    rows = load_jsonl(Path(args.input))
    report = summarize(rows, args.prediction_field, args.answer_field)
    report["input"] = args.input
    report["answer_field"] = args.answer_field
    report["prediction_field"] = args.prediction_field

    json_path = Path(args.output_json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    write_markdown(report, Path(args.output_md))
    print(f"Wrote JSON report to {json_path}")
    print(f"Wrote Markdown report to {args.output_md}")


if __name__ == "__main__":
    main()
