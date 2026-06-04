#!/usr/bin/env python
"""Evaluate chest X-ray VQA outputs with lightweight metrics."""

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


def load_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    with path.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("data"), list):
        return data["data"]
    raise ValueError("Expected a JSON list, JSONL, or dict with data list")


def normalize(text: Any) -> str:
    text = str(text).strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[。！？!?.,;:]+$", "", text)
    return text


def relaxed_match(prediction: str, reference: str) -> bool:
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
    token = normalize(text).split(" ")[0] if normalize(text) else ""
    if token in YES_VALUES:
        return "yes"
    if token in NO_VALUES:
        return "no"
    return None


def pick_question_type(row: dict[str, Any]) -> str:
    for field in QUESTION_TYPE_FIELDS:
        if field in row and row[field]:
            return str(row[field])
    return "UNKNOWN"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="JSON/JSONL rows with answer and prediction fields")
    parser.add_argument("--answer-field", default="answer")
    parser.add_argument("--prediction-field", default="prediction")
    parser.add_argument("--output", default="reports/vqa_eval_report.json")
    args = parser.parse_args()

    rows = load_json_or_jsonl(Path(args.input))
    counts = Counter()
    grouped = defaultdict(Counter)

    for row in rows:
        answer = row.get(args.answer_field, "")
        prediction = row.get(args.prediction_field, "")
        qtype = pick_question_type(row)
        exact = normalize(prediction) == normalize(answer)
        relaxed = relaxed_match(prediction, answer)
        answer_yn = yes_no_label(answer)
        pred_yn = yes_no_label(prediction)
        yes_no_applicable = answer_yn is not None
        yes_no_correct = yes_no_applicable and answer_yn == pred_yn

        counts["total"] += 1
        counts["exact"] += int(exact)
        counts["relaxed"] += int(relaxed)
        counts["yes_no_total"] += int(yes_no_applicable)
        counts["yes_no_correct"] += int(yes_no_correct)

        grouped[qtype]["total"] += 1
        grouped[qtype]["exact"] += int(exact)
        grouped[qtype]["relaxed"] += int(relaxed)
        grouped[qtype]["yes_no_total"] += int(yes_no_applicable)
        grouped[qtype]["yes_no_correct"] += int(yes_no_correct)

    def ratio(num: int, den: int) -> float | None:
        return round(num / den, 4) if den else None

    report = {
        "input": args.input,
        "rows": counts["total"],
        "exact_match": ratio(counts["exact"], counts["total"]),
        "relaxed_accuracy": ratio(counts["relaxed"], counts["total"]),
        "yes_no_accuracy": ratio(counts["yes_no_correct"], counts["yes_no_total"]),
        "question_type_grouped": {
            qtype: {
                "rows": c["total"],
                "exact_match": ratio(c["exact"], c["total"]),
                "relaxed_accuracy": ratio(c["relaxed"], c["total"]),
                "yes_no_accuracy": ratio(c["yes_no_correct"], c["yes_no_total"]),
            }
            for qtype, c in grouped.items()
        },
        "hallucination_flags": {
            "status": "placeholder",
            "planned_flags": [
                "normal_image_predicted_abnormal",
                "unsupported_finding",
                "unsupported_body_location",
                "overconfident_diagnosis",
            ],
        },
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Wrote evaluation report to {output_path}")


if __name__ == "__main__":
    main()

