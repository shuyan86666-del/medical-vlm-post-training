#!/usr/bin/env python
"""Build yes/no confusion matrices for CXR VQA outputs."""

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
    text = re.sub(r"^[`'\" ]+|[`'\" .;:!?]+$", "", text)
    return text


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


def finding_from_question(question: Any) -> str:
    q = normalize(question)
    patterns = [
        r"^is there evidence of (.+?) in this image",
        r"^is there evidence of (.+?) in ",
        r"^is there (.+?) in ",
        r"^is there (.+?)\?$",
        r"^is there (.+)$",
    ]
    for pattern in patterns:
        match = re.search(pattern, q)
        if match:
            finding = match.group(1)
            finding = re.sub(r"\b(the|a|an)\b", " ", finding)
            finding = re.sub(r"\s+", " ", finding).strip()
            return finding or "UNKNOWN"
    return "UNKNOWN"


def update_confusion(counter: Counter, truth: str, pred: str | None) -> str:
    if truth == "yes" and pred == "yes":
        counter["tp"] += 1
        return "tp"
    if truth == "no" and pred == "no":
        counter["tn"] += 1
        return "tn"
    if truth == "no" and pred == "yes":
        counter["fp"] += 1
        return "fp"
    if truth == "yes" and pred == "no":
        counter["fn"] += 1
        return "fn"
    if truth == "yes":
        counter["unknown_positive"] += 1
        return "unknown_positive"
    counter["unknown_negative"] += 1
    return "unknown_negative"


def metrics(counter: Counter) -> dict[str, Any]:
    tp = counter["tp"]
    tn = counter["tn"]
    fp = counter["fp"]
    fn = counter["fn"]
    total = tp + tn + fp + fn + counter["unknown_positive"] + counter["unknown_negative"]
    scored = tp + tn + fp + fn

    def ratio(num: int, den: int) -> float | None:
        return round(num / den, 4) if den else None

    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    f1 = (
        round(2 * precision * recall / (precision + recall), 4)
        if precision is not None and recall is not None and precision + recall
        else None
    )
    return {
        "total_yes_no_rows": total,
        "scored_yes_no_rows": scored,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "unknown_positive": counter["unknown_positive"],
        "unknown_negative": counter["unknown_negative"],
        "accuracy": ratio(tp + tn, scored),
        "positive_precision": precision,
        "positive_recall_sensitivity": recall,
        "negative_specificity": specificity,
        "f1": f1,
        "false_positive_rate": ratio(fp, fp + tn),
        "false_negative_rate": ratio(fn, fn + tp),
        "unknown_rate": ratio(counter["unknown_positive"] + counter["unknown_negative"], total),
    }


def compact_case(row: dict[str, Any], bucket: str) -> dict[str, Any]:
    return {
        "bucket": bucket,
        "question_type": pick_question_type(row),
        "finding": finding_from_question(row.get("question")),
        "question": row.get("question"),
        "answer": row.get("answer"),
        "prediction": row.get("prediction"),
        "image": row.get("path"),
    }


def summarize(rows: list[dict[str, Any]], max_examples: int) -> dict[str, Any]:
    overall = Counter()
    by_qtype: dict[str, Counter] = defaultdict(Counter)
    by_finding: dict[str, Counter] = defaultdict(Counter)
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in rows:
        truth = yes_no_label(row.get("answer"))
        if truth is None:
            continue
        pred = yes_no_label(row.get("prediction"))
        qtype = pick_question_type(row)
        finding = finding_from_question(row.get("question"))

        bucket = update_confusion(overall, truth, pred)
        update_confusion(by_qtype[qtype], truth, pred)
        update_confusion(by_finding[finding], truth, pred)

        if bucket in {"fp", "fn", "unknown_positive", "unknown_negative"} and len(examples[bucket]) < max_examples:
            examples[bucket].append(compact_case(row, bucket))

    finding_items = []
    for finding, counter in by_finding.items():
        item = metrics(counter)
        item["finding"] = finding
        finding_items.append(item)
    finding_items.sort(
        key=lambda item: (
            -(item["fp"] + item["fn"]),
            item["finding"],
        )
    )

    return {
        "overall": metrics(overall),
        "by_question_type": {qtype: metrics(counter) for qtype, counter in sorted(by_qtype.items())},
        "top_findings_by_errors": finding_items[:50],
        "examples": dict(examples),
    }


def write_markdown(report: dict[str, Any], output_path: Path) -> None:
    lines = [
        "# Presence / Yes-No Confusion Matrix",
        "",
        "## Overall",
        "",
        "| Rows | TP | TN | FP | FN | Accuracy | Sensitivity | Specificity | FPR | FNR |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    m = report["overall"]
    lines.append(
        "| "
        f"{m['total_yes_no_rows']} | {m['tp']} | {m['tn']} | {m['fp']} | {m['fn']} | "
        f"{m['accuracy']} | {m['positive_recall_sensitivity']} | {m['negative_specificity']} | "
        f"{m['false_positive_rate']} | {m['false_negative_rate']} |"
    )

    lines.extend(
        [
            "",
            "## By Question Type",
            "",
            "| Type | Rows | TP | TN | FP | FN | Accuracy | Sensitivity | Specificity | FPR | FNR |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for qtype, item in report["by_question_type"].items():
        lines.append(
            "| "
            f"{qtype} | {item['total_yes_no_rows']} | {item['tp']} | {item['tn']} | {item['fp']} | {item['fn']} | "
            f"{item['accuracy']} | {item['positive_recall_sensitivity']} | {item['negative_specificity']} | "
            f"{item['false_positive_rate']} | {item['false_negative_rate']} |"
        )

    lines.extend(
        [
            "",
            "## Top Findings By FP+FN",
            "",
            "| Finding | Rows | FP | FN | Sensitivity | Specificity |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for item in report["top_findings_by_errors"][:20]:
        lines.append(
            "| "
            f"{item['finding']} | {item['total_yes_no_rows']} | {item['fp']} | {item['fn']} | "
            f"{item['positive_recall_sensitivity']} | {item['negative_specificity']} |"
        )

    for bucket, title in [("fp", "False Positive Examples"), ("fn", "False Negative Examples")]:
        lines.extend(["", f"## {title}", ""])
        for idx, case in enumerate(report["examples"].get(bucket, []), start=1):
            lines.extend(
                [
                    f"### Case {idx}",
                    "",
                    f"- question_type: `{case.get('question_type')}`",
                    f"- finding: `{case.get('finding')}`",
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
    parser.add_argument("--output-json", default="reports/presence_confusion_matrix.json")
    parser.add_argument("--output-md", default="reports/presence_confusion_matrix.md")
    parser.add_argument("--max-examples", type=int, default=20)
    args = parser.parse_args()

    rows = load_jsonl(Path(args.input))
    report = summarize(rows, args.max_examples)
    report["input"] = args.input

    json_path = Path(args.output_json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    write_markdown(report, Path(args.output_md))
    print(f"Wrote JSON report to {json_path}")
    print(f"Wrote Markdown report to {args.output_md}")


if __name__ == "__main__":
    main()
