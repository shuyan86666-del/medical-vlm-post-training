#!/usr/bin/env python
"""Evaluate abnormality/type answers as multi-label predictions."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


QUESTION_TYPE_FIELDS = ["question_type", "type", "category", "question_category"]
DEFAULT_QTYPES = {"abnormality", "type"}
NEGATIVE_LABELS = {"no", "none", "normal", "negative", "no finding", "no findings"}
FINDING_SYNONYMS = {
    "airspace opacity": "opacity",
    "opacification": "opacity",
    "infiltrate": "opacity",
    "infiltrates": "opacity",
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


def normalize(text: Any) -> str:
    text = str(text or "").strip().lower()
    text = re.sub(r"[_/-]+", " ", text)
    text = re.sub(r"[^a-z0-9,\s]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def apply_synonyms(label: str) -> str:
    norm = normalize(label)
    for source, target in sorted(FINDING_SYNONYMS.items(), key=lambda item: len(item[0]), reverse=True):
        norm = re.sub(rf"\b{re.escape(source)}\b", target, norm)
    norm = re.sub(r"\bpleural pleural effusion\b", "pleural effusion", norm)
    return normalize(norm)


def split_labels(text: Any) -> set[str]:
    norm = normalize(text)
    if norm in NEGATIVE_LABELS:
        return {norm}
    parts = re.split(r",| and | with ", norm)
    labels = {apply_synonyms(part) for part in parts if apply_synonyms(part)}
    return labels


def pick_question_type(row: dict[str, Any]) -> str:
    for field in QUESTION_TYPE_FIELDS:
        if row.get(field):
            return str(row[field])
    return "UNKNOWN"


def f1_from_counts(tp: int, fp: int, fn: int) -> dict[str, float | None]:
    precision = round(tp / (tp + fp), 4) if tp + fp else None
    recall = round(tp / (tp + fn), 4) if tp + fn else None
    f1 = (
        round(2 * precision * recall / (precision + recall), 4)
        if precision is not None and recall is not None and precision + recall
        else None
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def compact_case(row: dict[str, Any], pred: set[str], ref: set[str], bucket: str) -> dict[str, Any]:
    return {
        "bucket": bucket,
        "question_type": pick_question_type(row),
        "question": row.get("question"),
        "answer": row.get("answer"),
        "prediction": row.get("prediction"),
        "reference_labels": sorted(ref),
        "predicted_labels": sorted(pred),
        "missing_labels": sorted(ref - pred),
        "unsupported_labels": sorted(pred - ref),
        "image": row.get("path"),
    }


def summarize(rows: list[dict[str, Any]], qtypes: set[str], max_examples: int) -> dict[str, Any]:
    overall = Counter()
    by_qtype: dict[str, Counter] = defaultdict(Counter)
    by_ref_label: dict[str, Counter] = defaultdict(Counter)
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in rows:
        qtype = pick_question_type(row)
        if qtype not in qtypes:
            continue
        ref = split_labels(row.get("answer"))
        pred = split_labels(row.get("prediction"))
        tp_labels = ref & pred
        fp_labels = pred - ref
        fn_labels = ref - pred

        overall["rows"] += 1
        overall["exact_label_set"] += int(pred == ref)
        overall["any_overlap"] += int(bool(tp_labels))
        overall["tp"] += len(tp_labels)
        overall["fp"] += len(fp_labels)
        overall["fn"] += len(fn_labels)

        by_qtype[qtype]["rows"] += 1
        by_qtype[qtype]["exact_label_set"] += int(pred == ref)
        by_qtype[qtype]["any_overlap"] += int(bool(tp_labels))
        by_qtype[qtype]["tp"] += len(tp_labels)
        by_qtype[qtype]["fp"] += len(fp_labels)
        by_qtype[qtype]["fn"] += len(fn_labels)

        for label in ref:
            by_ref_label[label]["rows"] += 1
            by_ref_label[label]["hit"] += int(label in pred)
            by_ref_label[label]["miss"] += int(label not in pred)
        for label in fp_labels:
            by_ref_label[label]["unsupported_predictions"] += 1

        if fn_labels and len(examples["missing_reference"]) < max_examples:
            examples["missing_reference"].append(compact_case(row, pred, ref, "missing_reference"))
        if fp_labels and len(examples["unsupported_prediction"]) < max_examples:
            examples["unsupported_prediction"].append(compact_case(row, pred, ref, "unsupported_prediction"))
        if tp_labels and (fp_labels or fn_labels) and len(examples["partial_overlap"]) < max_examples:
            examples["partial_overlap"].append(compact_case(row, pred, ref, "partial_overlap"))

    def row_metrics(counter: Counter) -> dict[str, Any]:
        item = {
            "rows": counter["rows"],
            "exact_label_set_accuracy": round(counter["exact_label_set"] / counter["rows"], 4)
            if counter["rows"]
            else None,
            "any_overlap_rate": round(counter["any_overlap"] / counter["rows"], 4) if counter["rows"] else None,
            "tp": counter["tp"],
            "fp": counter["fp"],
            "fn": counter["fn"],
        }
        item.update(f1_from_counts(counter["tp"], counter["fp"], counter["fn"]))
        return item

    labels = []
    for label, counter in by_ref_label.items():
        rows_with_label = counter["rows"]
        labels.append(
            {
                "label": label,
                "rows_with_label": rows_with_label,
                "hit": counter["hit"],
                "miss": counter["miss"],
                "recall": round(counter["hit"] / rows_with_label, 4) if rows_with_label else None,
                "unsupported_predictions": counter["unsupported_predictions"],
            }
        )
    labels.sort(key=lambda item: (-(item["miss"] + item["unsupported_predictions"]), item["label"]))

    return {
        "overall": row_metrics(overall),
        "by_question_type": {qtype: row_metrics(counter) for qtype, counter in sorted(by_qtype.items())},
        "top_labels_by_error": labels[:80],
        "examples": dict(examples),
    }


def write_markdown(report: dict[str, Any], output_path: Path) -> None:
    lines = [
        "# Abnormality / Type Multi-Label Metrics",
        "",
        "## Overall",
        "",
        "| Rows | Exact label set | Any overlap | Precision | Recall | F1 | TP | FP | FN |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    m = report["overall"]
    lines.append(
        "| "
        f"{m['rows']} | {m['exact_label_set_accuracy']} | {m['any_overlap_rate']} | "
        f"{m['precision']} | {m['recall']} | {m['f1']} | {m['tp']} | {m['fp']} | {m['fn']} |"
    )

    lines.extend(
        [
            "",
            "## By Question Type",
            "",
            "| Type | Rows | Exact label set | Any overlap | Precision | Recall | F1 | TP | FP | FN |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for qtype, item in report["by_question_type"].items():
        lines.append(
            "| "
            f"{qtype} | {item['rows']} | {item['exact_label_set_accuracy']} | {item['any_overlap_rate']} | "
            f"{item['precision']} | {item['recall']} | {item['f1']} | {item['tp']} | {item['fp']} | {item['fn']} |"
        )

    lines.extend(
        [
            "",
            "## Top Labels By Error",
            "",
            "| Label | Rows | Hit | Miss | Recall | Unsupported predictions |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for item in report["top_labels_by_error"][:30]:
        lines.append(
            "| "
            f"{item['label']} | {item['rows_with_label']} | {item['hit']} | {item['miss']} | "
            f"{item['recall']} | {item['unsupported_predictions']} |"
        )

    for bucket, title in [
        ("missing_reference", "Missing Reference Examples"),
        ("unsupported_prediction", "Unsupported Prediction Examples"),
        ("partial_overlap", "Partial Overlap Examples"),
    ]:
        lines.extend(["", f"## {title}", ""])
        for idx, case in enumerate(report["examples"].get(bucket, []), start=1):
            lines.extend(
                [
                    f"### Case {idx}",
                    "",
                    f"- question_type: `{case.get('question_type')}`",
                    f"- question: {case.get('question')}",
                    f"- answer: `{case.get('answer')}`",
                    f"- prediction: `{case.get('prediction')}`",
                    f"- missing_labels: `{case.get('missing_labels')}`",
                    f"- unsupported_labels: `{case.get('unsupported_labels')}`",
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
    parser.add_argument("--qtypes", default="abnormality,type")
    parser.add_argument("--output-json", default="reports/abnormality_multilabel_metrics.json")
    parser.add_argument("--output-md", default="reports/abnormality_multilabel_metrics.md")
    parser.add_argument("--max-examples", type=int, default=20)
    args = parser.parse_args()

    qtypes = {item.strip() for item in args.qtypes.split(",") if item.strip()} or DEFAULT_QTYPES
    rows = load_jsonl(Path(args.input))
    report = summarize(rows, qtypes, args.max_examples)
    report["input"] = args.input
    report["qtypes"] = sorted(qtypes)

    json_path = Path(args.output_json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    write_markdown(report, Path(args.output_md))
    print(f"Wrote JSON report to {json_path}")
    print(f"Wrote Markdown report to {args.output_md}")


if __name__ == "__main__":
    main()
