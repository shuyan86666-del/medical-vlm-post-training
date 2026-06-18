#!/usr/bin/env python
"""Align MIMIC-CXR reports to CXR VQA rows and check lightweight text support."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


QUESTION_TYPE_FIELDS = ["question_type", "type", "category", "question_category"]
NEGATIVE_ANSWERS = {"no", "none", "normal", "negative", "no finding", "no findings"}
SKIP_MENTION_VALUES = NEGATIVE_ANSWERS | {"yes", ""}
FINDING_SYNONYMS = {
    "opacity": ["opacity", "opacities", "opacification", "airspace disease", "infiltrate", "consolidation"],
    "pleural effusion": ["pleural effusion", "effusion"],
    "atelectasis": ["atelectasis", "atelectatic"],
    "pneumothorax": ["pneumothorax"],
    "edema": ["edema", "vascular congestion", "pulmonary vascular congestion"],
    "cardiomegaly": ["cardiomegaly", "enlarged cardiac silhouette", "enlarged heart"],
    "pneumonia": ["pneumonia"],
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


def pick_question_type(row: dict[str, Any]) -> str:
    for field in QUESTION_TYPE_FIELDS:
        if row.get(field):
            return str(row[field])
    return "UNKNOWN"


def split_labels(text: Any) -> list[str]:
    norm = normalize(text)
    if norm in SKIP_MENTION_VALUES:
        return []
    parts = re.split(r",| and | with ", norm)
    return [part.strip() for part in parts if part.strip() and part.strip() not in SKIP_MENTION_VALUES]


def expand_terms(label: str) -> set[str]:
    label = normalize(label)
    terms = {label}
    for key, values in FINDING_SYNONYMS.items():
        if label == key or label in values:
            terms.update(values)
    return {normalize(term) for term in terms if normalize(term)}


def text_mentions_label(text: str, label: str) -> bool:
    norm_text = f" {normalize(text)} "
    for term in expand_terms(label):
        if len(term) < 3:
            continue
        if re.search(rf"\b{re.escape(term)}\b", norm_text):
            return True
    return False


def finding_from_question(question: Any) -> str:
    q = normalize(question)
    patterns = [
        r"^is there evidence of (.+?) in this image",
        r"^is there evidence of (.+?) in ",
        r"^is there (.+?) in ",
        r"^is there (.+?)$",
    ]
    for pattern in patterns:
        match = re.search(pattern, q)
        if match:
            finding = re.sub(r"\b(the|a|an)\b", " ", match.group(1))
            return normalize(finding)
    return ""


def load_report_index(path: Path) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for row in load_jsonl(path):
        study_id = str(row.get("study_id") or "")
        if study_id and study_id not in index:
            index[study_id] = row
    return index


def support_status(row: dict[str, Any], report_text: str, field: str) -> dict[str, Any]:
    labels = split_labels(row.get(field))
    if not labels:
        return {"scored": False, "labels": [], "supported_labels": [], "unsupported_labels": []}
    supported = [label for label in labels if text_mentions_label(report_text, label)]
    unsupported = [label for label in labels if label not in supported]
    return {
        "scored": True,
        "labels": labels,
        "supported_labels": supported,
        "unsupported_labels": unsupported,
        "all_supported": len(unsupported) == 0,
        "any_supported": bool(supported),
    }


def summarize(vqa_rows: list[dict[str, Any]], report_index: dict[str, dict[str, Any]], max_examples: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    overall = Counter()
    by_qtype: dict[str, Counter] = defaultdict(Counter)
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    case_rows: list[dict[str, Any]] = []

    for row in vqa_rows:
        qtype = pick_question_type(row)
        study_id = str(row.get("study_id") or "")
        report = report_index.get(study_id)
        overall["rows"] += 1
        by_qtype[qtype]["rows"] += 1
        if not report:
            overall["missing_report"] += 1
            by_qtype[qtype]["missing_report"] += 1
            continue

        report_text = "\n".join([str(report.get("findings") or ""), str(report.get("impression") or ""), str(report.get("text") or "")])
        answer_support = support_status(row, report_text, "answer")
        prediction_support = support_status(row, report_text, "prediction")
        question_finding = finding_from_question(row.get("question"))
        question_finding_mentioned = bool(question_finding and text_mentions_label(report_text, question_finding))

        overall["matched_report"] += 1
        by_qtype[qtype]["matched_report"] += 1
        for prefix, item in [("answer", answer_support), ("prediction", prediction_support)]:
            if item["scored"]:
                overall[f"{prefix}_scored"] += 1
                overall[f"{prefix}_any_supported"] += int(item["any_supported"])
                overall[f"{prefix}_all_supported"] += int(item["all_supported"])
                by_qtype[qtype][f"{prefix}_scored"] += 1
                by_qtype[qtype][f"{prefix}_any_supported"] += int(item["any_supported"])
                by_qtype[qtype][f"{prefix}_all_supported"] += int(item["all_supported"])
        if question_finding:
            overall["question_finding_scored"] += 1
            overall["question_finding_mentioned"] += int(question_finding_mentioned)
            by_qtype[qtype]["question_finding_scored"] += 1
            by_qtype[qtype]["question_finding_mentioned"] += int(question_finding_mentioned)

        case = {
            "question_type": qtype,
            "study_id": study_id,
            "dicom_id": row.get("dicom_id"),
            "path": row.get("path"),
            "question": row.get("question"),
            "answer": row.get("answer"),
            "prediction": row.get("prediction"),
            "answer_support": answer_support,
            "prediction_support": prediction_support,
            "question_finding": question_finding,
            "question_finding_mentioned": question_finding_mentioned,
            "report_member": report.get("member"),
            "report_findings": report.get("findings"),
            "report_impression": report.get("impression"),
        }
        case_rows.append(case)

        if answer_support["scored"] and not answer_support["any_supported"] and len(examples["answer_not_in_report"]) < max_examples:
            examples["answer_not_in_report"].append(case)
        if prediction_support["scored"] and not prediction_support["any_supported"] and len(examples["prediction_not_in_report"]) < max_examples:
            examples["prediction_not_in_report"].append(case)
        if prediction_support["scored"] and prediction_support["any_supported"] and not answer_support["any_supported"] and len(examples["prediction_supported_answer_not"]) < max_examples:
            examples["prediction_supported_answer_not"].append(case)

    def rates(counter: Counter) -> dict[str, Any]:
        def ratio(num_key: str, den_key: str) -> float | None:
            den = counter[den_key]
            return round(counter[num_key] / den, 4) if den else None

        return {
            "rows": counter["rows"],
            "matched_report": counter["matched_report"],
            "missing_report": counter["missing_report"],
            "report_coverage": ratio("matched_report", "rows"),
            "answer_scored": counter["answer_scored"],
            "answer_any_supported_rate": ratio("answer_any_supported", "answer_scored"),
            "answer_all_supported_rate": ratio("answer_all_supported", "answer_scored"),
            "prediction_scored": counter["prediction_scored"],
            "prediction_any_supported_rate": ratio("prediction_any_supported", "prediction_scored"),
            "prediction_all_supported_rate": ratio("prediction_all_supported", "prediction_scored"),
            "question_finding_scored": counter["question_finding_scored"],
            "question_finding_mentioned_rate": ratio("question_finding_mentioned", "question_finding_scored"),
        }

    report = {
        "overall": rates(overall),
        "by_question_type": {qtype: rates(counter) for qtype, counter in sorted(by_qtype.items())},
        "examples": examples,
    }
    return report, case_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vqa-input", required=True, help="VQA JSONL, usually model outputs with prediction.")
    parser.add_argument("--report-index", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-jsonl", default=None)
    parser.add_argument("--max-examples", type=int, default=20)
    args = parser.parse_args()

    vqa_rows = load_jsonl(Path(args.vqa_input))
    report_index = load_report_index(Path(args.report_index))
    report, cases = summarize(vqa_rows, report_index, args.max_examples)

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

    print(f"Wrote report alignment summary to {output_json}")
    if args.output_jsonl:
        print(f"Wrote aligned cases to {args.output_jsonl}")


if __name__ == "__main__":
    main()
