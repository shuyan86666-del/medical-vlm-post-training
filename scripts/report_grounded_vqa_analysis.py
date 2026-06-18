#!/usr/bin/env python
"""Report-grounded CXR VQA analysis with negation and component support."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


QUESTION_TYPE_FIELDS = ["question_type", "type", "category", "question_category"]
ANALYSIS_VERSION = "report_grounded_v2.2"
YES_VALUES = {"yes", "y", "true"}
NO_VALUES = {"no", "n", "false"}
NEGATIVE_REPORT_HINTS = [
    "no acute cardiopulmonary",
    "no acute intrathoracic",
    "no acute pulmonary",
    "no acute disease",
    "no acute abnormality",
    "lungs are clear",
    "chest is clear",
]

FINDING_TERMS = {
    "atelectasis": ["atelectasis", "atelectatic"],
    "cardiomegaly": ["cardiomegaly", "enlarged cardiac silhouette", "enlarged heart"],
    "edema": ["edema", "vascular congestion", "pulmonary vascular congestion", "vascular engorgement"],
    "fracture": ["fracture", "rib fracture", "rib fractures"],
    "lung opacity": ["lung opacity", "opacity", "opacities", "opacification", "airspace disease"],
    "opacity": ["opacity", "opacities", "opacification", "airspace disease", "infiltrate", "consolidation"],
    "pleural effusion": ["pleural effusion", "effusion", "effusions"],
    "pneumonia": ["pneumonia", "infection", "infectious"],
    "pneumothorax": ["pneumothorax", "pneumothoraces"],
    "pulmonary edema": ["pulmonary edema", "edema", "vascular congestion"],
}

SIDE_TERMS = {
    "left": ["left", "lt"],
    "right": ["right", "rt"],
    "bilateral": ["bilateral", "both", "left and right", "right and left", "bibasal", "bibasilar"],
}

REGION_TERMS = {
    "apical": ["apical", "apex"],
    "upper": ["upper", "suprahilar"],
    "middle": ["middle", "mid"],
    "lower": ["lower", "infrahilar"],
    "base": ["base", "basal", "basilar", "costophrenic"],
    "hilar": ["hilar", "hilum", "perihilar"],
    "retrocardiac": ["retrocardiac"],
    "mediastinal": ["mediastinal", "mediastinum"],
    "pleural": ["pleural", "hemithorax"],
}

SEVERITY_TERMS = {
    "minimal": ["minimal", "trace", "tiny"],
    "mild": ["mild", "small", "slight", "minor"],
    "moderate": ["moderate", "medium"],
    "large": ["large", "severe", "marked", "extensive"],
}

NEGATION_CUES = [
    "no",
    "without",
    "absence of",
    "absent",
    "negative for",
    "clear of",
    "free of",
    "no evidence of",
    "resolved",
    "resolution of",
    "interval resolution of",
]
RESOLUTION_CUES = ["resolved", "resolution of", "interval resolution of", "complete interval resolution of"]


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


def split_sentences(text: str) -> list[str]:
    text = str(text or "").replace("\n", " ")
    pieces = re.split(r"(?<=[.;])\s+|\n+", text)
    return [piece.strip() for piece in pieces if piece.strip()]


def pick_question_type(row: dict[str, Any]) -> str:
    for field in QUESTION_TYPE_FIELDS:
        if row.get(field):
            return str(row[field])
    return "UNKNOWN"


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


def load_report_index(path: Path) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for row in load_jsonl(path):
        study_id = str(row.get("study_id") or "")
        if study_id and study_id not in index:
            index[study_id] = row
    return index


def canonical_finding(label: Any) -> str:
    norm = normalize(label)
    for key, terms in FINDING_TERMS.items():
        if norm == key or norm in terms:
            return key
    for key, terms in FINDING_TERMS.items():
        if any(re.search(rf"\b{re.escape(term)}\b", norm) for term in terms):
            return key
    return norm


def expand_finding_terms(label: Any) -> list[str]:
    canon = canonical_finding(label)
    terms = set(FINDING_TERMS.get(canon, []))
    if canon:
        terms.add(canon)
    return sorted(terms, key=len, reverse=True)


def split_answer_labels(text: Any) -> list[str]:
    norm = normalize(text)
    if not norm or norm in {"yes", "no", "none", "normal", "negative", "no finding", "no findings"}:
        return []
    parts = re.split(r",| and | with ", norm)
    return [part.strip() for part in parts if part.strip()]


def finding_from_question(question: Any) -> str:
    q = normalize(question)
    patterns = [
        r"^where in the image is the (.+?) located",
        r"^where is the (.+?)$",
        r"^where is the (.+?)\?$",
        r"^what level is the (.+?)$",
        r"^what level is the (.+?)\?$",
        r"^is the (.+?) located on ",
        r"^is there evidence of (.+?) in this image",
        r"^is there evidence of (.+?) in ",
        r"^is there (.+?) in ",
        r"^is there (.+?)$",
    ]
    for pattern in patterns:
        match = re.search(pattern, q)
        if match:
            finding = re.sub(r"\b(the|a|an)\b", " ", match.group(1))
            return canonical_finding(finding)
    return ""


def negated_in_context(norm_text: str, start: int) -> bool:
    before = norm_text[max(0, start - 90) : start]
    if any(cue in before for cue in NEGATION_CUES):
        return True
    return False


def resolved_in_context(norm_text: str, start: int) -> bool:
    before = norm_text[max(0, start - 90) : start]
    return any(cue in before for cue in RESOLUTION_CUES)


def mention_status(text: str, finding: Any) -> dict[str, Any]:
    terms = expand_finding_terms(finding)
    mentions: list[dict[str, Any]] = []
    for sentence in split_sentences(text):
        norm_sentence = normalize(sentence)
        for term in terms:
            for match in re.finditer(rf"\b{re.escape(term)}\b", norm_sentence):
                negated = negated_in_context(norm_sentence, match.start())
                resolved = resolved_in_context(norm_sentence, match.start())
                mentions.append({"term": term, "negated": negated or resolved, "resolved": resolved, "sentence": sentence[:300]})
    asserted = [item["term"] for item in mentions if not item["negated"]]
    negated = [item["term"] for item in mentions if item["negated"]]
    if asserted and negated:
        status = "mixed"
    elif asserted:
        status = "asserted"
    elif negated:
        status = "negated"
    else:
        status = "absent"
    return {
        "finding": canonical_finding(finding),
        "status": status,
        "asserted_terms": sorted(set(asserted)),
        "negated_terms": sorted(set(negated)),
        "mention_count": len(mentions),
    }


def report_has_normal_hint(text: str) -> bool:
    norm = normalize(text)
    return any(hint in norm for hint in NEGATIVE_REPORT_HINTS)


def extract_components(text: Any, vocab: dict[str, list[str]]) -> set[str]:
    norm = normalize(text)
    found: set[str] = set()
    for key, terms in vocab.items():
        if any(re.search(rf"\b{re.escape(term)}\b", norm) for term in terms):
            found.add(key)
    if "bilateral" in found:
        return {"bilateral"}
    return found


def sentences_for_finding(report_text: str, finding: Any, include_negated: bool = False) -> list[str]:
    terms = expand_finding_terms(finding)
    hits = []
    for sentence in split_sentences(report_text):
        norm = normalize(sentence)
        has_term = any(re.search(rf"\b{re.escape(term)}\b", norm) for term in terms)
        if not has_term:
            continue
        first_match = None
        for term in terms:
            match = re.search(rf"\b{re.escape(term)}\b", norm)
            if match:
                first_match = match
                break
        is_inactive = bool(
            first_match and (negated_in_context(norm, first_match.start()) or resolved_in_context(norm, first_match.start()))
        )
        if include_negated or not is_inactive:
            hits.append(sentence)
    return hits


def component_supported(component: str, vocab: dict[str, list[str]], contexts: list[str]) -> bool:
    terms = vocab.get(component, [component])
    joined = " ".join(normalize(context) for context in contexts)
    if component == "bilateral":
        if any(re.search(rf"\b{re.escape(term)}\b", joined) for term in terms):
            return True
        return bool(re.search(r"\bleft\b", joined) and re.search(r"\bright\b", joined))
    return any(re.search(rf"\b{re.escape(term)}\b", joined) for term in terms)


def severity_value(text: Any) -> str | None:
    norm = normalize(text)
    for key, terms in SEVERITY_TERMS.items():
        if any(re.search(rf"\b{re.escape(term)}\b", norm) for term in terms):
            return key
    return None


def analyze_presence(row: dict[str, Any], report_text: str, field: str) -> dict[str, Any]:
    label = yes_no_label(row.get(field))
    finding = finding_from_question(row.get("question"))
    status = mention_status(report_text, finding) if finding else {"status": "unscored"}
    if label is None or not finding:
        supported = None
        support_type = "unscored"
    elif label == "yes":
        supported = status["status"] in {"asserted", "mixed"}
        support_type = "asserted_finding" if supported else status["status"]
    else:
        if status["status"] == "negated":
            supported = True
            support_type = "explicit_negation"
        elif status["status"] == "absent" and report_has_normal_hint(report_text):
            supported = True
            support_type = "weak_normal_report"
        else:
            supported = False
            support_type = status["status"]
    return {
        "label": label,
        "finding": finding,
        "supported": supported,
        "support_type": support_type,
        "mention_status": status,
    }


def analyze_finding_labels(row: dict[str, Any], report_text: str, field: str) -> dict[str, Any]:
    labels = split_answer_labels(row.get(field))
    items = []
    for label in labels:
        status = mention_status(report_text, label)
        supported = status["status"] in {"asserted", "mixed"}
        items.append({"label": label, "supported": supported, "mention_status": status})
    return {
        "scored": bool(items),
        "items": items,
        "any_supported": any(item["supported"] for item in items) if items else None,
        "all_supported": all(item["supported"] for item in items) if items else None,
    }


def analyze_level(row: dict[str, Any], report_text: str, field: str) -> dict[str, Any]:
    value = severity_value(row.get(field))
    finding = finding_from_question(row.get("question"))
    contexts = sentences_for_finding(report_text, finding, include_negated=False) if finding else split_sentences(report_text)
    if not contexts and not finding:
        contexts = split_sentences(report_text)
    context_values = {key for key in SEVERITY_TERMS if component_supported(key, SEVERITY_TERMS, contexts)}
    supported = value in context_values if value else None
    return {
        "severity": value,
        "finding": finding,
        "supported": supported,
        "context_severities": sorted(context_values),
        "contexts": contexts[:3],
    }


def analyze_location(row: dict[str, Any], report_text: str, field: str) -> dict[str, Any]:
    label = row.get(field)
    finding = finding_from_question(row.get("question"))
    sides = extract_components(label, SIDE_TERMS)
    regions = extract_components(label, REGION_TERMS)
    contexts = sentences_for_finding(report_text, finding, include_negated=False) if finding else split_sentences(report_text)
    if not contexts and not finding:
        contexts = split_sentences(report_text)
    side_hits = {side: component_supported(side, SIDE_TERMS, contexts) for side in sorted(sides)}
    region_hits = {region: component_supported(region, REGION_TERMS, contexts) for region in sorted(regions)}
    side_supported = all(side_hits.values()) if side_hits else None
    region_supported = all(region_hits.values()) if region_hits else None
    scored_parts = [value for value in [side_supported, region_supported] if value is not None]
    supported = all(scored_parts) if scored_parts else None
    return {
        "finding": finding,
        "sides": sorted(sides),
        "regions": sorted(regions),
        "side_hits": side_hits,
        "region_hits": region_hits,
        "side_supported": side_supported,
        "region_supported": region_supported,
        "supported": supported,
        "contexts": contexts[:3],
    }


def analyze_row_field(row: dict[str, Any], report_text: str, field: str) -> dict[str, Any]:
    qtype = pick_question_type(row)
    if qtype == "presence":
        return analyze_presence(row, report_text, field)
    if qtype == "level":
        return analyze_level(row, report_text, field)
    if qtype == "location":
        return analyze_location(row, report_text, field)
    if qtype in {"abnormality", "type"}:
        return analyze_finding_labels(row, report_text, field)
    return {"scored": False, "reason": f"unsupported_qtype:{qtype}"}


def support_bool(item: dict[str, Any]) -> bool | None:
    if "supported" in item:
        return item["supported"]
    if "all_supported" in item:
        return item["all_supported"]
    return None


def support_any_bool(item: dict[str, Any]) -> bool | None:
    if "any_supported" in item:
        return item["any_supported"]
    return support_bool(item)


def summarize(rows: list[dict[str, Any]], report_index: dict[str, dict[str, Any]], max_examples: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    overall = Counter()
    by_qtype: dict[str, Counter] = defaultdict(Counter)
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    case_rows: list[dict[str, Any]] = []

    for row in rows:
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
        answer_support = analyze_row_field(row, report_text, "answer")
        prediction_support = analyze_row_field(row, report_text, "prediction")

        overall["matched_report"] += 1
        by_qtype[qtype]["matched_report"] += 1
        for prefix, item in [("answer", answer_support), ("prediction", prediction_support)]:
            value = support_bool(item)
            any_value = support_any_bool(item)
            if value is None:
                continue
            overall[f"{prefix}_scored"] += 1
            overall[f"{prefix}_supported"] += int(value)
            overall[f"{prefix}_any_supported"] += int(any_value is True)
            by_qtype[qtype][f"{prefix}_scored"] += 1
            by_qtype[qtype][f"{prefix}_supported"] += int(value)
            by_qtype[qtype][f"{prefix}_any_supported"] += int(any_value is True)
            if qtype == "presence" and item.get("support_type") == "weak_normal_report":
                overall[f"{prefix}_weak_normal_support"] += 1
                by_qtype[qtype][f"{prefix}_weak_normal_support"] += 1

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
            "report_member": report.get("member"),
            "report_findings": report.get("findings"),
            "report_impression": report.get("impression"),
        }
        case_rows.append(case)

        answer_ok = support_bool(answer_support)
        pred_ok = support_bool(prediction_support)
        if pred_ok is False and len(examples["unsupported_prediction"]) < max_examples:
            examples["unsupported_prediction"].append(case)
        if answer_ok is True and pred_ok is False and len(examples["answer_supported_prediction_not"]) < max_examples:
            examples["answer_supported_prediction_not"].append(case)
        if answer_ok is False and pred_ok is True and len(examples["prediction_supported_answer_not"]) < max_examples:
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
            "answer_supported_rate": ratio("answer_supported", "answer_scored"),
            "answer_any_supported_rate": ratio("answer_any_supported", "answer_scored"),
            "answer_weak_normal_support": counter["answer_weak_normal_support"],
            "prediction_scored": counter["prediction_scored"],
            "prediction_supported_rate": ratio("prediction_supported", "prediction_scored"),
            "prediction_any_supported_rate": ratio("prediction_any_supported", "prediction_scored"),
            "prediction_weak_normal_support": counter["prediction_weak_normal_support"],
            "support_gap_answer_minus_prediction": (
                round(ratio("answer_supported", "answer_scored") - ratio("prediction_supported", "prediction_scored"), 4)
                if ratio("answer_supported", "answer_scored") is not None
                and ratio("prediction_supported", "prediction_scored") is not None
                else None
            ),
        }

    return (
        {
            "analysis_version": ANALYSIS_VERSION,
            "overall": rates(overall),
            "by_question_type": {qtype: rates(counter) for qtype, counter in sorted(by_qtype.items())},
            "examples": examples,
        },
        case_rows,
    )


def write_markdown(report: dict[str, Any], output_path: Path) -> None:
    lines = [
        "# Report-Grounded VQA Analysis",
        "",
        "## Overall",
        "",
        "| Rows | Coverage | Answer support | Prediction support | Gap |",
        "|---:|---:|---:|---:|---:|",
    ]
    m = report["overall"]
    lines.append(
        f"| {m['rows']} | {m['report_coverage']} | {m['answer_supported_rate']} | "
        f"{m['prediction_supported_rate']} | {m['support_gap_answer_minus_prediction']} |"
    )
    lines.extend(["", "## By Question Type", "", "| Type | Rows | Answer support | Prediction support | Gap |", "|---|---:|---:|---:|---:|"])
    for qtype, item in report["by_question_type"].items():
        lines.append(
            f"| {qtype} | {item['rows']} | {item['answer_supported_rate']} | "
            f"{item['prediction_supported_rate']} | {item['support_gap_answer_minus_prediction']} |"
        )
    for bucket, title in [
        ("answer_supported_prediction_not", "Answer Supported, Prediction Unsupported"),
        ("unsupported_prediction", "Unsupported Prediction Examples"),
        ("prediction_supported_answer_not", "Prediction Supported, Answer Unsupported"),
    ]:
        lines.extend(["", f"## {title}", ""])
        for idx, case in enumerate(report["examples"].get(bucket, [])[:10], start=1):
            lines.extend(
                [
                    f"### {idx}. {case['question_type']}",
                    "",
                    f"- Question: {case.get('question')}",
                    f"- Answer: {case.get('answer')}",
                    f"- Prediction: {case.get('prediction')}",
                    f"- Answer support: `{support_bool(case.get('answer_support', {}))}`",
                    f"- Prediction support: `{support_bool(case.get('prediction_support', {}))}`",
                    f"- Report impression: {str(case.get('report_impression') or '')[:500]}",
                    "",
                ]
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vqa-input", required=True)
    parser.add_argument("--report-index", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-jsonl", default=None)
    parser.add_argument("--output-md", default=None)
    parser.add_argument("--max-examples", type=int, default=30)
    args = parser.parse_args()

    rows = load_jsonl(Path(args.vqa_input))
    report_index = load_report_index(Path(args.report_index))
    report, cases = summarize(rows, report_index, args.max_examples)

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

    if args.output_md:
        write_markdown(report, Path(args.output_md))

    print(f"Wrote report-grounded analysis to {output_json}")
    if args.output_jsonl:
        print(f"Wrote case details to {args.output_jsonl}")
    if args.output_md:
        print(f"Wrote markdown summary to {args.output_md}")


if __name__ == "__main__":
    main()
