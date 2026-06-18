#!/usr/bin/env python
"""Split CXR VQA location performance into laterality, region, and anatomy metrics."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


QUESTION_TYPE_FIELDS = ["question_type", "type", "category", "question_category"]

SIDE_PATTERNS = [
    ("bilateral", re.compile(r"\b(bilateral|both|left and right|right and left|bibasal|bibasilar)\b")),
    ("left", re.compile(r"\b(left|lt)\b")),
    ("right", re.compile(r"\b(right|rt)\b")),
]

REGION_PATTERNS = [
    ("apical", re.compile(r"\b(apex|apical)\b")),
    ("upper", re.compile(r"\b(upper|suprahilar)\b")),
    ("middle", re.compile(r"\b(mid|middle)\b")),
    ("lower", re.compile(r"\b(lower|infrahilar)\b")),
    ("base", re.compile(r"\b(base|basal|basilar|costophrenic|costophrenic sinus)\b")),
    ("hilar", re.compile(r"\b(hilar|hilum|perihilar)\b")),
    ("retrocardiac", re.compile(r"\b(retrocardiac)\b")),
    ("retrosternal", re.compile(r"\b(retrosternal)\b")),
    ("paratracheal", re.compile(r"\b(paratracheal)\b")),
    ("mediastinal", re.compile(r"\b(mediastinal|mediastinum)\b")),
    ("cardiac", re.compile(r"\b(cardiac|cardiomediastinal|heart)\b")),
    ("pleural", re.compile(r"\b(pleural|hemithorax)\b")),
]

ANATOMY_PATTERNS = [
    ("bone", re.compile(r"\b(rib|ribs|humeral|humerus|clavicle|clavicular|spine|vertebral|thoracic spine|fracture)\b")),
    ("abdomen", re.compile(r"\b(abdomen|abdominal|quadrant|subdiaphragmatic|hiatal)\b")),
    ("airway", re.compile(r"\b(trachea|endotracheal|et tube|tube|airway)\b")),
    ("device", re.compile(r"\b(line|lead|pacemaker|clip|catheter|port|tube|device)\b")),
    ("mediastinum", re.compile(r"\b(paratracheal|mediastinal|mediastinum|hilar|hilum|lymphadenopathy)\b")),
    ("cardiac", re.compile(r"\b(cardiac|heart|cardiomediastinal)\b")),
    ("lung_pleura", re.compile(r"\b(lung|lobe|lobar|apical|base|basilar|hilar|pleural|hemithorax|opacity|atelectasis|pneumonia|effusion|pneumothorax)\b")),
]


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
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def pick_question_type(row: dict[str, Any]) -> str:
    for field in QUESTION_TYPE_FIELDS:
        if row.get(field):
            return str(row[field])
    return "UNKNOWN"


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


def extract_sides(text: Any) -> set[str]:
    norm = normalize(text)
    sides: set[str] = set()
    for side, pattern in SIDE_PATTERNS:
        if pattern.search(norm):
            sides.add(side)
    if "bilateral" in sides:
        return {"bilateral"}
    return sides


def extract_regions(text: Any) -> set[str]:
    norm = normalize(text)
    return {region for region, pattern in REGION_PATTERNS if pattern.search(norm)}


def extract_anatomy(text: Any) -> set[str]:
    norm = normalize(text)
    return {group for group, pattern in ANATOMY_PATTERNS if pattern.search(norm)}


def component_match(pred: set[str], ref: set[str]) -> bool | None:
    if not ref:
        return None
    return bool(pred & ref)


def side_match(pred: set[str], ref: set[str]) -> bool | None:
    if not ref:
        return None
    if "bilateral" in ref:
        return "bilateral" in pred or ({"left", "right"} <= pred)
    if "bilateral" in pred:
        return bool(ref & {"left", "right"})
    return bool(pred & ref)


def row_components(row: dict[str, Any]) -> dict[str, Any]:
    answer = row.get("answer", "")
    prediction = row.get("prediction", "")
    ref_sides = extract_sides(answer)
    pred_sides = extract_sides(prediction)
    ref_regions = extract_regions(answer)
    pred_regions = extract_regions(prediction)
    ref_anatomy = extract_anatomy(answer)
    pred_anatomy = extract_anatomy(prediction)
    side_ok = side_match(pred_sides, ref_sides)
    region_ok = component_match(pred_regions, ref_regions)
    anatomy_ok = component_match(pred_anatomy, ref_anatomy)

    strict_component_parts = [
        value
        for value in [side_ok, region_ok, anatomy_ok]
        if value is not None
    ]
    strict_component_match = bool(strict_component_parts) and all(strict_component_parts)

    return {
        "ref_sides": sorted(ref_sides),
        "pred_sides": sorted(pred_sides),
        "ref_regions": sorted(ref_regions),
        "pred_regions": sorted(pred_regions),
        "ref_anatomy": sorted(ref_anatomy),
        "pred_anatomy": sorted(pred_anatomy),
        "side_ok": side_ok,
        "region_ok": region_ok,
        "anatomy_ok": anatomy_ok,
        "strict_component_match": strict_component_match,
        "relaxed_match": relaxed_match(prediction, answer),
    }


def add_component(counter: Counter, key: str, value: bool | None) -> None:
    if value is None:
        counter[f"{key}_unscored"] += 1
        return
    counter[f"{key}_total"] += 1
    counter[f"{key}_correct"] += int(value)


def compact_case(row: dict[str, Any], comps: dict[str, Any], bucket: str) -> dict[str, Any]:
    return {
        "bucket": bucket,
        "question": row.get("question"),
        "answer": row.get("answer"),
        "prediction": row.get("prediction"),
        "image": row.get("path"),
        "ref_sides": comps["ref_sides"],
        "pred_sides": comps["pred_sides"],
        "ref_regions": comps["ref_regions"],
        "pred_regions": comps["pred_regions"],
        "ref_anatomy": comps["ref_anatomy"],
        "pred_anatomy": comps["pred_anatomy"],
    }


def summarize(rows: list[dict[str, Any]], max_examples: int) -> dict[str, Any]:
    counts = Counter()
    by_answer_region: dict[str, Counter] = defaultdict(Counter)
    by_answer_anatomy: dict[str, Counter] = defaultdict(Counter)
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in rows:
        if pick_question_type(row) != "location":
            continue
        comps = row_components(row)
        counts["location_rows"] += 1
        counts["relaxed_correct"] += int(comps["relaxed_match"])
        counts["strict_component_correct"] += int(comps["strict_component_match"])
        add_component(counts, "side", comps["side_ok"])
        add_component(counts, "region", comps["region_ok"])
        add_component(counts, "anatomy", comps["anatomy_ok"])

        for region in comps["ref_regions"] or ["NO_REGION_LABEL"]:
            by_answer_region[region]["rows"] += 1
            by_answer_region[region]["region_total"] += int(comps["region_ok"] is not None)
            by_answer_region[region]["region_correct"] += int(comps["region_ok"] is True)
            by_answer_region[region]["strict_component_correct"] += int(comps["strict_component_match"])

        for anatomy in comps["ref_anatomy"] or ["NO_ANATOMY_LABEL"]:
            by_answer_anatomy[anatomy]["rows"] += 1
            by_answer_anatomy[anatomy]["anatomy_total"] += int(comps["anatomy_ok"] is not None)
            by_answer_anatomy[anatomy]["anatomy_correct"] += int(comps["anatomy_ok"] is True)
            by_answer_anatomy[anatomy]["strict_component_correct"] += int(comps["strict_component_match"])

        bucket = None
        if comps["side_ok"] is False:
            bucket = "side_mismatch"
        elif comps["region_ok"] is False:
            bucket = "region_mismatch"
        elif comps["anatomy_ok"] is False:
            bucket = "anatomy_mismatch"
        elif comps["strict_component_match"] and not comps["relaxed_match"]:
            bucket = "component_correct_but_string_wrong"
        elif not comps["strict_component_match"]:
            bucket = "unresolved_location_error"

        if bucket and len(examples[bucket]) < max_examples:
            examples[bucket].append(compact_case(row, comps, bucket))

    def ratio(num: int, den: int) -> float | None:
        return round(num / den, 4) if den else None

    def component_report(counter: Counter) -> dict[str, Any]:
        return {
            "rows": counter["location_rows"],
            "relaxed_accuracy": ratio(counter["relaxed_correct"], counter["location_rows"]),
            "strict_component_accuracy": ratio(counter["strict_component_correct"], counter["location_rows"]),
            "side_accuracy": ratio(counter["side_correct"], counter["side_total"]),
            "side_scored_rows": counter["side_total"],
            "side_unscored_rows": counter["side_unscored"],
            "region_accuracy": ratio(counter["region_correct"], counter["region_total"]),
            "region_scored_rows": counter["region_total"],
            "region_unscored_rows": counter["region_unscored"],
            "anatomy_accuracy": ratio(counter["anatomy_correct"], counter["anatomy_total"]),
            "anatomy_scored_rows": counter["anatomy_total"],
            "anatomy_unscored_rows": counter["anatomy_unscored"],
        }

    region_report = {}
    for region, counter in sorted(by_answer_region.items()):
        region_report[region] = {
            "rows": counter["rows"],
            "region_accuracy": ratio(counter["region_correct"], counter["region_total"]),
            "strict_component_accuracy": ratio(counter["strict_component_correct"], counter["rows"]),
        }

    anatomy_report = {}
    for anatomy, counter in sorted(by_answer_anatomy.items()):
        anatomy_report[anatomy] = {
            "rows": counter["rows"],
            "anatomy_accuracy": ratio(counter["anatomy_correct"], counter["anatomy_total"]),
            "strict_component_accuracy": ratio(counter["strict_component_correct"], counter["rows"]),
        }

    return {
        "overall": component_report(counts),
        "by_answer_region": region_report,
        "by_answer_anatomy": anatomy_report,
        "examples": dict(examples),
    }


def write_markdown(report: dict[str, Any], output_path: Path) -> None:
    m = report["overall"]
    lines = [
        "# Location Laterality / Region Metrics",
        "",
        "## Overall",
        "",
        "| Rows | Relaxed | Strict component | Side acc | Region acc | Anatomy acc |",
        "|---:|---:|---:|---:|---:|---:|",
        (
            f"| {m['rows']} | {m['relaxed_accuracy']} | {m['strict_component_accuracy']} | "
            f"{m['side_accuracy']} | {m['region_accuracy']} | {m['anatomy_accuracy']} |"
        ),
        "",
        "Scored rows:",
        "",
        f"- side: {m['side_scored_rows']} scored, {m['side_unscored_rows']} unscored",
        f"- region: {m['region_scored_rows']} scored, {m['region_unscored_rows']} unscored",
        f"- anatomy: {m['anatomy_scored_rows']} scored, {m['anatomy_unscored_rows']} unscored",
        "",
        "## By Answer Region",
        "",
        "| Region | Rows | Region acc | Strict component acc |",
        "|---|---:|---:|---:|",
    ]
    for region, item in report["by_answer_region"].items():
        lines.append(
            f"| {region} | {item['rows']} | {item['region_accuracy']} | {item['strict_component_accuracy']} |"
        )

    lines.extend(
        [
            "",
            "## By Answer Anatomy",
            "",
            "| Anatomy | Rows | Anatomy acc | Strict component acc |",
            "|---|---:|---:|---:|",
        ]
    )
    for anatomy, item in report["by_answer_anatomy"].items():
        lines.append(
            f"| {anatomy} | {item['rows']} | {item['anatomy_accuracy']} | {item['strict_component_accuracy']} |"
        )

    for bucket, title in [
        ("side_mismatch", "Side Mismatch Examples"),
        ("region_mismatch", "Region Mismatch Examples"),
        ("anatomy_mismatch", "Anatomy Mismatch Examples"),
        ("component_correct_but_string_wrong", "Component Correct But String Wrong"),
        ("unresolved_location_error", "Unresolved Location Errors"),
    ]:
        lines.extend(["", f"## {title}", ""])
        for idx, case in enumerate(report["examples"].get(bucket, []), start=1):
            lines.extend(
                [
                    f"### Case {idx}",
                    "",
                    f"- question: {case.get('question')}",
                    f"- answer: `{case.get('answer')}`",
                    f"- prediction: `{case.get('prediction')}`",
                    f"- ref_sides / pred_sides: `{case.get('ref_sides')}` / `{case.get('pred_sides')}`",
                    f"- ref_regions / pred_regions: `{case.get('ref_regions')}` / `{case.get('pred_regions')}`",
                    f"- ref_anatomy / pred_anatomy: `{case.get('ref_anatomy')}` / `{case.get('pred_anatomy')}`",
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
    parser.add_argument("--output-json", default="reports/location_laterality_region_metrics.json")
    parser.add_argument("--output-md", default="reports/location_laterality_region_metrics.md")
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
