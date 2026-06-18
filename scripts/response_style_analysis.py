#!/usr/bin/env python
"""Analyze VQA response style: length, label format, and verbose generations."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any


QUESTION_TYPE_FIELDS = ["question_type", "type", "category", "question_category"]
VERBOSE_PHRASES = [
    "there is",
    "there are",
    "the image",
    "this image",
    "chest x-ray",
    "x-ray",
    "shows",
    "demonstrates",
    "evidence of",
    "appears",
    "likely",
    "suggestive of",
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
    text = re.sub(r"\s+", " ", text)
    return text


def word_count(text: Any) -> int:
    norm = normalize(text)
    return len(norm.split()) if norm else 0


def percentile(values: list[int], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = int(round((len(ordered) - 1) * p))
    return float(ordered[idx])


def pick_question_type(row: dict[str, Any]) -> str:
    for field in QUESTION_TYPE_FIELDS:
        if row.get(field):
            return str(row[field])
    return "UNKNOWN"


def is_verbose(text: Any) -> bool:
    norm = normalize(text)
    if word_count(norm) > 12:
        return True
    return any(phrase in norm for phrase in VERBOSE_PHRASES)


def is_concise_label_style(text: Any) -> bool:
    norm = normalize(text)
    if not norm:
        return False
    if word_count(norm) > 8:
        return False
    if any(phrase in norm for phrase in VERBOSE_PHRASES):
        return False
    if re.search(r"[.!?]$", norm):
        return False
    return True


def parse_named_input(value: str) -> tuple[str, Path]:
    if "=" in value:
        name, path = value.split("=", 1)
        return name.strip(), Path(path.strip())
    path = Path(value)
    return path.stem, path


def summarize_rows(rows: list[dict[str, Any]], prediction_field: str, max_examples: int) -> dict[str, Any]:
    lengths = [word_count(row.get(prediction_field, "")) for row in rows]
    counters = Counter()
    grouped = defaultdict(Counter)
    examples: dict[str, list[dict[str, Any]]] = {
        "verbose_examples": [],
        "non_label_style_examples": [],
        "empty_prediction_examples": [],
    }

    for row in rows:
        prediction = row.get(prediction_field, "")
        qtype = pick_question_type(row)
        wc = word_count(prediction)
        verbose = is_verbose(prediction)
        concise = is_concise_label_style(prediction)
        empty = wc == 0

        counters["rows"] += 1
        counters["verbose"] += int(verbose)
        counters["concise_label_style"] += int(concise)
        counters["empty"] += int(empty)
        counters["over_8_words"] += int(wc > 8)
        counters["over_12_words"] += int(wc > 12)
        counters["over_25_words"] += int(wc > 25)

        grouped[qtype]["rows"] += 1
        grouped[qtype]["verbose"] += int(verbose)
        grouped[qtype]["concise_label_style"] += int(concise)
        grouped[qtype]["empty"] += int(empty)
        grouped[qtype]["over_12_words"] += int(wc > 12)

        compact = {
            "question_type": qtype,
            "question": row.get("question"),
            "answer": row.get("answer"),
            "prediction": prediction,
            "word_count": wc,
            "image": row.get("path"),
        }
        if verbose and len(examples["verbose_examples"]) < max_examples:
            examples["verbose_examples"].append(compact)
        if not concise and len(examples["non_label_style_examples"]) < max_examples:
            examples["non_label_style_examples"].append(compact)
        if empty and len(examples["empty_prediction_examples"]) < max_examples:
            examples["empty_prediction_examples"].append(compact)

    def rate(key: str, den: int | None = None) -> float | None:
        den = counters["rows"] if den is None else den
        return round(counters[key] / den, 4) if den else None

    def grouped_rate(c: Counter, key: str) -> float | None:
        return round(c[key] / c["rows"], 4) if c["rows"] else None

    return {
        "rows": counters["rows"],
        "word_count": {
            "mean": round(mean(lengths), 3) if lengths else None,
            "median": float(median(lengths)) if lengths else None,
            "p90": percentile(lengths, 0.90),
            "p95": percentile(lengths, 0.95),
            "max": max(lengths) if lengths else None,
        },
        "style_rates": {
            "concise_label_style_rate": rate("concise_label_style"),
            "verbose_rate": rate("verbose"),
            "empty_prediction_rate": rate("empty"),
            "over_8_words_rate": rate("over_8_words"),
            "over_12_words_rate": rate("over_12_words"),
            "over_25_words_rate": rate("over_25_words"),
        },
        "question_type_grouped": {
            qtype: {
                "rows": c["rows"],
                "concise_label_style_rate": grouped_rate(c, "concise_label_style"),
                "verbose_rate": grouped_rate(c, "verbose"),
                "empty_prediction_rate": grouped_rate(c, "empty"),
                "over_12_words_rate": grouped_rate(c, "over_12_words"),
            }
            for qtype, c in sorted(grouped.items())
        },
        "examples": examples,
    }


def write_markdown(report: dict[str, Any], output_path: Path) -> None:
    lines = [
        "# VQA Response Style Analysis",
        "",
        "This report checks whether generations are concise label-style answers or verbose radiology-like prose.",
        "",
        "## Summary",
        "",
        "| Run | Rows | Mean words | P90 words | Concise label rate | Verbose rate | >12 words |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, item in report["runs"].items():
        wc = item["word_count"]
        rates = item["style_rates"]
        lines.append(
            "| "
            f"{name} | {item['rows']} | {wc['mean']} | {wc['p90']} | "
            f"{rates['concise_label_style_rate']} | {rates['verbose_rate']} | {rates['over_12_words_rate']} |"
        )

    for name, item in report["runs"].items():
        lines.extend(["", f"## {name} Examples", ""])
        for key, title in [
            ("verbose_examples", "Verbose Examples"),
            ("non_label_style_examples", "Non-Label-Style Examples"),
        ]:
            lines.extend(["", f"### {title}", ""])
            for idx, case in enumerate(item["examples"][key], start=1):
                lines.extend(
                    [
                        f"#### Case {idx}",
                        "",
                        f"- question_type: `{case.get('question_type')}`",
                        f"- question: {case.get('question')}",
                        f"- answer: `{case.get('answer')}`",
                        f"- prediction: `{case.get('prediction')}`",
                        f"- word_count: {case.get('word_count')}",
                        f"- image: `{case.get('image')}`",
                        "",
                    ]
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", required=True, help="Use name=path or just path. Can repeat.")
    parser.add_argument("--prediction-field", default="prediction")
    parser.add_argument("--output-json", default="reports/response_style_analysis.json")
    parser.add_argument("--output-md", default="reports/response_style_analysis.md")
    parser.add_argument("--max-examples", type=int, default=12)
    args = parser.parse_args()

    runs = {}
    for value in args.input:
        name, path = parse_named_input(value)
        rows = load_jsonl(path)
        runs[name] = summarize_rows(rows, args.prediction_field, args.max_examples)

    report = {
        "inputs": args.input,
        "prediction_field": args.prediction_field,
        "runs": runs,
    }

    json_path = Path(args.output_json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    write_markdown(report, Path(args.output_md))
    print(f"Wrote JSON report to {json_path}")
    print(f"Wrote Markdown report to {args.output_md}")


if __name__ == "__main__":
    main()
