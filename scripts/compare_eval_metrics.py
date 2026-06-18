#!/usr/bin/env python
"""Compare base and SFT VQA metric reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def delta(new: float | None, old: float | None) -> float | None:
    if new is None or old is None:
        return None
    return round(new - old, 4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--sft", required=True)
    parser.add_argument("--output", default="reports/base_vs_sft_metrics_comparison.json")
    args = parser.parse_args()

    base = load_json(Path(args.base))
    sft = load_json(Path(args.sft))
    keys = ["exact_match", "relaxed_accuracy", "yes_no_accuracy"]
    summary = {
        key: {
            "base": base.get(key),
            "sft": sft.get(key),
            "delta": delta(sft.get(key), base.get(key)),
        }
        for key in keys
    }

    grouped: dict[str, Any] = {}
    base_grouped = base.get("question_type_grouped", {})
    sft_grouped = sft.get("question_type_grouped", {})
    for qtype in sorted(set(base_grouped) | set(sft_grouped)):
        grouped[qtype] = {
            "rows": sft_grouped.get(qtype, base_grouped.get(qtype, {})).get("rows"),
            **{
                key: {
                    "base": base_grouped.get(qtype, {}).get(key),
                    "sft": sft_grouped.get(qtype, {}).get(key),
                    "delta": delta(
                        sft_grouped.get(qtype, {}).get(key),
                        base_grouped.get(qtype, {}).get(key),
                    ),
                }
                for key in keys
            },
        }

    report = {
        "base": args.base,
        "sft": args.sft,
        "rows": {"base": base.get("rows"), "sft": sft.get("rows")},
        "summary": summary,
        "question_type_grouped": grouped,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

