#!/usr/bin/env python
"""Validate LLaMA-Factory visual SFT samples before training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Expected a JSON list of samples")
    return data


def count_image_tags(text: str) -> int:
    return text.count("<image>")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="reports/llamafactory_vl_data_validation.json")
    parser.add_argument("--check-image-exists", action="store_true")
    parser.add_argument("--check-image-decode", action="store_true")
    parser.add_argument(
        "--strict-image-loading",
        action="store_true",
        help="Keep PIL's strict truncated-image behavior. By default, slightly truncated JPGs are allowed.",
    )
    args = parser.parse_args()

    rows = load_json(Path(args.input))
    errors: list[dict[str, Any]] = []
    image_exists = 0
    image_checked = 0
    image_decoded = 0

    if args.check_image_decode:
        from PIL import Image, ImageFile

        if not args.strict_image_loading:
            ImageFile.LOAD_TRUNCATED_IMAGES = True

    for idx, row in enumerate(rows):
        instruction = row.get("instruction")
        output = row.get("output")
        images = row.get("images")
        if not isinstance(instruction, str) or not instruction.strip():
            errors.append({"index": idx, "error": "missing_instruction"})
            continue
        if not isinstance(output, str) or not output.strip():
            errors.append({"index": idx, "error": "missing_output"})
            continue
        if not isinstance(images, list) or not images:
            errors.append({"index": idx, "error": "missing_images"})
            continue
        tag_count = count_image_tags(instruction)
        if tag_count != len(images):
            errors.append(
                {
                    "index": idx,
                    "error": "image_tag_count_mismatch",
                    "image_tags": tag_count,
                    "images": len(images),
                }
            )
        if args.check_image_exists:
            for image in images:
                image_checked += 1
                image_path = Path(str(image))
                if image_path.exists():
                    image_exists += 1
                    if args.check_image_decode:
                        try:
                            with Image.open(image_path) as img:
                                img.load()
                            image_decoded += 1
                        except Exception as exc:  # noqa: BLE001
                            errors.append(
                                {
                                    "index": idx,
                                    "error": "image_decode_failed",
                                    "image": image,
                                    "exception": repr(exc),
                                }
                            )
                else:
                    errors.append({"index": idx, "error": "image_missing_on_disk", "image": image})

    report = {
        "input": args.input,
        "rows": len(rows),
        "errors": len(errors),
        "error_examples": errors[:100],
        "image_checked": image_checked,
        "image_exists": image_exists,
        "image_decoded": image_decoded if args.check_image_decode else None,
        "image_available_rate": round(image_exists / image_checked, 4) if image_checked else None,
        "image_decode_rate": round(image_decoded / image_checked, 4)
        if args.check_image_decode and image_checked
        else None,
        "ok": len(errors) == 0,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
