#!/usr/bin/env python
"""Run Qwen2.5-VL baseline generation on CXR VQA JSONL samples."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


QUESTION_FIELDS = ["question", "query", "instruction", "prompt"]
ANSWER_FIELDS = ["answer", "response", "output"]
IMAGE_FIELDS = ["image", "image_path", "img", "path", "filename", "file_name"]
QUESTION_TYPE_FIELDS = ["question_type", "type", "category", "question_category"]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def pick_field(row: dict[str, Any], candidates: list[str], explicit: str | None) -> str:
    if explicit:
        return explicit
    for candidate in candidates:
        if candidate in row:
            return candidate
    raise ValueError(f"Could not detect field from candidates {candidates}. Row keys: {sorted(row)}")


def resolve_image(value: Any, image_root: str | None) -> str:
    if isinstance(value, list):
        value = value[0] if value else None
    if value is None or str(value).strip() == "":
        raise ValueError("Missing image path")
    image_path = Path(str(value))
    if image_root and not image_path.is_absolute():
        image_path = Path(image_root) / image_path
    return str(image_path)


def build_messages(image: str, question: str) -> list[dict[str, Any]]:
    prompt = (
        "Answer the chest X-ray question concisely. "
        "If the image does not support a finding, do not invent it.\n"
        f"Question: {question}"
    )
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--adapter-path", default=None, help="Optional PEFT/LoRA adapter path")
    parser.add_argument("--input", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--output", default="reports/qwen25vl_baseline_eval_outputs.jsonl")
    parser.add_argument("--report", default="reports/qwen25vl_baseline_eval_report.json")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--question-field", default=None)
    parser.add_argument("--answer-field", default=None)
    parser.add_argument("--image-field", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--torch-dtype", default="bfloat16", choices=["auto", "bfloat16", "float16", "float32"])
    parser.add_argument(
        "--strict-image-loading",
        action="store_true",
        help="Keep PIL's strict truncated-image behavior. By default, slightly truncated JPGs are allowed.",
    )
    args = parser.parse_args()

    import torch
    from PIL import ImageFile
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    if not args.strict_image_loading:
        ImageFile.LOAD_TRUNCATED_IMAGES = True

    rows = load_jsonl(Path(args.input))
    if args.max_samples is not None:
        rows = rows[: args.max_samples]
    if not rows:
        raise ValueError("No rows to evaluate")

    question_field = pick_field(rows[0], QUESTION_FIELDS, args.question_field)
    answer_field = pick_field(rows[0], ANSWER_FIELDS, args.answer_field)
    image_field = pick_field(rows[0], IMAGE_FIELDS, args.image_field)

    dtype_map = {
        "auto": "auto",
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=dtype_map[args.torch_dtype],
        device_map="auto",
    )
    if args.adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter_path)
        model.eval()
    processor = AutoProcessor.from_pretrained(args.model_path)
    target_device = "cuda" if torch.cuda.is_available() else "cpu"

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed = 0
    failures: list[dict[str, Any]] = []

    with output_path.open("w", encoding="utf-8") as f:
        for idx, row in enumerate(rows):
            try:
                question = str(row.get(question_field, "")).strip()
                answer = str(row.get(answer_field, "")).strip()
                image = resolve_image(row.get(image_field), args.image_root)
                messages = build_messages(image, question)
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                image_inputs, video_inputs = process_vision_info(messages)
                inputs = processor(
                    text=[text],
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt",
                ).to(target_device)
                with torch.inference_mode():
                    generated_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
                trimmed = [
                    output_ids[len(input_ids) :]
                    for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
                ]
                prediction = processor.batch_decode(
                    trimmed,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )[0]
                result = {
                    **row,
                    "image_resolved": image,
                    "prediction": prediction,
                    "baseline_model_path": args.model_path,
                    "adapter_path": args.adapter_path,
                }
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
                completed += 1
                if completed % 25 == 0:
                    print(f"completed={completed}/{len(rows)}")
            except Exception as exc:  # noqa: BLE001
                failures.append({"index": idx, "error": repr(exc)})

    report = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "model_path": args.model_path,
        "adapter_path": args.adapter_path,
        "input": args.input,
        "output": str(output_path),
        "rows_requested": len(rows),
        "completed": completed,
        "failures": len(failures),
        "failure_examples": failures[:50],
        "question_field": question_field,
        "answer_field": answer_field,
        "image_field": image_field,
    }

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
