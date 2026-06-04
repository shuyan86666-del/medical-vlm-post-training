#!/usr/bin/env python
"""Minimal Qwen2.5-VL image/text generation smoke test."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def build_messages(image: str | None, prompt: str) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = []
    if image:
        content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": prompt})
    return [{"role": "user", "content": content}]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--image", default=None, help="Optional image path or URL")
    parser.add_argument("--prompt", default="Describe the image briefly.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--output", default="reports/qwen25vl_smoke_generate.json")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--torch-dtype", default="bfloat16", choices=["auto", "bfloat16", "float16", "float32"])
    args = parser.parse_args()

    import torch
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    dtype_map = {
        "auto": "auto",
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }

    messages = build_messages(args.image, args.prompt)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=dtype_map[args.torch_dtype],
        device_map=args.device_map,
    )
    processor = AutoProcessor.from_pretrained(args.model_path)

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    target_device = "cuda" if torch.cuda.is_available() else "cpu"
    inputs = inputs.to(target_device)

    with torch.inference_mode():
        generated_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens)

    generated_ids_trimmed = [
        output_ids[len(input_ids) :] for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
    ]
    response = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    report = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "model_path": args.model_path,
        "image": args.image,
        "prompt": args.prompt,
        "max_new_tokens": args.max_new_tokens,
        "torch_dtype": args.torch_dtype,
        "device_map": args.device_map,
        "cuda_available": torch.cuda.is_available(),
        "response": response,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(response)
    print(f"Wrote smoke report to {output_path}")


if __name__ == "__main__":
    main()
