#!/usr/bin/env python
"""Robust Hugging Face snapshot download for Qwen2.5-VL."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def verify_model_dir(model_dir: Path) -> dict[str, Any]:
    required_any = [
        ["config.json"],
        ["preprocessor_config.json", "processor_config.json"],
        ["tokenizer.json", "tokenizer.model"],
    ]
    missing_groups: list[list[str]] = []
    for group in required_any:
        if not any((model_dir / name).exists() for name in group):
            missing_groups.append(group)

    safetensors_files = sorted(model_dir.glob("*.safetensors"))
    bin_files = sorted(model_dir.glob("*.bin"))
    index_files = sorted(model_dir.glob("*.safetensors.index.json"))
    missing_weight_files: list[str] = []
    index_weight_count = None

    if index_files:
        index = load_json(index_files[0])
        weight_map = index.get("weight_map", {})
        expected_files = sorted(set(weight_map.values()))
        index_weight_count = len(expected_files)
        for filename in expected_files:
            path = model_dir / filename
            if not path.exists() or path.stat().st_size == 0:
                missing_weight_files.append(filename)

    zero_size_files = [
        str(path.relative_to(model_dir))
        for path in model_dir.rglob("*")
        if path.is_file() and path.stat().st_size == 0
    ]

    ok = not missing_groups and not missing_weight_files and not zero_size_files and bool(safetensors_files or bin_files)
    return {
        "ok": ok,
        "model_dir": str(model_dir),
        "missing_required_groups": missing_groups,
        "safetensors_files": [path.name for path in safetensors_files],
        "bin_files": [path.name for path in bin_files],
        "index_files": [path.name for path in index_files],
        "index_weight_count": index_weight_count,
        "missing_weight_files": missing_weight_files,
        "zero_size_files": zero_size_files,
        "total_size_gb": round(
            sum(path.stat().st_size for path in model_dir.rglob("*") if path.is_file()) / (1024**3),
            3,
        )
        if model_dir.exists()
        else 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--local-dir", default="/root/yijia-tmp/models/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--cache-dir", default="/root/yijia-tmp/hf_cache")
    parser.add_argument("--report", default="reports/qwen25vl_model_download.json")
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--retry-sleep", type=int, default=30)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--token", default=None, help="Optional HF token; otherwise uses HF_TOKEN env var/login cache")
    parser.add_argument("--disable-fast-transfer", action="store_true")
    args = parser.parse_args()

    local_dir = Path(args.local_dir)
    cache_dir = Path(args.cache_dir)
    report_path = Path(args.report)
    local_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HOME", str(cache_dir))
    os.environ.setdefault("HF_HUB_CACHE", str(cache_dir / "hub"))
    os.environ.setdefault("HF_XET_CACHE", str(cache_dir / "xet"))
    if not args.disable_fast_transfer:
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

    from huggingface_hub import snapshot_download

    attempts: list[dict[str, Any]] = []
    last_error = None
    started = time.time()

    for attempt in range(1, args.retries + 1):
        try:
            snapshot_download(
                repo_id=args.repo_id,
                repo_type="model",
                revision=args.revision,
                local_dir=str(local_dir),
                cache_dir=str(cache_dir / "hub"),
                max_workers=args.max_workers,
                resume_download=True,
                token=args.token,
            )
            attempts.append({"attempt": attempt, "status": "success"})
            last_error = None
            break
        except TypeError:
            snapshot_download(
                repo_id=args.repo_id,
                repo_type="model",
                revision=args.revision,
                local_dir=str(local_dir),
                cache_dir=str(cache_dir / "hub"),
                max_workers=args.max_workers,
                token=args.token,
            )
            attempts.append({"attempt": attempt, "status": "success_without_resume_arg"})
            last_error = None
            break
        except Exception as exc:  # noqa: BLE001
            last_error = repr(exc)
            attempts.append({"attempt": attempt, "status": "failed", "error": last_error})
            if attempt < args.retries:
                time.sleep(args.retry_sleep)

    verification = verify_model_dir(local_dir)
    report = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "repo_id": args.repo_id,
        "revision": args.revision,
        "local_dir": str(local_dir),
        "cache_dir": str(cache_dir),
        "max_workers": args.max_workers,
        "retries": args.retries,
        "fast_transfer_env": {
            "HF_HUB_ENABLE_HF_TRANSFER": os.environ.get("HF_HUB_ENABLE_HF_TRANSFER"),
            "HF_XET_HIGH_PERFORMANCE": os.environ.get("HF_XET_HIGH_PERFORMANCE"),
        },
        "elapsed_seconds": round(time.time() - started, 2),
        "attempts": attempts,
        "last_error": last_error,
        "verification": verification,
    }

    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    if last_error or not verification["ok"]:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        raise SystemExit(1)

    print(f"Model download verified: {local_dir}")
    print(f"Wrote report to {report_path}")


if __name__ == "__main__":
    main()

