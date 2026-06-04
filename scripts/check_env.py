#!/usr/bin/env python
"""Check the AutoDL/Python environment before Qwen2.5-VL smoke tests."""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PACKAGES = [
    ("torch", "torch"),
    ("transformers", "transformers"),
    ("peft", "peft"),
    ("trl", "trl"),
    ("datasets", "datasets"),
    ("qwen_vl_utils", "qwen_vl_utils"),
    ("flash_attn", "flash_attn"),
]


def check_import(module_name: str) -> dict[str, Any]:
    result: dict[str, Any] = {"available": False, "version": None, "error": None}
    try:
        module = importlib.import_module(module_name)
        result["available"] = True
        result["version"] = getattr(module, "__version__", None)
    except Exception as exc:  # noqa: BLE001
        result["error"] = repr(exc)
    return result


def run_nvidia_smi() -> dict[str, Any]:
    try:
        completed = subprocess.run(
            ["nvidia-smi"],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        return {
            "available": completed.returncode == 0,
            "returncode": completed.returncode,
            "stdout": completed.stdout[-4000:],
            "stderr": completed.stderr[-4000:],
        }
    except FileNotFoundError:
        return {"available": False, "returncode": None, "stdout": "", "stderr": "nvidia-smi not found"}


def torch_cuda_info() -> dict[str, Any]:
    info: dict[str, Any] = {"available": False}
    try:
        import torch

        info.update(
            {
                "available": torch.cuda.is_available(),
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
                "devices": [],
            }
        )
        if torch.cuda.is_available():
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                info["devices"].append(
                    {
                        "index": idx,
                        "name": props.name,
                        "total_memory_gb": round(props.total_memory / (1024**3), 2),
                        "major": props.major,
                        "minor": props.minor,
                    }
                )
    except Exception as exc:  # noqa: BLE001
        info["error"] = repr(exc)
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="reports/env_check.json")
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "python": {
            "executable": sys.executable,
            "version": sys.version,
            "platform": platform.platform(),
        },
        "nvidia_smi": run_nvidia_smi(),
        "cuda": torch_cuda_info(),
        "packages": {name: check_import(module) for name, module in PACKAGES},
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Wrote environment report to {output_path}")


if __name__ == "__main__":
    main()

