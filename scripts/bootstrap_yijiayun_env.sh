#!/usr/bin/env bash
set -euo pipefail

# Bootstrap checks for YiJiaYun RTX 4090 48GB with pytorch-2.6.0/cuda-12.6/python-3.12.
# Run from the project root after uploading or cloning this repository.

export STORAGE_ROOT="${STORAGE_ROOT:-/root/yijia-tmp}"
export PROJECT_ROOT="${PROJECT_ROOT:-$STORAGE_ROOT/medical-vlm-cxr-vqa-post-training}"
export LLAMA_FACTORY_ROOT="${LLAMA_FACTORY_ROOT:-$STORAGE_ROOT/LLaMA-Factory}"

mkdir -p "$STORAGE_ROOT"

echo "[1/5] GPU and disk"
nvidia-smi || true
df -h

echo "[2/5] Python and torch"
python --version
python - <<'PY'
import sys
print("python:", sys.version)
try:
    import torch
    print("torch:", torch.__version__)
    print("torch cuda:", torch.version.cuda)
    print("cuda available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu:", torch.cuda.get_device_name(0))
except Exception as exc:
    print("torch check failed:", repr(exc))
PY

echo "[3/5] Install or update LLaMA-Factory"
if [ ! -d "$LLAMA_FACTORY_ROOT/.git" ]; then
  git clone https://github.com/hiyouga/LLaMA-Factory.git "$LLAMA_FACTORY_ROOT"
fi
cd "$LLAMA_FACTORY_ROOT"
git status --short
python -m pip install -U pip
python -m pip install -e ".[torch,metrics]"
python -m pip install qwen-vl-utils "huggingface_hub[hf_transfer]" hf_xet

echo "[4/5] Project env report"
cd "$PROJECT_ROOT"
python scripts/check_env.py --output reports/env_check_yijiayun.json

echo "[5/5] Done"
echo "Read reports/env_check_yijiayun.json before starting data audit or training."
