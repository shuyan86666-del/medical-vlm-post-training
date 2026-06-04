#!/usr/bin/env bash
set -euo pipefail

# Start a robust Qwen2.5-VL model download inside tmux.

SESSION_NAME="${SESSION_NAME:-qwen25vl_download}"
PROJECT_ROOT="${PROJECT_ROOT:-/root/yijia-tmp/medical-vlm-cxr-vqa-post-training}"
MODEL_ROOT="${MODEL_ROOT:-/root/yijia-tmp/models/Qwen2.5-VL-3B-Instruct}"
HF_CACHE_ROOT="${HF_CACHE_ROOT:-/root/yijia-tmp/hf_cache}"
MAX_WORKERS="${MAX_WORKERS:-8}"

if ! command -v tmux >/dev/null 2>&1; then
  echo "tmux is not installed. Install tmux or run scripts/download_qwen25vl_model.py directly in a persistent terminal."
  exit 1
fi

mkdir -p "$MODEL_ROOT" "$HF_CACHE_ROOT"
cd "$PROJECT_ROOT"

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
  echo "tmux session already exists: $SESSION_NAME"
  echo "Attach with: tmux attach -t $SESSION_NAME"
  exit 0
fi

tmux new-session -d -s "$SESSION_NAME" \
  "cd '$PROJECT_ROOT' && python scripts/download_qwen25vl_model.py --local-dir '$MODEL_ROOT' --cache-dir '$HF_CACHE_ROOT' --max-workers '$MAX_WORKERS' | tee reports/qwen25vl_model_download.log"

echo "Started tmux session: $SESSION_NAME"
echo "Attach: tmux attach -t $SESSION_NAME"
echo "Detach inside tmux: Ctrl-b then d"
echo "Report: reports/qwen25vl_model_download.json"

