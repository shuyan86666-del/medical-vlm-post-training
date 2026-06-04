# YiJiaYun Qwen2.5-VL Runbook

## 当前云主机

平台：易嘉云 `www.yijiayun.com`

实例：

- GPU：NVIDIA RTX 4090 48GB * 1
- CPU：16 核
- 内存：64GB
- 系统盘：50GB
- 数据盘：免费 50GB，当前付费 0GB

推荐官方镜像：

`pytorch-2.6.0, cuda-12.6, python-3.12`

原因：

- 满足 LLaMA-Factory 当前 `main` 依赖：`Python >= 3.11`、`torch >= 2.4.0`。
- 比 `pytorch-2.8.0` 更稳，降低 `flash_attn`、`transformers`、`peft` 的兼容风险。
- 比 `pytorch-2.3.1` 新，避免不满足 `torch >= 2.4.0`。

## 路径规划

不要再使用 AutoDL 专属路径 `/root/autodl-tmp` 或泛化路径 `/root/workspace` 作为默认路径。易嘉云当前机器有两个数据盘：

- `/root/yijia-tmp`：数据盘，快，50GB，实例关机数据不会丢失，适合放项目、模型、数据和实验输出。
- `/root/yijia-pub`：公共盘，慢，删除实例数据不会丢失，但所有人都可以访问，不适合放本项目私有数据或模型。

本项目统一放在 `/root/yijia-tmp`：

```bash
export STORAGE_ROOT=/root/yijia-tmp
export PROJECT_ROOT=/root/yijia-tmp/medical-vlm-cxr-vqa-post-training
export LLAMA_FACTORY_ROOT=/root/yijia-tmp/LLaMA-Factory
export MODEL_ROOT=/root/yijia-tmp/models/Qwen2.5-VL-3B-Instruct
export DATASET_ROOT=/root/yijia-tmp/datasets/Medical-CXR-VQA
export IMAGE_ROOT=/root/yijia-tmp/datasets/Medical-CXR-VQA/images
```

如果 `df -h` 显示 `/root/yijia-tmp` 已挂载，就直接使用。必要时创建子目录：

```bash
mkdir -p /root/yijia-tmp
```

50GB 数据盘足够做环境、代码、3B 模型和小规模 smoke；如果完整 Medical-CXR-VQA 图像较大，15k full 前需要确认磁盘余量。

## 开机后第一轮检查

```bash
nvidia-smi
python --version
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
df -h
```

期望：

- `nvidia-smi` 能看到 RTX 4090 48GB。
- Python 为 3.12。
- torch 为 2.6.0 左右。
- CUDA 为 12.6 左右。
- `torch.cuda.is_available()` 为 `True`。

## 安装 LLaMA-Factory

建议直接使用镜像自带 Python/PyTorch，再安装 LLaMA-Factory 所需包：

```bash
export STORAGE_ROOT=/root/yijia-tmp
export LLAMA_FACTORY_ROOT=/root/yijia-tmp/LLaMA-Factory
mkdir -p "$STORAGE_ROOT"
cd "$STORAGE_ROOT"
git clone https://github.com/hiyouga/LLaMA-Factory.git
cd "$LLAMA_FACTORY_ROOT"
pip install -U pip
pip install -e ".[torch,metrics]"
pip install qwen-vl-utils
```

如果 `flash_attn` 不是现成可用，先不要强行卡住 Day 2。记录为 unavailable，完成 baseline load/generate smoke 后再处理性能优化。

## 拉取本项目

如果项目还没有 git 远端，先从本地上传整个目录到：

`/root/yijia-tmp/medical-vlm-cxr-vqa-post-training`

如果后续建了 git 仓库，则：

```bash
cd /root/yijia-tmp
git clone <your-repo-url> medical-vlm-cxr-vqa-post-training
```

进入项目：

```bash
export PROJECT_ROOT=/root/yijia-tmp/medical-vlm-cxr-vqa-post-training
cd "$PROJECT_ROOT"
```

## 项目环境检查

```bash
python scripts/check_env.py --output reports/env_check_yijiayun.json
```

报告必须重点看：

- `nvidia_smi.available`
- `cuda.available`
- `packages.torch.available`
- `packages.transformers.available`
- `packages.peft.available`
- `packages.trl.available`
- `packages.datasets.available`
- `packages.qwen_vl_utils.available`

## 下载模型

推荐固定路径：

```bash
export MODEL_ROOT=/root/yijia-tmp/models/Qwen2.5-VL-3B-Instruct
mkdir -p "$(dirname "$MODEL_ROOT")"
huggingface-cli download Qwen/Qwen2.5-VL-3B-Instruct --local-dir "$MODEL_ROOT"
```

如果 Hugging Face 网络不稳定，可以使用镜像源、ModelScope 或本地上传模型目录。无论哪种方式，项目配置中的 `model_name_or_path` 都应指向：

`/root/yijia-tmp/models/Qwen2.5-VL-3B-Instruct`

更稳的推荐方案是使用项目脚本，支持缓存目录、重试、多线程和下载后校验：

```bash
cd /root/yijia-tmp/medical-vlm-cxr-vqa-post-training
python -m pip install -U "huggingface_hub[hf_transfer]" hf_xet
python scripts/download_qwen25vl_model.py \
  --local-dir /root/yijia-tmp/models/Qwen2.5-VL-3B-Instruct \
  --cache-dir /root/yijia-tmp/hf_cache \
  --max-workers 8 \
  --retries 5 \
  --report reports/qwen25vl_model_download.json
```

如果预计运行超过 10 分钟，请使用 tmux：

```bash
cd /root/yijia-tmp/medical-vlm-cxr-vqa-post-training
bash scripts/download_qwen25vl_model_tmux.sh
tmux attach -t qwen25vl_download
```

tmux 中按 `Ctrl-b` 再按 `d` 可以 detach，下载会继续在后台运行。

bootstrap 和模型下载可以并行开两个终端执行。bootstrap 写 LLaMA-Factory 目录和 Python 依赖，模型下载写 `/root/yijia-tmp/models` 和 `/root/yijia-tmp/hf_cache`，不会冲突。

如果 Hugging Face 日志出现 `[Errno 101] Network is unreachable`，改用 ModelScope：

```bash
cd /root/yijia-tmp/medical-vlm-cxr-vqa-post-training
python -m pip install -U modelscope
tmux new -s qwen25vl_modelscope
modelscope download \
  --model Qwen/Qwen2.5-VL-3B-Instruct \
  --local_dir /root/yijia-tmp/models/Qwen2.5-VL-3B-Instruct \
  2>&1 | tee reports/qwen25vl_modelscope_download.log
```

后续类似 SFT、全量评测、长时间下载这类命令，不再专门写 tmux 包装脚本；执行前会直接给出时间预估并提醒用 tmux 会话。

## Day 2 执行顺序

1. 检查 GPU、Python、torch、CUDA。
2. 安装 LLaMA-Factory 和多模态依赖。
3. 上传或拉取本项目。
4. 运行 `scripts/check_env.py`。
5. 下载或挂载 Medical-CXR-VQA。
6. 运行数据审计脚本。
7. 确认字段和图像路径。
8. 生成 15k train / 500 held-out eval split。
9. 转换 LLaMA-Factory 多模态 SFT 格式。
10. 准备 100 条 baseline eval smoke。

## 数据审计命令占位

本地 JSONL：

```bash
python scripts/audit_medical_cxr_vqa.py \
  --input "$DATASET_ROOT/medical_cxr_vqa.jsonl" \
  --image-root "$IMAGE_ROOT" \
  --output reports/medical_cxr_vqa_audit_yijiayun.json
```

HF dataset：

```bash
python scripts/audit_medical_cxr_vqa.py \
  --input "<hf-dataset-name>" \
  --split train \
  --image-root "$IMAGE_ROOT" \
  --output reports/medical_cxr_vqa_audit_yijiayun.json
```

Day 2 的关键不是立刻训练，而是先拿到审计报告中的字段名、图像路径可用率和 image-level split 可行性。

## 模型加载和生成 smoke

模型下载后，先跑纯文本 smoke：

```bash
python scripts/smoke_qwen25vl_generate.py \
  --model-path "$MODEL_ROOT" \
  --prompt "Answer in one sentence: what is chest X-ray VQA?" \
  --output reports/qwen25vl_text_smoke.json
```

再用一张本地胸片做图文 smoke：

```bash
python scripts/smoke_qwen25vl_generate.py \
  --model-path "$MODEL_ROOT" \
  --image "$IMAGE_ROOT/<one-image-file>" \
  --prompt "What abnormalities are visible in this chest X-ray? Answer cautiously." \
  --output reports/qwen25vl_image_smoke.json
```

这一步只验证加载和生成，不作为正式评测。
