# AutoDL Qwen2.5-VL Runbook

## 推荐路径

本地 Windows 项目路径：

`C:\Users\Lenovo\Desktop\medical-vlm-cxr-vqa-post-training`

AutoDL 项目路径：

`/root/autodl-tmp/medical-vlm-cxr-vqa-post-training`

AutoDL LLaMA-Factory 路径：

`/root/autodl-tmp/LLaMA-Factory`

AutoDL 模型缓存路径：

`/root/autodl-tmp/models/Qwen2.5-VL-3B-Instruct`

AutoDL 数据路径：

`/root/autodl-tmp/datasets/Medical-CXR-VQA`

## 推荐环境

- GPU：RTX 4090 48GB。
- Python：3.10/3.11/3.12 均可，以 LLaMA-Factory/Qwen2.5-VL 兼容为准。
- 镜像：PyTorch CUDA 镜像。
- 环境：单独创建 LLaMA-Factory 环境。

示例：

```bash
cd /root/autodl-tmp
git clone https://github.com/hiyouga/LLaMA-Factory.git
cd /root/autodl-tmp/LLaMA-Factory
conda create -n llamafactory-qwen25vl python=3.10 -y
conda activate llamafactory-qwen25vl
pip install -e ".[torch,metrics]"
pip install qwen-vl-utils
```

如果需要 flash attention，先根据当前 CUDA/PyTorch 版本选择安装方式。安装失败不阻塞 Day 2 smoke，但要记录在 `reports/env_check.json`。

## 模型下载

建议把模型放到固定缓存目录：

```bash
mkdir -p /root/autodl-tmp/models
huggingface-cli download Qwen/Qwen2.5-VL-3B-Instruct \
  --local-dir /root/autodl-tmp/models/Qwen2.5-VL-3B-Instruct
```

如果 AutoDL 网络访问 Hugging Face 不稳定，可使用镜像源或提前上传模型目录。无论哪种方式，训练配置中的 `model_name_or_path` 都指向：

`/root/autodl-tmp/models/Qwen2.5-VL-3B-Instruct`

## smoke test 前检查

在项目目录运行：

```bash
cd /root/autodl-tmp/medical-vlm-cxr-vqa-post-training
python scripts/check_env.py --output reports/env_check.json
```

必须确认：

- `nvidia-smi` 可用。
- `torch.cuda.is_available()` 为 true。
- `transformers` 可导入。
- `peft` 可导入。
- `trl` 可导入。
- `datasets` 可导入。
- `qwen_vl_utils` 可导入。

## LLaMA-Factory 数据位置

LLaMA-Factory 默认从其仓库内 `data/dataset_info.json` 读取数据定义。建议 Day 2 确认后采用以下方式之一：

1. 将转换后的 JSON 放到 `/root/autodl-tmp/LLaMA-Factory/data/`，并向 `dataset_info.json` 添加本项目条目。
2. 使用 LLaMA-Factory 支持的 `dataset_dir` 指向本项目 `data_processed/llamafactory/`，并在该目录维护 `dataset_info.json`。

优先方式 2，便于项目自包含。

## 训练命令占位

smoke：

```bash
cd /root/autodl-tmp/LLaMA-Factory
llamafactory-cli train /root/autodl-tmp/medical-vlm-cxr-vqa-post-training/configs/llamafactory_qwen25vl_3b_lora_sft_smoke.yaml
```

15k full：

```bash
cd /root/autodl-tmp/LLaMA-Factory
llamafactory-cli train /root/autodl-tmp/medical-vlm-cxr-vqa-post-training/configs/llamafactory_qwen25vl_3b_lora_sft_15k.yaml
```

Day 1 配置是占位；Day 2 必须确认数据格式和实际 LLaMA-Factory 版本后再跑。

