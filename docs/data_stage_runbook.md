# Data Stage Runbook

## 阶段目标

当前阶段只做数据收集、审计、划分和格式转换，不训练。

阶段验收标准：

- Medical-CXR-VQA 元数据成功导出为 JSONL。
- 审计报告能看到 `rows`、`columns`、`question_type`、`answer`、`path/image` 字段。
- 图像路径可用率明确。如果没有 MIMIC-CXR-JPG 图像，必须记录为阻塞项，不进入 SFT。
- 生成 15k train 和 500 held-out eval。
- train/eval 没有 image-level 重叠。
- 生成 LLaMA-Factory 多模态 SFT JSON 和 `dataset_info.json` 占位。

## 数据事实

Hugging Face 的 `X-iZhang/Medical-CXR-VQA` 是 78k 级胸片 VQA 元数据，字段包括：

- `subject_id`
- `study_id`
- `dicom_id`
- `question`
- `question_type`
- `answer`
- `path`

PhysioNet 的 Medical-CXR-VQA v1.0.0 是更完整的大规模版本，来自 MIMIC-CXR，包含 780,014 QA 对，六类问题：abnormality、location、type、level、view、presence。

注意：Medical-CXR-VQA 元数据通常不直接包含图片文件，图片需要对应 MIMIC-CXR-JPG。MIMIC-CXR-JPG 需要 PhysioNet credentialed access。

## 推荐路径

```bash
export PROJECT_ROOT=/root/yijia-tmp/medical-vlm-cxr-vqa-post-training
export DATASET_ROOT=/root/yijia-tmp/datasets/Medical-CXR-VQA
export IMAGE_ROOT=/root/yijia-tmp/datasets/MIMIC-CXR-JPG
mkdir -p "$DATASET_ROOT" "$IMAGE_ROOT"
cd "$PROJECT_ROOT"
```

如果你把 MIMIC-CXR-JPG 解压成了带 `files/` 的目录，`IMAGE_ROOT` 应该指向包含 `files/` 的上层目录。

## Step 1：导出 Medical-CXR-VQA 元数据

如果服务器能访问 Hugging Face：

```bash
python scripts/export_medical_cxr_vqa_metadata.py \
  --hf-dataset X-iZhang/Medical-CXR-VQA \
  --split test \
  --output data_raw/medical_cxr_vqa_hf_test.jsonl \
  --report reports/medical_cxr_vqa_export_report.json
```

如果服务器访问 Hugging Face 不通，请在本地或其他网络环境下载数据文件后上传到：

`/root/yijia-tmp/datasets/Medical-CXR-VQA`

然后运行：

```bash
python scripts/export_medical_cxr_vqa_metadata.py \
  --local-input "$DATASET_ROOT" \
  --output data_raw/medical_cxr_vqa_local.jsonl \
  --report reports/medical_cxr_vqa_export_report.json
```

推荐本地上传路线：

1. 在浏览器打开 `https://huggingface.co/datasets/X-iZhang/Medical-CXR-VQA`。
2. 进入 `Files and versions`。
3. 下载 parquet 数据文件，上传到 `/root/yijia-tmp/datasets/Medical-CXR-VQA/`。
4. 用上面的 `--local-input "$DATASET_ROOT"` 命令导出 JSONL。

## Step 2：审计元数据和图像路径

时间预估：几分钟内，通常不需要 tmux。

```bash
python scripts/audit_medical_cxr_vqa.py \
  --input data_raw/medical_cxr_vqa_hf_test.jsonl \
  --image-root "$IMAGE_ROOT" \
  --output reports/medical_cxr_vqa_audit.json
```

如果使用本地导出的文件，把 `--input` 改为：

`data_raw/medical_cxr_vqa_local.jsonl`

必须检查：

- `detected_fields.image` 是否为 `path` 或其他图像字段。
- `image_path_availability.available_rate`。
- `question_type_distribution` 是否有六类或预期类别。
- `split_recommendation.needs_field_confirmation` 是否为 false。

## Step 3：生成 15k train 和 500 held-out eval

时间预估：几分钟内，通常不需要 tmux。

```bash
python scripts/prepare_cxr_vqa_splits.py \
  --input data_raw/medical_cxr_vqa_hf_test.jsonl \
  --image-root "$IMAGE_ROOT" \
  --train-output data_processed/medical_cxr_vqa_train_15k.jsonl \
  --eval-output data_processed/medical_cxr_vqa_eval_500.jsonl \
  --train-size 15000 \
  --eval-size 500 \
  --seed 42 \
  --report-output reports/medical_cxr_vqa_split_report.json
```

必须检查：

- `actual_train_size == 15000`
- `actual_eval_size == 500`
- `overlap_images` 为空。

## Step 3.5：生成所需图片清单

时间预估：几分钟内，通常不需要 tmux。

```bash
python scripts/make_required_image_manifest.py \
  --inputs data_processed/medical_cxr_vqa_train_15k.jsonl data_processed/medical_cxr_vqa_eval_500.jsonl \
  --image-root "$IMAGE_ROOT" \
  --manifest-output data_processed/required_images_15k_500.txt \
  --missing-output reports/required_images_15k_500_missing.txt \
  --report-output reports/required_images_15k_500_report.json
```

如果 `available_rate` 不是 1.0，需要先下载或放置 MIMIC-CXR-JPG 图片。元数据中的 `path` 形如：

`files/p19/p19014774/s58351241/2daa870d-5b7fbf00-43a2ee86-e63cf53b-0f936f2b.jpg`

因此 `IMAGE_ROOT` 应指向包含 `files/` 的目录，例如：

`/root/yijia-tmp/datasets/MIMIC-CXR-JPG`

如果已有 MIMIC-CXR-JPG 大目录或压缩包，可以只抽取本项目需要的图片。例如本地已下载：

`D:\BaiduNetdiskDownload\p19.zip`

先解压到：

`D:\BaiduNetdiskDownload\mimic_cxr_p19\files\p19\...`

再复制 required images：

```powershell
cd C:\Users\Lenovo\Desktop\medical-vlm-cxr-vqa-post-training

python scripts/copy_required_images.py `
  --manifest data_processed/required_images_15k_500.txt `
  --source-root "D:\BaiduNetdiskDownload\mimic_cxr_p19" `
  --dest-root "D:\BaiduNetdiskDownload\mimic_cxr_required_15k_500" `
  --report-output reports/copy_required_images_report.json
```

抽取完成后，把本地目录：

`D:\BaiduNetdiskDownload\mimic_cxr_required_15k_500\files`

上传到服务器：

`/root/yijia-tmp/datasets/MIMIC-CXR-JPG/files`

上传后重新运行 `make_required_image_manifest.py`，确认 `available_rate == 1.0`。

## Step 4：转换 LLaMA-Factory 格式

时间预估：几分钟内，通常不需要 tmux。

```bash
mkdir -p data_processed/llamafactory

python scripts/convert_to_llamafactory_qwen2vl.py \
  --input data_processed/medical_cxr_vqa_train_15k.jsonl \
  --output data_processed/llamafactory/cxr_vqa_train_15k.json \
  --image-root "$IMAGE_ROOT" \
  --dataset-info-output data_processed/llamafactory/dataset_info.json \
  --dataset-name cxr_vqa_train_15k
```

smoke 数据先取 100 条，并写入同一个 `dataset_info.json`：

```bash
python scripts/convert_to_llamafactory_qwen2vl.py \
  --input data_processed/medical_cxr_vqa_train_15k.jsonl \
  --output data_processed/llamafactory/cxr_vqa_smoke.json \
  --image-root "$IMAGE_ROOT" \
  --dataset-info-output data_processed/llamafactory/dataset_info.json \
  --dataset-name cxr_vqa_smoke \
  --max-samples 100
```

转换后验证：

```bash
python scripts/validate_llamafactory_vl_data.py \
  --input data_processed/llamafactory/cxr_vqa_smoke.json \
  --output reports/llamafactory_cxr_vqa_smoke_validation.json \
  --check-image-exists

python scripts/validate_llamafactory_vl_data.py \
  --input data_processed/llamafactory/cxr_vqa_train_15k.json \
  --output reports/llamafactory_cxr_vqa_train_15k_validation.json \
  --check-image-exists
```

## Step 5：500 held-out baseline eval smoke

时间预估：500 条单卡逐条生成可能需要 20-60 分钟，建议用 tmux 会话。

```bash
export MODEL_ROOT=/root/yijia-tmp/models/Qwen2.5-VL-3B-Instruct
export IMAGE_ROOT=/root/yijia-tmp/datasets/MIMIC-CXR-JPG

python scripts/baseline_qwen25vl_vqa_eval.py \
  --model-path "$MODEL_ROOT" \
  --input data_processed/medical_cxr_vqa_eval_500.jsonl \
  --image-root "$IMAGE_ROOT" \
  --output reports/qwen25vl_3b_base_eval_500_outputs.jsonl \
  --report reports/qwen25vl_3b_base_eval_500_generate_report.json \
  --max-new-tokens 64

python scripts/evaluate_vqa_outputs.py \
  --input reports/qwen25vl_3b_base_eval_500_outputs.jsonl \
  --answer-field answer \
  --prediction-field prediction \
  --output reports/qwen25vl_3b_base_eval_500_metrics.json
```

## 阶段门控

进入训练前必须把以下文件发回或同步回来：

- `reports/medical_cxr_vqa_export_report.json`
- `reports/medical_cxr_vqa_audit.json`
- `reports/medical_cxr_vqa_split_report.json`
- `reports/required_images_15k_500_report.json`
- `reports/llamafactory_cxr_vqa_smoke_validation.json`
- `reports/llamafactory_cxr_vqa_train_15k_validation.json`
- `reports/qwen25vl_3b_base_eval_500_generate_report.json`
- `reports/qwen25vl_3b_base_eval_500_metrics.json`
- `data_processed/llamafactory/dataset_info.json`

如果图像路径可用率不是 1.0，先处理路径或 MIMIC-CXR-JPG 下载，不进入 SFT。
