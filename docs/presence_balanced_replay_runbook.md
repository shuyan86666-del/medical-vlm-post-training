# Presence-Balanced Replay Runbook

## Goal

This run is designed after the refined error diagnosis:

- targeted replay 6k reduced false positives;
- targeted replay 6k also increased false negatives;
- the next useful run should recover positive presence recall while keeping false positives low.

This is **not** a broad location/type optimization run.

## Dataset Design

Build a 6k continued-SFT subset from the 15k training split only:

- target positive presence: 1,800
- other positive presence: 600
- negative presence: 1,200
- abnormality yes: 500
- abnormality no: 500
- view replay: 300
- general replay: 1,100

Target positive findings:

- pneumothorax
- pleural effusion / effusion
- edema
- consolidation
- pneumonia
- fracture
- lymphadenopathy
- atelectasis
- opacity

The fixed 500 held-out eval must not be used as training data.

## Files To Upload

Upload these local files to the server project:

- `scripts/build_presence_balanced_replay_sft_subset.py`
- `configs/llamafactory_qwen25vl_3b_lora_sft_presence_balanced_replay_6k.yaml`

Do not upload `scripts/__pycache__/*.pyc`.

## Server Commands

```bash
cd /root/yijia-tmp/medical-vlm-cxr-vqa-post-training
export IMAGE_ROOT=/root/yijia-tmp/datasets/MIMIC-CXR-JPG
```

### 1. Build subset

```bash
python scripts/build_presence_balanced_replay_sft_subset.py \
  --input data_processed/medical_cxr_vqa_train_15k.jsonl \
  --output data_processed/medical_cxr_vqa_presence_balanced_replay_6k.jsonl \
  --report-output reports/presence_balanced_replay_6k_subset_report.json \
  --seed 2028
```

Check:

- `rows == 6000`
- `duplicate_rows_due_to_oversampling` should be low or explainable.
- `subset_source_distribution` should match the planned quotas.

### 2. Convert to LLaMA-Factory format

```bash
python scripts/convert_to_llamafactory_qwen2vl.py \
  --input data_processed/medical_cxr_vqa_presence_balanced_replay_6k.jsonl \
  --output data_processed/llamafactory/cxr_vqa_presence_balanced_replay_6k.json \
  --image-root "$IMAGE_ROOT" \
  --dataset-info-output data_processed/llamafactory/dataset_info.json \
  --dataset-name cxr_vqa_presence_balanced_replay_6k
```

### 3. Validate data

```bash
python scripts/validate_llamafactory_vl_data.py \
  --input data_processed/llamafactory/cxr_vqa_presence_balanced_replay_6k.json \
  --output reports/llamafactory_cxr_vqa_presence_balanced_replay_6k_validation.json \
  --check-image-exists
```

Gate:

- `ok == true`
- `rows == 6000`
- `image_available_rate == 1.0`

### 4. Train

Time estimate: about 45-70 minutes on RTX 4090 48GB. 建议用 tmux 会话。

```bash
tmux new -s sft_presence_balanced_6k
cd /root/yijia-tmp/LLaMA-Factory

llamafactory-cli train \
  /root/yijia-tmp/medical-vlm-cxr-vqa-post-training/configs/llamafactory_qwen25vl_3b_lora_sft_presence_balanced_replay_6k.yaml
```

Output adapter:

`/root/yijia-tmp/medical-vlm-cxr-vqa-post-training/experiments/qwen25vl_3b_lora_sft_presence_balanced_replay_6k`

### 5. Fixed 500 held-out eval

Time estimate: 20-60 minutes. 建议用 tmux 会话。

```bash
cd /root/yijia-tmp/medical-vlm-cxr-vqa-post-training
export MODEL_ROOT=/root/yijia-tmp/models/Qwen2.5-VL-3B-Instruct
export IMAGE_ROOT=/root/yijia-tmp/datasets/MIMIC-CXR-JPG
export ADAPTER_PB6K=/root/yijia-tmp/medical-vlm-cxr-vqa-post-training/experiments/qwen25vl_3b_lora_sft_presence_balanced_replay_6k

python scripts/baseline_qwen25vl_vqa_eval.py \
  --model-path "$MODEL_ROOT" \
  --adapter-path "$ADAPTER_PB6K" \
  --input data_processed/medical_cxr_vqa_eval_500.jsonl \
  --image-root "$IMAGE_ROOT" \
  --output reports/qwen25vl_3b_lora_presence_balanced_replay_6k_eval_500_outputs.jsonl \
  --report reports/qwen25vl_3b_lora_presence_balanced_replay_6k_eval_500_generate_report.json \
  --max-new-tokens 64
```

### 6. Metrics

```bash
python scripts/evaluate_vqa_outputs.py \
  --input reports/qwen25vl_3b_lora_presence_balanced_replay_6k_eval_500_outputs.jsonl \
  --answer-field answer \
  --prediction-field prediction \
  --output reports/qwen25vl_3b_lora_presence_balanced_replay_6k_eval_500_metrics.json

python scripts/presence_confusion_matrix.py \
  --input reports/qwen25vl_3b_lora_presence_balanced_replay_6k_eval_500_outputs.jsonl \
  --output-json reports/qwen25vl_3b_lora_presence_balanced_replay_6k_presence_confusion.json \
  --output-md reports/qwen25vl_3b_lora_presence_balanced_replay_6k_presence_confusion.md

python scripts/location_laterality_region_metrics.py \
  --input reports/qwen25vl_3b_lora_presence_balanced_replay_6k_eval_500_outputs.jsonl \
  --output-json reports/qwen25vl_3b_lora_presence_balanced_replay_6k_location_components.json \
  --output-md reports/qwen25vl_3b_lora_presence_balanced_replay_6k_location_components.md

python scripts/abnormality_multilabel_metrics.py \
  --input reports/qwen25vl_3b_lora_presence_balanced_replay_6k_eval_500_outputs.jsonl \
  --output-json reports/qwen25vl_3b_lora_presence_balanced_replay_6k_abnormality_multilabel.json \
  --output-md reports/qwen25vl_3b_lora_presence_balanced_replay_6k_abnormality_multilabel.md
```

## Files To Send Back

- `reports/presence_balanced_replay_6k_subset_report.json`
- `reports/llamafactory_cxr_vqa_presence_balanced_replay_6k_validation.json`
- `experiments/qwen25vl_3b_lora_sft_presence_balanced_replay_6k/trainer_log.jsonl`
- `experiments/qwen25vl_3b_lora_sft_presence_balanced_replay_6k/adapter_config.json`
- `reports/qwen25vl_3b_lora_presence_balanced_replay_6k_eval_500_generate_report.json`
- `reports/qwen25vl_3b_lora_presence_balanced_replay_6k_eval_500_metrics.json`
- `reports/qwen25vl_3b_lora_presence_balanced_replay_6k_presence_confusion.json`
- `reports/qwen25vl_3b_lora_presence_balanced_replay_6k_location_components.json`
- `reports/qwen25vl_3b_lora_presence_balanced_replay_6k_abnormality_multilabel.json`

## Acceptance Criteria

Compared with replay6k:

- `presence.false_positive_rate` should stay close to replay6k or not rebound sharply.
- `presence.positive_recall_sensitivity` should improve.
- Overall `yes_no_accuracy` should not drop meaningfully.

Compared with 15k:

- `presence.negative_specificity` should remain clearly better than 15k.
- If sensitivity does not recover, this run is an informative negative result and should not replace replay6k.

## Optional External Files

The following files may help later, but are not required for this run:

- `mimic-cxr-reports.zip`: can be used to add report-grounded explanations or report-consistency checks.
- `chest-imagenome-dataset-1.0.0.zip`: can be used later for anatomy/finding-region grounding and stricter location evaluation.

They should not be mixed into this training run before we inspect their schema and confirm alignment with the current 4,238 image subset.
