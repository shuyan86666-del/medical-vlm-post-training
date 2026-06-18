# Auxiliary Grounding Runbook

本阶段目标不是立刻再训练，而是把 `mimic-cxr-reports.zip` 和 `chest-imagenome-dataset-1.0.0.zip` 变成评估证据。

核心问题：

1. 500 held-out 中有多少样本能按 `study_id` 对齐原始影像报告。
2. 模型预测的 finding 是否能在报告 findings / impression 中找到文本支持。
3. VQA gold answer 是否也能在报告中找到支持，用来识别“模型错”与“标注粒度/同义词错配”。
4. Chest ImaGenome 是否能按 `dicom_id` 对齐结构化 finding / location 证据。

## 1. 查看两个 zip 的结构

如果路径不同，替换成服务器真实路径。

```bash
cd /root/yijia-tmp/medical-vlm-cxr-vqa-post-training

python scripts/inspect_auxiliary_archives.py \
  --archives /root/yijia-tmp/datasets/mimic-cxr-reports.zip /root/yijia-tmp/datasets/chest-imagenome-dataset-1.0.0.zip \
  --output reports/auxiliary_archives_inventory.json
```

把 `reports/auxiliary_archives_inventory.json` 发回，用来确认 Chest ImaGenome 的具体文件组织。

## 2. 构建 MIMIC-CXR 报告索引

```bash
python scripts/build_mimic_report_index.py \
  --reports-zip /root/yijia-tmp/datasets/mimic-cxr-reports.zip \
  --output-jsonl data_processed/mimic_cxr_report_index.jsonl \
  --report-output reports/mimic_cxr_report_index_report.json
```

这个索引用 `study_id` 连接 Medical-CXR-VQA，因为 VQA 数据里已经有 `study_id`。

## 3. 对齐 replay6k 与报告文本

```bash
python scripts/align_reports_to_cxr_vqa.py \
  --vqa-input reports/qwen25vl_3b_lora_targeted_replay_6k_eval_500_outputs.jsonl \
  --report-index data_processed/mimic_cxr_report_index.jsonl \
  --output-json reports/qwen25vl_3b_lora_targeted_replay_6k_report_alignment.json \
  --output-jsonl reports/qwen25vl_3b_lora_targeted_replay_6k_report_alignment_cases.jsonl
```

如果也要看 presence-balanced：

```bash
python scripts/align_reports_to_cxr_vqa.py \
  --vqa-input reports/qwen25vl_3b_lora_presence_balanced_replay_6k_eval_500_outputs.jsonl \
  --report-index data_processed/mimic_cxr_report_index.jsonl \
  --output-json reports/qwen25vl_3b_lora_presence_balanced_replay_6k_report_alignment.json \
  --output-jsonl reports/qwen25vl_3b_lora_presence_balanced_replay_6k_report_alignment_cases.jsonl
```

## 4. 初探 Chest ImaGenome

Chest ImaGenome 的 zip 结构可能包含 scene graph、object、attribute、bbox 等文件。先运行 profile，不直接假设 schema。

```bash
python scripts/profile_chest_imagenome_zip.py \
  --zip /root/yijia-tmp/datasets/chest-imagenome-dataset-1.0.0.zip \
  --vqa-input data_processed/medical_cxr_vqa_eval_500.jsonl \
  --output reports/chest_imagenome_profile_eval_500.json
```

把 `reports/chest_imagenome_profile_eval_500.json` 发回后，再写专门的 `dicom_id` 级结构化证据对齐脚本。

## 5. 本阶段需要回传的结果

- `reports/auxiliary_archives_inventory.json`
- `reports/mimic_cxr_report_index_report.json`
- `reports/qwen25vl_3b_lora_targeted_replay_6k_report_alignment.json`
- `reports/qwen25vl_3b_lora_targeted_replay_6k_report_alignment_cases.jsonl` 的前 10 行
- `reports/chest_imagenome_profile_eval_500.json`

这些文件足以判断下一步是做：

- report-grounded badcase 复盘；
- Chest ImaGenome 结构化 location/presence 评估；
- 还是构造更可靠的二阶段训练数据。

## 6. 升级版报告证据评估

v1 的短语匹配会低估 `location`，例如报告写 `right pleural effusion`，但 answer 是 `right area`。v2 会把 location 拆成 side / region / finding，把 presence 做否定识别，把 level 做 severity 证据。

```bash
python scripts/report_grounded_vqa_analysis.py \
  --vqa-input reports/qwen25vl_3b_lora_targeted_replay_6k_eval_500_outputs.jsonl \
  --report-index data_processed/mimic_cxr_report_index.jsonl \
  --output-json reports/qwen25vl_3b_lora_targeted_replay_6k_report_grounded_v2.json \
  --output-jsonl reports/qwen25vl_3b_lora_targeted_replay_6k_report_grounded_v2_cases.jsonl \
  --output-md reports/qwen25vl_3b_lora_targeted_replay_6k_report_grounded_v2.md
```

如果要对比 presence-balanced：

```bash
python scripts/report_grounded_vqa_analysis.py \
  --vqa-input reports/qwen25vl_3b_lora_presence_balanced_replay_6k_eval_500_outputs.jsonl \
  --report-index data_processed/mimic_cxr_report_index.jsonl \
  --output-json reports/qwen25vl_3b_lora_presence_balanced_replay_6k_report_grounded_v2.json \
  --output-jsonl reports/qwen25vl_3b_lora_presence_balanced_replay_6k_report_grounded_v2_cases.jsonl \
  --output-md reports/qwen25vl_3b_lora_presence_balanced_replay_6k_report_grounded_v2.md
```

## 7. Chest ImaGenome view 结构化校验

`chest-imagenome-dataset-1.0.0.zip` 里包含 `utils/cxr-record-list_view.csv`，可用 `dicom_id` 校验 view 题。

```bash
python scripts/chest_imagenome_view_eval.py \
  --chest-imagenome-zip /root/yijia-tmp/datasets/chest-imagenome-dataset-1.0.0.zip \
  --vqa-input reports/qwen25vl_3b_lora_targeted_replay_6k_eval_500_outputs.jsonl \
  --output-json reports/qwen25vl_3b_lora_targeted_replay_6k_chest_imagenome_view_eval.json \
  --output-jsonl reports/qwen25vl_3b_lora_targeted_replay_6k_chest_imagenome_view_eval_cases.jsonl
```
