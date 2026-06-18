# Evaluation Refinement Runbook

本阶段目标不是继续训练，而是把医学 VQA 评估做得更贴近项目用户案例：

- 放射科规培医师：关注 `view`、`presence` 和结构化 VQA 练习。
- 医疗 AI 标注分析师：关注 badcase、幻觉、误报、漏报和标注不一致。

## 需要上传到服务器的脚本

把以下 `.py` 源文件上传到易嘉云项目的 `scripts/` 目录：

- `scripts/response_style_analysis.py`
- `scripts/medical_normalized_metrics.py`
- `scripts/build_badcase_gallery.py`
- `scripts/presence_confusion_matrix.py`
- `scripts/location_laterality_region_metrics.py`
- `scripts/abnormality_multilabel_metrics.py`

注意不要上传 `scripts/__pycache__/*.pyc`。

## 服务器路径

```bash
cd /root/yijia-tmp/medical-vlm-cxr-vqa-post-training
```

需要已有以下评测输出：

- `reports/qwen25vl_3b_base_eval_500_outputs.jsonl`
- `reports/qwen25vl_3b_lora_15k_eval_500_outputs.jsonl`
- `reports/qwen25vl_3b_lora_targeted_replay_6k_eval_500_outputs.jsonl`

## 1. 回答风格分析

用途：证明 SFT 是否把通用 VLM 的长句生成压缩为更适合 VQA/标注质控的标签式回答。

```bash
python scripts/response_style_analysis.py \
  --input base=reports/qwen25vl_3b_base_eval_500_outputs.jsonl \
  --input sft15k=reports/qwen25vl_3b_lora_15k_eval_500_outputs.jsonl \
  --input replay6k=reports/qwen25vl_3b_lora_targeted_replay_6k_eval_500_outputs.jsonl \
  --output-json reports/response_style_analysis_base_15k_replay6k.json \
  --output-md reports/response_style_analysis_base_15k_replay6k.md
```

重点看：

- `concise_label_style_rate`
- `verbose_rate`
- `over_12_words_rate`
- verbose examples

## 2. 医学归一化指标

用途：检查 `location`、`level`、`abnormality/type` 是否被严格字符串指标低估。

```bash
python scripts/medical_normalized_metrics.py \
  --input reports/qwen25vl_3b_lora_targeted_replay_6k_eval_500_outputs.jsonl \
  --output-json reports/qwen25vl_3b_lora_targeted_replay_6k_medical_normalized_metrics.json \
  --output-md reports/qwen25vl_3b_lora_targeted_replay_6k_medical_normalized_metrics.md
```

建议也对 15k 跑一份，便于对照：

```bash
python scripts/medical_normalized_metrics.py \
  --input reports/qwen25vl_3b_lora_15k_eval_500_outputs.jsonl \
  --output-json reports/qwen25vl_3b_lora_15k_medical_normalized_metrics.json \
  --output-md reports/qwen25vl_3b_lora_15k_medical_normalized_metrics.md
```

重点看：

- `medical_normalized_accuracy`
- `question_type_grouped.location.medical_normalized_accuracy`
- `question_type_grouped.level.medical_normalized_accuracy`
- `question_type_grouped.abnormality.label_micro_f1`
- `normalization_only_correct_examples`

## 3. Badcase Gallery

用途：把 base vs replay6k 的改善、退化和风险案例整理成可读 Markdown，用于项目报告和面试复盘。

```bash
python scripts/build_badcase_gallery.py \
  --base-outputs reports/qwen25vl_3b_base_eval_500_outputs.jsonl \
  --sft-outputs reports/qwen25vl_3b_lora_targeted_replay_6k_eval_500_outputs.jsonl \
  --base-name base \
  --sft-name replay6k \
  --output-json reports/badcase_gallery_base_vs_replay6k.json \
  --output-md reports/badcase_gallery_base_vs_replay6k.md \
  --max-per-section 8
```

## 4. Presence / Yes-No 误报漏报矩阵

用途：确认 replay6k 的价值到底来自减少误报，还是牺牲了阳性召回。

```bash
python scripts/presence_confusion_matrix.py \
  --input reports/qwen25vl_3b_lora_targeted_replay_6k_eval_500_outputs.jsonl \
  --output-json reports/qwen25vl_3b_lora_targeted_replay_6k_presence_confusion.json \
  --output-md reports/qwen25vl_3b_lora_targeted_replay_6k_presence_confusion.md
```

建议也对 15k 跑一份：

```bash
python scripts/presence_confusion_matrix.py \
  --input reports/qwen25vl_3b_lora_15k_eval_500_outputs.jsonl \
  --output-json reports/qwen25vl_3b_lora_15k_presence_confusion.json \
  --output-md reports/qwen25vl_3b_lora_15k_presence_confusion.md
```

重点看：

- `positive_recall_sensitivity`
- `negative_specificity`
- `false_positive_rate`
- `false_negative_rate`
- `top_findings_by_errors`

## 5. Location 左右 / 区域 / 解剖拆分指标

用途：把 `location` 总分拆成更可解释的错误来源。

```bash
python scripts/location_laterality_region_metrics.py \
  --input reports/qwen25vl_3b_lora_targeted_replay_6k_eval_500_outputs.jsonl \
  --output-json reports/qwen25vl_3b_lora_targeted_replay_6k_location_components.json \
  --output-md reports/qwen25vl_3b_lora_targeted_replay_6k_location_components.md
```

建议也对 15k 跑一份：

```bash
python scripts/location_laterality_region_metrics.py \
  --input reports/qwen25vl_3b_lora_15k_eval_500_outputs.jsonl \
  --output-json reports/qwen25vl_3b_lora_15k_location_components.json \
  --output-md reports/qwen25vl_3b_lora_15k_location_components.md
```

重点看：

- `side_accuracy`
- `region_accuracy`
- `anatomy_accuracy`
- `strict_component_accuracy`
- side / region / anatomy mismatch examples

## 6. Abnormality / Type 多标签指标

用途：对标注质控更友好地拆分 “漏掉 reference finding” 和 “编造 unsupported finding”。

```bash
python scripts/abnormality_multilabel_metrics.py \
  --input reports/qwen25vl_3b_lora_targeted_replay_6k_eval_500_outputs.jsonl \
  --output-json reports/qwen25vl_3b_lora_targeted_replay_6k_abnormality_multilabel.json \
  --output-md reports/qwen25vl_3b_lora_targeted_replay_6k_abnormality_multilabel.md
```

建议也对 15k 跑一份：

```bash
python scripts/abnormality_multilabel_metrics.py \
  --input reports/qwen25vl_3b_lora_15k_eval_500_outputs.jsonl \
  --output-json reports/qwen25vl_3b_lora_15k_abnormality_multilabel.json \
  --output-md reports/qwen25vl_3b_lora_15k_abnormality_multilabel.md
```

重点看：

- `precision`
- `recall`
- `f1`
- `top_labels_by_error`
- missing / unsupported examples

## 需要传回 Codex 的文件

跑完后把这些文件传回：

- `reports/response_style_analysis_base_15k_replay6k.json`
- `reports/response_style_analysis_base_15k_replay6k.md`
- `reports/qwen25vl_3b_lora_targeted_replay_6k_medical_normalized_metrics.json`
- `reports/qwen25vl_3b_lora_targeted_replay_6k_medical_normalized_metrics.md`
- `reports/qwen25vl_3b_lora_15k_medical_normalized_metrics.json`
- `reports/qwen25vl_3b_lora_15k_medical_normalized_metrics.md`
- `reports/badcase_gallery_base_vs_replay6k.md`
- `reports/qwen25vl_3b_lora_targeted_replay_6k_presence_confusion.json`
- `reports/qwen25vl_3b_lora_15k_presence_confusion.json`
- `reports/qwen25vl_3b_lora_targeted_replay_6k_location_components.json`
- `reports/qwen25vl_3b_lora_15k_location_components.json`
- `reports/qwen25vl_3b_lora_targeted_replay_6k_abnormality_multilabel.json`
- `reports/qwen25vl_3b_lora_15k_abnormality_multilabel.json`

## 阶段验收标准

本阶段通过不要求继续提升训练指标，而要求补齐项目证据链：

1. 能说明 base 是否更容易生成长句，SFT 是否更贴近结构化 VQA 标签。
2. 能说明 `location` 低分是否被同义位置标签低估。
3. 能列出典型 improvements、regressions、false positive、false negative。
4. 能把用户案例收束到教学练习和标注质控，而不是临床诊断。
