# Medical VLM CXR VQA Post-Training

> 医学影像视觉语言模型后训练：基于 Qwen2.5-VL 的胸片 VQA LoRA SFT 与幻觉评测

This repository is a portfolio-grade medical multimodal post-training project. It builds a reproducible pipeline around **Qwen2.5-VL-3B-Instruct**, **LLaMA-Factory**, chest X-ray VQA supervised fine-tuning, and evidence-aware evaluation.

The goal is not to claim clinical deployment or public SOTA. The goal is to show a complete and auditable workflow:

```text
Data audit -> image-level split -> LLaMA-Factory VL format -> LoRA SFT
-> fixed held-out eval -> badcase analysis -> targeted replay
-> report-grounded evidence analysis
```

## Highlights

- **Model**: Qwen2.5-VL-3B-Instruct
- **Training**: LoRA SFT with LLaMA-Factory on a single RTX 4090 48GB host
- **Data**: Medical-CXR-VQA, 78,124 QA rows audited; 15,000 train samples and 500 fixed held-out eval samples
- **Leakage control**: image-level split, no train/eval image overlap
- **Evaluation**: exact match, relaxed accuracy, yes/no accuracy, question-type metrics, presence confusion matrix, component-level location metrics, multi-label abnormality metrics
- **Medical evidence check**: MIMIC-CXR report-grounded support analysis for potential unsupported predictions

## Main Results

All results below are measured on the same fixed 500 held-out eval set.

| Model variant | Exact Match | Relaxed Accuracy | Yes/No Accuracy |
|---|---:|---:|---:|
| Base Qwen2.5-VL-3B-Instruct | 28.0% | 32.4% | 58.33% |
| General 15k LoRA SFT | 56.4% | 59.8% | 83.33% |
| Targeted 5k continued SFT | 55.6% | 59.0% | 83.33% |
| Targeted replay 6k | **57.6%** | 60.4% | **84.21%** |
| Presence-balanced replay 6k | **57.6%** | **61.2%** | 83.33% |

Question-type relaxed accuracy:

| Question type | Base | 15k SFT | Targeted replay 6k | Presence-balanced 6k |
|---|---:|---:|---:|---:|
| view | 33.87% | 100.00% | 100.00% | 100.00% |
| presence | 69.78% | 83.45% | **86.33%** | 83.45% |
| location | 10.45% | 26.87% | **29.85%** | **29.85%** |
| level | 1.39% | **45.83%** | 43.06% | **45.83%** |
| abnormality | 29.75% | 52.07% | 51.24% | **56.20%** |
| type | 0.00% | **17.95%** | **17.95%** | **17.95%** |

Presence yes/no trade-off:

| Metric | 15k SFT | Targeted replay 6k | Presence-balanced 6k |
|---|---:|---:|---:|
| TP | 92 | 88 | **93** |
| TN | 98 | **104** | 97 |
| FP | 20 | **14** | 21 |
| FN | 18 | 22 | **17** |
| Sensitivity / Recall | 83.64% | 80.00% | **84.55%** |
| Specificity | 83.05% | **88.14%** | 82.20% |

Interpretation:

- **Targeted replay 6k** is the recommended conservative model for annotation quality control because it has the lowest false positives and highest specificity.
- **Presence-balanced replay 6k** is a recall-oriented ablation. It improves sensitivity and abnormality metrics, but false positives rebound.
- Location and type remain weak in absolute terms. This project does not claim reliable clinical localization.

## Static Demo

A privacy-preserving static demo is available at:

[demo/index.html](demo/index.html)

It shows:

- model comparison dashboard;
- training-data iteration story;
- presence FP/FN trade-off;
- report-grounded evidence gap;
- synthetic, de-identified example cases.

The demo does **not** run online inference and does **not** redistribute MIMIC-CXR images or reports.

## Repository Structure

```text
configs/      LLaMA-Factory LoRA SFT config files
docs/         project plan, runbooks, interview notes, release plan
scripts/      data audit, conversion, evaluation, badcase analysis scripts
reports/      lightweight public summaries and aggregate results
demo/         static public demo
data_raw/     local-only data placeholder, ignored by git
data_processed/ local-only processed data placeholder, ignored by git
experiments/  local-only adapter/checkpoint placeholder, ignored by git
```

## Reproducibility Notes

This repository intentionally excludes raw and restricted artifacts:

- no MIMIC-CXR-JPG images;
- no MIMIC-CXR report text;
- no Chest ImaGenome raw archive;
- no model or adapter weights;
- no full train/eval JSONL with image paths and labels;
- no per-sample report-grounded cases containing report snippets.

To reproduce the full pipeline, users need authorized access to the relevant datasets and should follow:

- [docs/data_strategy.md](docs/data_strategy.md)
- [docs/yijiayun_qwen25vl_runbook.md](docs/yijiayun_qwen25vl_runbook.md)
- [docs/data_stage_runbook.md](docs/data_stage_runbook.md)
- [docs/evaluation_refinement_runbook.md](docs/evaluation_refinement_runbook.md)

## Key Scripts

| Script | Purpose |
|---|---|
| `scripts/audit_medical_cxr_vqa.py` | Audit Medical-CXR-VQA fields, answer distribution, image availability |
| `scripts/prepare_cxr_vqa_splits.py` | Build image-level train/eval splits |
| `scripts/convert_to_llamafactory_qwen2vl.py` | Convert VQA rows into LLaMA-Factory multimodal SFT format |
| `scripts/baseline_qwen25vl_vqa_eval.py` | Run Qwen2.5-VL generation on fixed eval set |
| `scripts/evaluate_vqa_outputs.py` | Compute exact, relaxed, yes/no and question-type metrics |
| `scripts/analyze_vqa_badcases.py` | Compare outputs and generate badcase buckets |
| `scripts/presence_confusion_matrix.py` | Compute TP/TN/FP/FN and sensitivity/specificity |
| `scripts/location_laterality_region_metrics.py` | Decompose location into laterality, region and anatomy components |
| `scripts/abnormality_multilabel_metrics.py` | Multi-label abnormality/type precision, recall and F1 |
| `scripts/report_grounded_vqa_analysis.py` | Report-grounded evidence support analysis |

## Public Release Boundary

This repository is for research and interview demonstration only. It is not a medical device and should not be used for clinical diagnosis.

For what is public vs. private, see:

[docs/public_release_plan.md](docs/public_release_plan.md)

