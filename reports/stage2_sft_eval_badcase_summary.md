# Qwen2.5-VL CXR VQA SFT Evaluation And Badcase Summary

## Experiment Setup

- Base model: Qwen2.5-VL-3B-Instruct.
- Post-training: LoRA SFT with LLaMA-Factory.
- Training data: 15,000 Medical-CXR-VQA samples.
- Evaluation data: fixed 500 held-out Medical-CXR-VQA samples.
- Split rule: image-level split, no train/eval image overlap.
- Image source: required MIMIC-CXR-JPG subset, 4,238 unique images.
- Hardware: RTX 4090 48GB.

## Main Result

| Metric | Base | SFT 15k | Delta |
|---|---:|---:|---:|
| Exact match | 0.280 | 0.564 | +0.284 |
| Relaxed accuracy | 0.324 | 0.598 | +0.274 |
| Yes/no accuracy | 0.583 | 0.833 | +0.250 |

The SFT model improves all core metrics on the same 500 held-out samples. The gain is large enough to support the project claim that a compact, reproducible 15k LoRA SFT run can adapt a general Qwen2.5-VL-3B-Instruct model to chest X-ray VQA label style and domain-specific answer space.

## Question-Type Breakdown

| Type | Rows | Base exact | SFT exact | Delta exact | Base relaxed | SFT relaxed | Delta relaxed |
|---|---:|---:|---:|---:|---:|---:|---:|
| view | 62 | 0.3065 | 1.0000 | +0.6935 | 0.3387 | 1.0000 | +0.6613 |
| presence | 139 | 0.6978 | 0.8345 | +0.1367 | 0.6978 | 0.8345 | +0.1367 |
| location | 67 | 0.0746 | 0.2388 | +0.1642 | 0.1045 | 0.2687 | +0.1642 |
| level | 72 | 0.0000 | 0.4167 | +0.4167 | 0.0139 | 0.4583 | +0.4444 |
| abnormality | 121 | 0.1570 | 0.4298 | +0.2728 | 0.2975 | 0.5207 | +0.2232 |
| type | 39 | 0.0000 | 0.1538 | +0.1538 | 0.0000 | 0.1795 | +0.1795 |

The strongest improvements are in `view`, `level`, and `abnormality`. The hardest categories after SFT are still `location` and `type`, suggesting that future work should focus on laterality, anatomical region grounding, and fine-grained attribute wording.

## Case Buckets

| Bucket | Count | Interpretation |
|---|---:|---|
| base wrong, SFT right | 159 | Clear adaptation gain from SFT. |
| base right, SFT wrong | 22 | Regressions introduced by SFT. |
| both wrong | 179 | Remaining hard cases and badcase pool. |
| both right | 140 | Stable easy cases. |

SFT produces many more improvements than regressions. The 22 regressions are important because they reveal typical medical VLM risks: false positive findings, laterality flips, and overconfident yes/no mistakes.

## Hallucination And Error Flags

The current flags are heuristic and should be treated as triage labels rather than clinical ground truth.

| Flag | Count | Meaning |
|---|---:|---|
| missing_reference_finding | 67 | SFT omitted one or more labeled findings. |
| unsupported_finding | 61 | SFT predicted a finding not in the reference answer. |
| location_mismatch | 49 | SFT gave the wrong anatomical side/region. |
| severity_level_mismatch | 39 | SFT predicted the wrong severity level. |
| finding_type_mismatch | 32 | SFT predicted the wrong attribute/type. |
| false_positive_yes_no | 20 | SFT answered yes when reference was no. |
| normal_or_negative_answer_predicted_abnormal | 20 | Negative/normal label was turned into an abnormal answer. |
| presence_question_overcall | 20 | Presence question was overcalled as positive. |
| false_negative_yes_no | 18 | SFT answered no when reference was yes. |

## Representative Improvements

- Level grounding improved: for pneumothorax severity, base often answered a location such as `Upper Left Lung Field`, while SFT answered `small`.
- Location grounding improved in some cases: for pneumothorax location, SFT correctly produced `right apical area` where base only said `Right side`.
- Label-style adaptation improved: base often generated long radiology-style prose, while SFT learned concise Medical-CXR-VQA labels such as `pneumothorax`, `opacity`, `left area`, or `subcutaneous`.
- View classification improved strongly: SFT reached 1.0 exact on the 62 view questions.

## Remaining Badcase Patterns

- Laterality and region confusion: SFT still confuses `right area`, `left area`, `bilateral area`, `right lung base`, and `left lower lobe`.
- Severity confusion: SFT confuses nearby labels such as `slight`, `mild`, `minimal`, `small`, and `moderate`.
- Finding substitution: SFT sometimes predicts common findings such as `atelectasis`, `pleural effusion`, `opacity`, or `cardiomegaly` when the reference contains a different finding.
- Multi-label incompleteness: for abnormality-list questions, SFT may output only one finding when the reference has multiple findings.
- False positives on negative questions: a subset of normal/negative answers are overcalled as abnormal, matching a common hallucination concern in CXR VLM evaluation.

## Interpretation For Resume And Interview

This project demonstrates a complete medical multimodal post-training loop:

1. Audited Medical-CXR-VQA metadata and image availability.
2. Built an image-level split to prevent train/eval leakage.
3. Converted CXR VQA samples to LLaMA-Factory Qwen2.5-VL multimodal SFT format.
4. Ran Qwen2.5-VL-3B baseline evaluation on a fixed 500-sample held-out set.
5. Performed LoRA SFT on 15k samples with RTX 4090 48GB.
6. Evaluated base vs SFT with exact match, relaxed accuracy, yes/no accuracy, and question-type grouping.
7. Built a badcase and hallucination analysis workflow.

The most interview-relevant point is not just the metric improvement, but the engineering discipline: data audit first, image-level split, smoke run before full run, same held-out eval for base and SFT, and structured badcase analysis after aggregate metrics.

## Recommended Next Iteration

Do not immediately tune hyperparameters based only on the current aggregate score. The first 15k run is already a strong MVP. The next high-value step is targeted analysis:

- Stratify errors by question type and answer label frequency.
- Build a small curated badcase set for `location`, `type`, and false positive presence questions.
- Consider a second SFT run with data rebalancing toward `location`, `level`, and `type`.
- Add report-grounded or Chest ImaGenome-derived checks later if the project moves beyond MVP.

