# Refined Error Diagnosis Summary

## Verdict

The six refined evaluation reports are sufficient to identify the current bottlenecks.

The main conclusion is:

- Targeted replay 6k is better for false-positive control and product-style output.
- 15k SFT is slightly better for positive recall and abnormality multi-label recall.
- Location errors are mainly laterality and region errors, not broad anatomy errors.
- Abnormality/type remains weak and should be framed as annotation-QA analysis, not reliable disease recognition.

## Presence / Yes-No

| Metric | 15k SFT | Replay 6k | Interpretation |
|---|---:|---:|---|
| Accuracy | 0.8333 | 0.8421 | replay slightly better |
| Positive precision | 0.8214 | 0.8627 | replay predicts fewer false positives |
| Positive recall / sensitivity | 0.8364 | 0.8000 | replay misses more positives |
| Negative specificity | 0.8305 | 0.8814 | replay better for negative cases |
| False positive rate | 0.1695 | 0.1186 | replay improves overcall |
| False negative rate | 0.1636 | 0.2000 | replay increases missed positives |

For the `presence` question type specifically:

| Metric | 15k SFT | Replay 6k |
|---|---:|---:|
| Accuracy | 0.8345 | 0.8633 |
| Sensitivity | 0.7500 | 0.7308 |
| Specificity | 0.8851 | 0.9425 |
| FP | 10 | 5 |
| FN | 13 | 14 |

This is a useful product tradeoff for annotation QA: replay6k reduces false positives, but it should not be described as improving sensitivity.

## Location

| Metric | 15k SFT | Replay 6k | Interpretation |
|---|---:|---:|---|
| Relaxed accuracy | 0.2687 | 0.2985 | replay slightly better |
| Strict component accuracy | 0.3433 | 0.3582 | replay slightly better |
| Side accuracy | 0.4386 | 0.4737 | replay slightly improves laterality |
| Region accuracy | 0.3704 | 0.3704 | no improvement |
| Anatomy accuracy | 0.8929 | 0.8571 | broad anatomy mostly OK, replay slightly worse |

The main location bottleneck is not whether the model knows the broad anatomy, but whether it can choose the correct side and fine region.

High-value examples include:

- left vs right swaps.
- unilateral vs bilateral errors.
- lung base vs lower lobe / upper lobe / hilar region confusion.
- abdomen or mediastinum questions being mapped into generic lung areas.

## Abnormality / Type Multi-Label

| Metric | 15k SFT | Replay 6k |
|---|---:|---:|
| Exact label set accuracy | 0.3688 | 0.3750 |
| Any overlap rate | 0.4437 | 0.4375 |
| Precision | 0.4320 | 0.4268 |
| Recall | 0.3687 | 0.3535 |
| F1 | 0.3978 | 0.3867 |

For `abnormality` only:

| Metric | 15k SFT | Replay 6k |
|---|---:|---:|
| Precision | 0.5077 | 0.5040 |
| Recall | 0.4177 | 0.3987 |
| F1 | 0.4583 | 0.4452 |

For `type`:

| Metric | 15k SFT | Replay 6k |
|---|---:|---:|
| Precision | 0.1795 | 0.1795 |
| Recall | 0.1750 | 0.1750 |
| F1 | 0.1772 | 0.1772 |

Replay6k does not improve multi-label abnormality/type performance. The 15k adapter is slightly better here.

## Evaluator Notes

The abnormality multi-label report exposes a small normalization artifact: `pleural pleural effusion` appears because the current synonym replacement maps `effusion` inside `pleural effusion`. This should be fixed before final reporting, but it does not change the broad conclusion: multi-label recall is weak.

The presence finding extractor also groups broad questions like `is there evidence of any abnormalities in this image?` under `any abnormalities`. This is useful for triage but should not be treated as a disease-specific finding.

## Product Interpretation

The current results support:

- radiology resident VQA practice for `view` and `presence`;
- medical AI annotation QA for false-positive / false-negative discovery;
- badcase gallery generation;
- output-style normalization from verbose prose to concise labels.

The current results do not support:

- reliable clinical localization;
- reliable severity grading;
- reliable abnormality multi-label extraction;
- reliable `type` classification.

## Recommended Next Training Direction

The highest-value next training direction is a presence-balanced replay run, not another broad location/type run.

Target:

- keep replay6k's false-positive reduction;
- recover the positive recall lost relative to 15k;
- focus on clinically salient positive presence cases such as pneumothorax, pleural effusion, edema, consolidation, pneumonia, fracture, and lymphadenopathy;
- keep negative replay samples to avoid returning to 15k's higher false-positive rate.

Proposed claim after such a run:

> Compared with the 15k SFT baseline, targeted replay reduces false-positive overcalls while maintaining or recovering positive recall on presence questions.

Do not optimize `location` next unless the project scope changes back toward localization. Location improvement would require more structured region supervision and stricter anatomical ontology, not only another small SFT subset.
