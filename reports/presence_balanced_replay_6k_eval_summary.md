# Presence-Balanced Replay 6k Evaluation Summary

## Verdict

The presence-balanced replay 6k run is valid and informative, but it should **not** replace targeted replay 6k as the hallucination-control model.

It achieves the intended recovery of positive recall, but the false-positive rate rebounds sharply. Therefore, it is best kept as a recall-oriented ablation and a useful model variant, not the final conservative product adapter.

## Data And Training Checks

- Subset rows: 6,000.
- Validation rows: 6,000.
- Validation errors: 0.
- Image availability: 1.0.
- Training steps: 750 / 750.
- Runtime from trainer log: about 53m57s.
- Final logged loss: about 0.109.

Important caveat:

- `duplicate_rows_due_to_oversampling`: 1,131.
- `target_positive_presence` source rows: 1,105, sampled as 1,800.

This oversampling likely pushed the adapter toward more positive answers, improving recall but increasing false positives.

## Overall Eval

| Metric | 15k SFT | Targeted Replay 6k | Presence-Balanced 6k |
|---|---:|---:|---:|
| Exact match | 0.564 | 0.576 | 0.576 |
| Relaxed accuracy | 0.598 | 0.604 | 0.612 |
| Yes/no accuracy | 0.8333 | 0.8421 | 0.8333 |

Presence-balanced 6k has the best relaxed accuracy so far, mainly from improved abnormality performance. However, yes/no accuracy falls back to the 15k level.

## Question-Type Metrics

| Type | 15k relaxed | Replay6k relaxed | Presence-Balanced relaxed |
|---|---:|---:|---:|
| view | 1.0000 | 1.0000 | 1.0000 |
| presence | 0.8345 | 0.8633 | 0.8345 |
| location | 0.2687 | 0.2985 | 0.2985 |
| level | 0.4583 | 0.4306 | 0.4583 |
| abnormality | 0.5207 | 0.5124 | 0.5620 |
| type | 0.1795 | 0.1795 | 0.1795 |

The main gain is `abnormality`. Presence accuracy regresses from replay6k back to the 15k level.

## Presence / Yes-No Tradeoff

Overall yes/no:

| Metric | 15k SFT | Replay6k | Presence-Balanced |
|---|---:|---:|---:|
| TP | 92 | 88 | 93 |
| TN | 98 | 104 | 97 |
| FP | 20 | 14 | 21 |
| FN | 18 | 22 | 17 |
| Sensitivity | 0.8364 | 0.8000 | 0.8455 |
| Specificity | 0.8305 | 0.8814 | 0.8220 |
| FPR | 0.1695 | 0.1186 | 0.1780 |
| FNR | 0.1636 | 0.2000 | 0.1545 |

Presence question type only:

| Metric | 15k SFT | Replay6k | Presence-Balanced |
|---|---:|---:|---:|
| TP | 39 | 38 | 43 |
| TN | 77 | 82 | 73 |
| FP | 10 | 5 | 14 |
| FN | 13 | 14 | 9 |
| Sensitivity | 0.7500 | 0.7308 | 0.8269 |
| Specificity | 0.8851 | 0.9425 | 0.8391 |

This confirms the training hypothesis and the tradeoff:

- positive recall improves strongly;
- false negatives decrease;
- false positives increase beyond both replay6k and 15k.

## Location

| Metric | 15k SFT | Replay6k | Presence-Balanced |
|---|---:|---:|---:|
| Relaxed | 0.2687 | 0.2985 | 0.2985 |
| Strict component | 0.3433 | 0.3582 | 0.3731 |
| Side accuracy | 0.4386 | 0.4737 | 0.4912 |
| Region accuracy | 0.3704 | 0.3704 | 0.3704 |
| Anatomy accuracy | 0.8929 | 0.8571 | 0.8571 |

Presence-balanced slightly improves laterality/component metrics but does not fix region grounding.

## Abnormality / Type Multi-Label

| Metric | 15k SFT | Replay6k | Presence-Balanced |
|---|---:|---:|---:|
| Overall precision | 0.4320 | 0.4268 | 0.4634 |
| Overall recall | 0.3687 | 0.3535 | 0.3838 |
| Overall F1 | 0.3978 | 0.3867 | 0.4199 |
| Abnormality F1 | 0.4583 | 0.4452 | 0.4876 |
| Type F1 | 0.1772 | 0.1772 | 0.1772 |

This is the strongest positive result from the run. It improves abnormality multi-label quality but leaves `type` unchanged.

## First 10 Output Sanity Check

The first 10 JSONL rows show valid format and concise predictions. No generation-format drift was observed.

Observed examples:

- view examples are correct and concise.
- negative pneumothorax / pulmonary metastasis examples are correctly answered `no`.
- location still has mismatch: `right area` predicted as `bilateral area`.
- level can still understate severity: `moderate` predicted as `small`.
- multi-label abnormality remains incomplete or substituted: `vascular congestion,edema,pleural effusion` predicted as `atelectasis`.

## Decision

Do not replace targeted replay 6k for the final hallucination-control narrative.

Recommended model roles:

- `targeted_replay_6k`: best conservative / false-positive-control adapter.
- `presence_balanced_replay_6k`: best recall-oriented and abnormality-F1 ablation.
- `15k`: strong general baseline.

The run supports an interview-quality conclusion:

> Data rebalancing can trade false positives for false negatives in medical VQA. The presence-balanced run improves positive recall and abnormality multi-label F1, but it sacrifices specificity. For medical annotation QA, model selection should depend on whether the workflow prioritizes reducing false alarms or reducing missed positives.

## Next Recommendation

Stop training for now. The current evidence is strong enough for project packaging.

If another run is required later, it should reduce oversampling:

- lower target positive presence quota;
- increase negative presence replay;
- avoid duplicate-heavy sampling;
- keep replay6k as the start adapter.

But the higher-value next stage is to integrate `mimic-cxr-reports.zip` and `chest-imagenome-dataset-1.0.0.zip` for report-grounded analysis and stricter grounding evaluation, not more blind SFT.
