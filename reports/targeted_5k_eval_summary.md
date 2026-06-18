# Targeted 5k Continued SFT Evaluation Summary

## Verdict

The targeted 5k continued SFT run is useful as an ablation, but it should **not** replace the 15k SFT adapter as the current best model.

It preserved most of the 15k performance but did not achieve the intended goal of improving `location`, `type`, or `level`.

## Overall Metrics

| Metric | 15k SFT | Targeted 5k | Delta |
|---|---:|---:|---:|
| Exact match | 0.564 | 0.556 | -0.008 |
| Relaxed accuracy | 0.598 | 0.590 | -0.008 |
| Yes/no accuracy | 0.8333 | 0.8333 | 0.000 |

## Question-Type Metrics

| Type | 15k relaxed | Targeted relaxed | Delta |
|---|---:|---:|---:|
| view | 1.0000 | 1.0000 | 0.0000 |
| presence | 0.8345 | 0.8489 | +0.0144 |
| location | 0.2687 | 0.2388 | -0.0299 |
| level | 0.4583 | 0.4306 | -0.0277 |
| abnormality | 0.5207 | 0.5124 | -0.0083 |
| type | 0.1795 | 0.1538 | -0.0257 |

## Badcase Shift

Comparing targeted 5k against the 15k adapter:

- 13 cases improved.
- 17 cases regressed.
- 188 cases remained wrong.
- 282 cases remained right.

The targeted run reduced some false positives:

- `false_positive_yes_no`: 20 -> 13
- `normal_or_negative_answer_predicted_abnormal`: 20 -> 13
- `presence_question_overcall`: 20 -> 13

But it worsened several intended target areas:

- `location_mismatch`: 49 -> 51
- `severity_level_mismatch`: 39 -> 41
- `finding_type_mismatch`: 32 -> 33
- `false_negative_yes_no`: 18 -> 25
- `missing_reference_finding`: 67 -> 70

## Interpretation

The negative-presence portion of the targeted data appears to make the model more conservative, reducing false positive overcalls. However, this comes with a tradeoff: more false negatives and slight degradation on `location`, `level`, and `type`.

This suggests the next targeted run should use replay and a smaller learning rate rather than pure continued fine-tuning on a skewed hard subset.

## Decision

Current best model remains:

`experiments/qwen25vl_3b_lora_sft_15k`

Targeted 5k is retained as:

`experiments/qwen25vl_3b_lora_sft_targeted_5k`

Its project value is as an ablation showing that hallucination/false-positive pressure can be reduced, but naive hard-subset continued SFT may hurt localization and sensitivity.

## Next Direction

Run a targeted replay experiment only if more improvement is needed:

- Mix hard cases with general replay samples from the 15k training set.
- Reduce learning rate to `1e-5`.
- Train for 1 epoch or fewer.
- Reduce negative-presence quota to avoid over-conservatism.
- Evaluate only on the same 500 held-out set.

