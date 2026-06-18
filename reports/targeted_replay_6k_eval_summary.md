# Targeted Replay 6k Evaluation Summary

## Verdict

The targeted replay 6k run reaches the current acceptance bar.

It is the best product-oriented adapter so far because it improves the overall held-out metrics over the 15k SFT adapter while also improving the two user-case priorities we set for this stage: `location` accuracy and false-positive control.

Keep the 15k adapter as a strong balanced baseline. Use targeted replay 6k as the recommended model for the current project narrative.

## Overall Metrics

| Metric | Base | 15k SFT | Targeted 5k | Targeted Replay 6k |
|---|---:|---:|---:|---:|
| Exact match | 0.280 | 0.564 | 0.556 | 0.576 |
| Relaxed accuracy | 0.324 | 0.598 | 0.590 | 0.604 |
| Yes/no accuracy | 0.5833 | 0.8333 | 0.8333 | 0.8421 |

## Delta Against 15k SFT

| Metric | 15k SFT | Replay 6k | Delta |
|---|---:|---:|---:|
| Exact match | 0.564 | 0.576 | +0.012 |
| Relaxed accuracy | 0.598 | 0.604 | +0.006 |
| Yes/no accuracy | 0.8333 | 0.8421 | +0.0088 |

## Question-Type Metrics

| Type | 15k relaxed | Replay 6k relaxed | Delta |
|---|---:|---:|---:|
| view | 1.0000 | 1.0000 | 0.0000 |
| presence | 0.8345 | 0.8633 | +0.0288 |
| location | 0.2687 | 0.2985 | +0.0298 |
| level | 0.4583 | 0.4306 | -0.0277 |
| abnormality | 0.5207 | 0.5124 | -0.0083 |
| type | 0.1795 | 0.1795 | 0.0000 |

## Badcase Shift Against 15k SFT

| Bucket | Count |
|---|---:|
| 15k wrong, replay right | 18 |
| 15k right, replay wrong | 15 |
| both wrong | 183 |
| both right | 284 |

Replay 6k has a small but positive net movement: more corrections than regressions.

## Hallucination And Error Flags

| Flag | 15k SFT | Replay 6k | Direction |
|---|---:|---:|---|
| false_positive_yes_no | 20 | 14 | improved |
| normal_or_negative_answer_predicted_abnormal | 20 | 14 | improved |
| presence_question_overcall | 20 | 14 | improved |
| location_mismatch | 49 | 47 | improved |
| unsupported_finding | 61 | 60 | slightly improved |
| false_negative_yes_no | 18 | 22 | regressed |
| severity_level_mismatch | 39 | 41 | regressed |
| missing_reference_finding | 67 | 68 | slightly regressed |
| finding_type_mismatch | 32 | 32 | unchanged |

## Interpretation

The targeted 5k run showed that hard-subset continued SFT can reduce overcalling but may become too conservative. Replay 6k fixes the main weakness by mixing targeted hard cases with general replay samples from the original 15k distribution.

The result is exactly the kind of tradeoff that fits the project story:

- For radiology residents and clinical residents, location and presence questions matter because they map directly to auxiliary reading and triage workflows.
- For AI annotation analysts, lower false-positive overcalls are valuable because hallucinated labels increase manual correction cost.
- The model is still not a clinical diagnostic system, but it is a stronger chest X-ray VQA assistant under a fixed held-out evaluation protocol.

## Acceptance Decision

Accepted for the current stage.

Recommended model:

`experiments/qwen25vl_3b_lora_sft_targeted_replay_6k`

Reference baseline:

`experiments/qwen25vl_3b_lora_sft_15k`

Do not start another training run immediately. The next high-value step is to solidify evaluation and presentation:

- Add semantic relaxed metrics for severity labels.
- Add location normalization metrics.
- Add multi-label abnormality precision / recall / F1.
- Package results into a final project report and interview-ready resume bullets.
