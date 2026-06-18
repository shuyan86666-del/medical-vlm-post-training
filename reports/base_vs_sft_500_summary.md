# Base vs SFT 500 Held-out Summary

## Setup

- Base model: Qwen2.5-VL-3B-Instruct.
- SFT model: Qwen2.5-VL-3B-Instruct + LoRA SFT on 15k Medical-CXR-VQA samples.
- Eval set: fixed 500 held-out Medical-CXR-VQA samples.
- Split: image-level split, no train/eval image overlap.
- Images: required MIMIC-CXR-JPG subset, image availability verified.

## Overall Metrics

| Metric | Base | SFT 15k | Delta |
|---|---:|---:|---:|
| Exact match | 0.280 | 0.564 | +0.284 |
| Relaxed accuracy | 0.324 | 0.598 | +0.274 |
| Yes/no accuracy | 0.583 | 0.833 | +0.250 |

## By Question Type

| Question type | Rows | Base exact | SFT exact | Delta exact | Base relaxed | SFT relaxed | Delta relaxed |
|---|---:|---:|---:|---:|---:|---:|---:|
| view | 62 | 0.3065 | 1.0000 | +0.6935 | 0.3387 | 1.0000 | +0.6613 |
| presence | 139 | 0.6978 | 0.8345 | +0.1367 | 0.6978 | 0.8345 | +0.1367 |
| location | 67 | 0.0746 | 0.2388 | +0.1642 | 0.1045 | 0.2687 | +0.1642 |
| level | 72 | 0.0000 | 0.4167 | +0.4167 | 0.0139 | 0.4583 | +0.4444 |
| abnormality | 121 | 0.1570 | 0.4298 | +0.2728 | 0.2975 | 0.5207 | +0.2232 |
| type | 39 | 0.0000 | 0.1538 | +0.1538 | 0.0000 | 0.1795 | +0.1795 |

## Initial Interpretation

The 15k LoRA SFT run improves every reported metric on the same 500 held-out evaluation set. The largest gains are in `view`, `level`, and `abnormality`; `location` and `type` remain the hardest categories.

The first inspected examples show concise outputs that match the VQA label style. Remaining errors include laterality/location confusion, severity confusion, and incomplete abnormality lists.

## Next Step

Run structured badcase and hallucination analysis on the 500 SFT outputs and compare selected cases with base outputs.

