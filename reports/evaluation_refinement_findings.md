# Evaluation Refinement Findings

## User-Case Verdict

The refined evaluation supports a narrower and stronger project positioning:

- Radiology resident training: supported for `view` and `presence` VQA practice.
- Medical AI annotation QA: strongly supported for response-style control, badcase mining, false-positive / false-negative review, and label-consistency analysis.
- Clinical location / severity assistant: not supported as a core claim in the current stage.

## Response Style

| Run | Mean words | P90 words | Concise label rate | Verbose rate | >12 words |
|---|---:|---:|---:|---:|---:|
| base | 3.746 | 9.0 | 0.816 | 0.126 | 0.056 |
| sft15k | 1.362 | 2.0 | 1.000 | 0.000 | 0.000 |
| replay6k | 1.356 | 2.0 | 1.000 | 0.000 | 0.000 |

The strongest response-style issue in the base model is concentrated in `abnormality` questions:

- base `abnormality` verbose rate: 0.438
- base `type` verbose rate: 0.1282
- SFT/replay verbose rate: 0.0 across all question types

This is a strong result for the claim that domain SFT converts a general VLM from long, radiology-like prose into concise VQA label outputs.

## Medical-Normalized Metrics

| Run | Exact | Relaxed | Medical normalized | Yes/No |
|---|---:|---:|---:|---:|
| 15k SFT | 0.564 | 0.598 | 0.636 | 0.8333 |
| replay6k | 0.576 | 0.604 | 0.650 | 0.8421 |

Replay6k remains slightly better under medical-normalized metrics.

## Question-Type Interpretation

| Type | 15k normalized | Replay6k normalized | Interpretation |
|---|---:|---:|---|
| view | 1.0000 | 1.0000 | strong and stable |
| presence | 0.8345 | 0.8633 | strong; best user-facing claim |
| location | 0.4478 | 0.5224 | improved, but normalization may over-credit |
| level | 0.5278 | 0.5139 | acceptable for analysis, not a product claim |
| abnormality | 0.5372 | 0.5289 | moderate; replay slightly trades off recall |
| type | 0.1795 | 0.1795 | weak; should not be emphasized |

## Important Caveat On Location

Raw `location` relaxed accuracy is low:

- 15k: 0.2687
- replay6k: 0.2985

Medical-normalized `location` rises:

- 15k: 0.4478
- replay6k: 0.5224

This means strict string matching underestimates some cases, such as:

- `left lung base area` vs `left lower lobe area`
- `left hemithorax area` vs `left area`
- `right side` vs `right rib area`

However, the current normalization is deliberately lightweight and can over-credit genuine anatomical mismatches, for example:

- `right upper quadrant of the abdomen area` vs `right lung area`
- `retrosternal space area` vs `right lung base area`
- `left humeral head area` vs `left rib area`

Therefore, the real location capability is likely between raw relaxed accuracy and medical-normalized accuracy. It should not be promoted as a solved clinical localization feature.

## Badcase Patterns

Useful improvements:

- Base often outputs long unsupported prose; replay6k outputs the target label, e.g. `pneumothorax`.
- View QA is highly stable after SFT/replay.
- Presence QA improves and includes false-positive correction examples, e.g. base says `Yes`, replay says `no`.
- Some left/right mistakes are corrected by replay6k.

Remaining risks:

- False negatives remain: positive pneumothorax, edema, pleural effusion, fracture, and lymphadenopathy can still be answered as `no`.
- False positives remain: negative abnormality or device-presence questions can still be answered as `yes`.
- Fine-grained location still has left/right and anatomical-region errors.
- `type` remains weak and should not be a headline claim.

## Recommended Project Positioning

Recommended final user case:

> This project targets radiology-resident VQA training and medical AI annotation QA. It uses Qwen2.5-VL LoRA SFT to make chest X-ray VQA outputs concise, label-style, and easier to evaluate, while adding structured badcase and hallucination analysis for false positives, false negatives, location mismatches, and label inconsistency.

Avoid claiming:

- clinical diagnostic readiness
- reliable location grounding
- reliable severity grading
- reliable fine-grained type classification

## Next Technical Step

Do not continue broad training immediately. The next best engineering step is to refine the evaluator:

1. Split location metrics into laterality accuracy and region accuracy.
2. Make the location ontology stricter so abdomen/rib/humerus/lung mismatches are not over-credited.
3. Add presence confusion matrix: positive recall, negative specificity, false-positive rate, false-negative rate.
4. Add abnormality multi-label precision/recall/F1 as a core annotation-QA metric.

Only after this should a new training run be considered.
