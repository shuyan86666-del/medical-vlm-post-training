# Targeted Enhancement Plan

## Why This Stage Exists

The MVP already proves that Qwen2.5-VL-3B LoRA SFT can adapt to Medical-CXR-VQA:

- Exact match: `0.280 -> 0.564`
- Relaxed accuracy: `0.324 -> 0.598`
- Yes/no accuracy: `0.583 -> 0.833`

The next stage should not be a blind hyperparameter sweep. It should optimize for a concrete clinical-AI user scenario and a measurable failure mode.

## Target Users

Primary users:

- Radiology residents.
- Clinical residents who need to review chest X-ray findings quickly.
- Medical AI annotation analysts who curate VQA labels and model badcases.

Non-goal:

- Fully autonomous diagnosis.
- Replacing radiologists.
- Producing final clinical reports without human review.

## Trigger Timing

Likely usage moments:

- Morning batch review of inpatient chest X-rays.
- First-pass triage and archive tagging.
- Teaching/learning mode for residents: ask structured VQA questions about location, severity, view, and presence.
- Annotation QA: quickly compare model answer against expected label and identify inconsistent cases.

## Existing Pain Points

1. Junior clinicians are slow and uncertain when localizing findings such as pleural effusion, pneumonia, atelectasis, or pneumothorax.
2. General VLMs can produce fluent but unsupported findings, especially in medical images.
3. Manual VQA annotation and badcase review are expensive.
4. Aggregate accuracy hides clinically important errors: laterality flips, false positive disease presence, wrong severity, and incomplete multi-label findings.

## Product-Oriented Metrics

The next stage should report both model metrics and user-facing metrics.

Model metrics:

- Overall relaxed accuracy.
- `location` relaxed accuracy.
- `type` relaxed accuracy.
- `level` relaxed accuracy.
- Negative presence false positive rate.
- SFT regression count: base right, SFT wrong.
- Unsupported finding count.
- Location mismatch count.

User-facing metrics:

- Median generation latency per image-question pair.
- Manual review time for 30-50 sampled cases.
- Percentage of model answers that are concise label-style answers.
- Badcase review yield: number of actionable badcases found per 100 outputs.

Do not claim `5 min -> 10 s` unless measured. Instead, run a small timing protocol:

1. Select 30 eval cases across `location`, `type`, `level`, and `presence`.
2. Ask a human reviewer to answer or verify without the model.
3. Ask the same reviewer to verify with model output.
4. Report median time and qualitative workload reduction.

## Current Weak Spots

From the 500 held-out eval:

| Type | Base relaxed | SFT relaxed | Remaining issue |
|---|---:|---:|---|
| location | 0.1045 | 0.2687 | laterality and anatomical region mismatch |
| type | 0.0000 | 0.1795 | fine-grained attribute wording |
| level | 0.0139 | 0.4583 | severity labels such as slight/mild/minimal/small/moderate |
| abnormality | 0.2975 | 0.5207 | missing findings and unsupported findings |

Badcase flags after SFT:

- `missing_reference_finding`: 67
- `unsupported_finding`: 61
- `location_mismatch`: 49
- `severity_level_mismatch`: 39
- `finding_type_mismatch`: 32
- `false_positive_yes_no`: 20

## Recommended Direction

Primary direction:

**Location/Type/Level targeted enhancement with hallucination-aware guardrails.**

Why:

- It maps directly to the user pain point: junior clinicians need help with finding location, severity, and type.
- It addresses the strongest remaining model weakness.
- It gives a clearer project story than simply increasing epochs.
- It can produce quantifiable deltas on the same 500 held-out eval.

## Proposed Experiment

### Experiment A: Targeted Hard 5k Continued SFT

Build a 5k subset from the 15k train set:

- 1,500 `location`
- 1,250 `level`
- 1,000 `type`
- 750 `abnormality`
- 500 negative `presence`

Train from the 15k LoRA adapter for one short continued SFT run:

- lower learning rate: `2e-5`
- epoch: `1`
- LoRA adapter: initialize from `experiments/qwen25vl_3b_lora_sft_15k`
- output: `experiments/qwen25vl_3b_lora_sft_targeted_5k`

Evaluation:

- Same 500 held-out eval.
- Compare against base and 15k SFT.
- Gate: targeted run is accepted only if:
  - `location` relaxed accuracy improves.
  - `type` relaxed accuracy improves or does not regress.
  - overall relaxed accuracy does not drop by more than 0.02.
  - false positive presence flags do not increase materially.

### Experiment B: Balanced 15k From Base

If continued SFT causes regression, train a new LoRA adapter from base on a balanced 15k-v2 subset:

- upsample `location`, `type`, `level`;
- keep enough `presence` and `view` samples to preserve yes/no and view performance;
- evaluate on the same 500 held-out set.

This is more expensive and should be run only after Experiment A.

## Interpretation Rules

The targeted run is not automatically better if only overall accuracy increases. It should be judged by clinical utility:

- fewer laterality flips;
- fewer false positive findings;
- better severity answers;
- less verbose, more label-style answers;
- no meaningful regression in `presence` yes/no safety.

## External Alignment

This user scenario aligns with radiology AI workflow thinking:

- AI is useful when integrated into clinical workflow and use cases, not as isolated demos.
- Chest imaging AI is often positioned around triage, prioritization, workflow automation, and education.
- Large multimodal models in health need governance against unsafe hallucination and overconfident unsupported outputs.

