# PRD — c5_LLN_AG_extreme_dl

## Product name
c5_LLN_AG_extreme_dl — Sequence-First Extreme-Outcome Deep Learning System

## Purpose
Build a new sibling project that predicts the next event's Top-20 QV values while explicitly optimizing for extreme miss-count outcomes rather than standard average-case ranking alone.

This revised PRD explicitly adds a **FANN-focused experiment track** so that feedforward artificial neural networks are treated as a first-class modeling family rather than only as an implicit MLP baseline.

## Problem statement
The current `c5_LLN_AG` project is a strong benchmark and signal factory, but its neural test was limited to a compact tabular `sklearn` MLP that did not fully represent the temporal, set-level, and cross-QV structure available in `c5_Matrix_binary.csv`.

The current project also appears to rely heavily on anti-model and hardness-derived artifacts that must be revalidated under strict walk-forward generation. That means the next stage should not merely add another model. It should establish a leakage-free deep-learning research track that can answer whether feedforward neural networks and sequence models can improve both ranking quality and extreme-outcome behavior.

## Primary objective
Produce a 39-logit next-event ranking system whose Top-20 list improves on the corrected leakage-free benchmark while also increasing the share of outcomes in the preferred extreme bands:

- favorable: `0–1 wrong`
- unfavorable middle to suppress: `2–3 wrong`
- optional second favorable band: `4–5 wrong` when deliberate anti-consensus behavior is desired

## Secondary objective
Determine whether **feedforward artificial neural networks (FANNs)** can provide value in one or more of the following roles:

1. **standalone predictor** on rolling event windows
2. **feature-interaction learner** on current engineered signals
3. **nonlinear fusion model** combining current-project and sequence-model outputs
4. **extreme-bias controller** through specialized objectives or calibration layers

## Core design principles

1. Sequence-first, not row-first.
2. Multi-label event prediction, not isolated per-QV classification alone.
3. Extreme-aware optimization, not only post-hoc amplification.
4. Strict walk-forward artifact generation with no future-informed hardness or anti-model statistics.
5. Explicit FANN track plus sequence-model track.
6. Compatibility with the current project for fusion, ablation, and benchmarking.
7. Openness to unconventional transforms, provided they survive leakage-free evaluation.

## In-scope data

Primary:
- `data/raw/c5_Matrix_binary.csv`

Secondary:
- `data/raw/c5_date.csv`
- selected engineered signals exported from `c5_LLN_AG`
- leakage-free versions of hardness, CF, skip, zone, and anti-model descriptors when available historically at the prediction step

## Out-of-scope data

- any feature or artifact computed once on the full dataset and then reused inside a walk-forward holdout loop
- any representation that assumes raw slot order in `QS_1..QS_5` is intrinsically meaningful unless explicitly justified and tested

## Model families in scope

### Family A — Feedforward ANN / FANN track
This is now a required, first-class experiment family.

Subtypes:
- shallow dense MLP baseline
- deeper dense FANN with residual blocks
- wide dense FANN with feature crosses via learned interactions
- gated dense FANN for heterogeneous side features
- tail fusion FANN for logit and score blending

### Family B — Sequence-model track
- TCN
- Transformer encoder
- optional Set-Transformer hybrid for unordered event-set handling
- optional temporal convolution plus dense fusion hybrid

### Family C — Hybrid fusion track
- best FANN branch plus best sequence branch
- best neural branch plus current-project signals
- optional anti-model-aware combiner with careful leakage controls

## Why the FANN track matters
The prior neural baseline does not close the question because it was too narrow in formulation. The revised project will test whether FANNs can exploit:

- rolling binary event windows flattened across time
- nonlinear interactions among recent QV activations
- interaction between raw event history and engineered skip/hardness/CF features
- post-logit fusion among disagreeing model families
- extreme-band preference through custom objectives and calibration

The project must treat FANNs as more than a checkbox baseline. They are a serious candidate for both standalone prediction and late-stage nonlinear combination.

## Inputs
For each prediction date, construct a backward-only window of prior events.

### Base tensor
- shape `[window_length, 39]` from `QV_1..QV_39`

### Flattened FANN input variants
- flattened recent window: `[window_length * 39]`
- flattened window plus summary statistics
- flattened window plus engineered current-project features
- multi-horizon concatenations such as short, medium, and long windows

### Optional auxiliary channels
- skip trajectories
- CF trajectories
- leakage-free hardness descriptors
- zone / cluster metadata
- calendar-gap features
- prior model logits or ranks from the benchmark project

## Outputs

Primary output:
- 39 logits for next-event inclusion ranking

Derived outputs:
- Top-20 ranked QV list
- Top-10 ranked QV list
- auxiliary extreme-band score
- optional anti-consensus score
- optional fused score with current project

## Success metrics

Primary:
- improve corrected leakage-free Top-20 hit rate over the benchmark

Secondary:
- improve the percentage of holdout events in preferred extreme bands
- reduce the percentage of holdout events with miss counts `2` and `3`
- maintain or improve hardest-QV capture
- demonstrate whether a FANN family member contributes standalone or fusion lift

Tertiary:
- stability across contiguous holdout segments
- calibration of ranking boundary around positions 15–25
- ablation clarity regarding which features help or hurt extreme outcomes

## Non-goals

- replacing the current project immediately
- declaring victory from leaky artifacts
- using deep learning only for branding without architectural justification
- assuming sequence models are always superior to FANNs
- assuming conventional class balance norms must be preserved if an alternative objective improves holdout performance

## Required evaluation rules

1. Walk-forward only.
2. Any hardness, cluster, anti-model, or auxiliary artifact must be regenerated from the historical slice only.
3. Any fusion with current-project artifacts must use values available at that prediction step only.
4. Report both standard hit metrics and extreme-band metrics.
5. Report FANN results separately from sequence-model results.
6. Report whether FANNs help more as standalone models or as fusion models.
7. Preserve exact reproducibility of each walk-forward fold.

## Minimum viable experiments

### Experiment A — FANN baseline
Shallow feedforward ANN on flattened rolling windows from raw binary event history.

### Experiment B — Deep FANN
Deeper feedforward ANN with residual dense blocks on flattened rolling windows.

### Experiment C — FANN plus side features
Feedforward ANN on flattened rolling windows plus selected engineered features from the current project.

### Experiment D — Wide-and-deep or gated FANN
A feedforward architecture designed to combine raw history with heterogeneous engineered features.

### Experiment E — TCN baseline
TCN on raw binary event history.

### Experiment F — Transformer baseline
Transformer encoder on raw binary event history.

### Experiment G — Tail fusion FANN
Dense ANN combining:
- current-project logits or ranks
- best FANN logits
- best sequence-model logits
- leakage-free auxiliary scores

### Experiment H — Extreme-aware calibration head
A lightweight feedforward head trained to re-rank boundary cases around the Top-20 cut line with explicit suppression of `2–3 wrong` behavior.

## Training objectives

Primary losses:
- weighted BCE for multi-label next-event prediction
- pairwise or listwise ranking loss for Top-k ordering

Auxiliary losses:
- extreme-band classification head
- optional boundary-ranking loss focused on positions near the Top-20 cut

Optional penalties and controls:
- cardinality regularization around the known event structure
- disagreement encouragement between selected branches when anti-consensus is desirable
- calibration loss for boundary stability

## Required ablations

1. FANN with raw history only
2. FANN with raw history plus engineered side features
3. FANN with and without extreme-aware auxiliary loss
4. FANN standalone versus FANN used only as fusion combiner
5. FANN versus TCN versus Transformer under identical folds
6. FANN using short, medium, and long windows
7. FANN with and without benchmark-project logits as features

## Deliverables

- `project_concept.md`
- `prd.md`
- data module and tensor builder
- FANN experiment module
- sequence-model experiment module
- walk-forward training harness
- evaluation report with leakage-free comparisons
- fusion report against `c5_LLN_AG`
- ablation report focused on FANN roles and value

## Release decision rule
The new project becomes a production candidate only if it beats the corrected benchmark on at least one of these without unacceptable collapse on the others:

- Top-20 hit rate
- preferred extreme-band frequency
- suppression of `2–3 wrong`
- hardest-QV capture

A FANN family member counts as a success if it provides any of the following under leakage-free evaluation:

- best standalone neural performance
- best fusion performance
- strongest suppression of the middle-error band
- best controllability of extreme outcomes

## Initial implementation order

1. Build corrected walk-forward harness.
2. Build rolling-window tensor and flattened-window builders.
3. Implement shallow FANN baseline.
4. Implement deeper residual FANN.
5. Add engineered side-feature FANN.
6. Implement TCN.
7. Implement Transformer encoder.
8. Implement tail fusion FANN.
9. Run ablations and leakage-free comparisons.
10. Decide whether the project should remain sibling-only or begin selective back-porting into `c5_LLN_AG`.
