# Architecture — c5_LLN_AG_extreme_dl

Version: 1.0
Date: 2026-03-12
Status: Draft — pending review before epic/story generation
PRD source: `_bmad-output/planning-artifacts/c5_LLN_AG_extreme_dl_prd_rev.md`

---

## 1. System overview

`c5_LLN_AG_extreme_dl` is a Python-based deep-learning research system that predicts the next event's binary outcome across 39 QV slots from backward-only windows of historical events.

The system produces 39 logits per prediction step, ranks them into a Top-20 selection, and evaluates both standard hit-rate metrics and extreme miss-count band distributions. The primary optimization target is to maximize the share of outcomes in the `0–1 wrong` band (and optionally the `4–5 wrong` anti-consensus band) while suppressing the undesirable `2–3 wrong` middle band.

Three model families operate within a single walk-forward evaluation harness:

- **Family A — FANN track**: feedforward artificial neural networks on flattened event windows
- **Family B — Sequence track**: temporal convolutional networks (TCN) and Transformer encoders on ordered event windows
- **Family C — Fusion track**: nonlinear late-fusion of logits and engineered signals from Families A, B, and the sibling project

All artifacts, features, and model states are generated strictly from data available at the prediction step. No future information is permitted at any stage.

---

## 2. Data architecture

### 2.1 Sole required v1 dataset

```
data/raw/c5_Matrix_binary.csv
```

- 11,731 events (1992-02-04 to 2026-03-10)
- 45 columns: `date`, `QS_1..QS_5` (drawn values), `QV_1..QV_39` (binary indicators)
- Each event has exactly 5 of 39 QVs set to 1
- `QS_1..QS_5` are unordered set members, not positional features

### 2.2 Data loading module

`src/data/loader.py` — single point of entry for all dataset access.

Responsibilities:
- Parse `date` column to `datetime`
- Validate the 5-of-39 constraint on every row
- Expose `QV_1..QV_39` as the primary binary matrix (shape `[N, 39]`, dtype `int8`)
- Expose `QS_1..QS_5` separately (used only for derived set-level metadata, not as model input)
- Provide chronological indexing: every access is by event index in date-sorted order
- No shuffling. Ever.

### 2.3 Window builder

`src/data/windows.py` — constructs backward-only event windows for model input.

Given a prediction index `t` and a window length `W`, the window is `events[t-W : t]` (the `W` events immediately preceding event `t`). Event `t` is the prediction target and is never included in the input.

Output formats:
- **Sequence tensor**: shape `[W, 39]`, dtype `float32` — for sequence models
- **Flattened tensor**: shape `[W * 39]`, dtype `float32` — for FANN models
- **Multi-horizon tensor**: concatenation of flattened windows at multiple lengths (e.g., short=16, medium=32, long=64) — for multi-scale FANN variants

Configurable window lengths: `[16, 32, 64, 128]`

Default for v1 baseline experiments: `W=32`

### 2.4 Target construction

For event `t`, the target is the 39-dimensional binary vector `QV_1..QV_39` from event `t`.

This is a multi-label target (exactly 5 positives per event). It is used both as:
- BCE target for multi-label classification losses
- ground truth for Top-k ranking evaluation

### 2.5 Optional auxiliary features (v1.1+, not required for v1 baseline)

Engineered side features from the sibling project `c5_LLN_AG` are out of scope for v1 baseline experiments. They become available in later epics for:
- FANN + side-feature experiments (PRD Experiment C/D)
- Fusion experiments (PRD Experiment G)

When introduced, all auxiliary features must be regenerated from the historical slice at each walk-forward step. They are never loaded from a static global file.

### 2.6 Dataset splitting strategy

**Walk-forward expanding window** — the only valid evaluation protocol.

```
Event index:  0 .......... t_min ........ t .... t+1 ........ N-1
              [--- training window ---]  [pred]
```

Parameters:
- `min_train_events`: minimum number of events before the first prediction (default: 2000)
- `step_size`: number of events predicted per walk-forward step before optional retrain (default: 1, with batch accumulation for efficiency)
- `retrain_interval`: retrain model every N prediction steps (default: 25, matching sibling project pattern)
- `holdout_size`: total number of events in the holdout evaluation region (default: 500)

The holdout region is always the most recent `holdout_size` events. Training uses all events before the holdout region, expanding forward as the walk-forward window advances.

No random splits. No k-fold CV on temporal data. No stratified sampling across time boundaries.

---

## 3. Model architecture

### 3.1 Common model interface

Every model family implements a shared Python protocol:

```python
class PredictionModel(Protocol):
    def fit(self, X: Tensor, y: Tensor, config: ModelConfig) -> None: ...
    def predict_logits(self, X: Tensor) -> Tensor: ...  # shape [batch, 39]
    def state_dict(self) -> dict: ...
    def load_state_dict(self, state: dict) -> None: ...
```

All models output 39 raw logits. Ranking and threshold decisions happen downstream in the evaluation layer.

### 3.2 Family A — FANN track

All FANN models are PyTorch `nn.Module` subclasses in `src/models/fann/`.

#### A1: Shallow FANN baseline (`src/models/fann/shallow.py`)

- Input: flattened `[W * 39]`
- Architecture: `Linear → ReLU → Dropout → Linear → ReLU → Dropout → Linear(39)`
- Hidden sizes: `[512, 256]`
- Dropout: `0.3`
- PRD experiment: **Experiment A**

#### A2: Deep residual FANN (`src/models/fann/deep_residual.py`)

- Input: flattened `[W * 39]`
- Architecture: input projection → N residual blocks → output head
- Residual block: `Linear → LayerNorm → ReLU → Dropout → Linear → residual add`
- Depth: 4–6 blocks (configurable)
- Hidden size: `384`
- PRD experiment: **Experiment B**

#### A3: Engineered-feature FANN (`src/models/fann/side_feature.py`)

- Input: flattened window `[W * 39]` concatenated with side-feature vector `[F]`
- Architecture: same as A2 but input dimension is `W * 39 + F`
- Side features joined at input, not mid-network
- PRD experiment: **Experiment C**
- Deferred to epic after auxiliary feature pipeline exists

#### A4: Wide-and-deep gated FANN (`src/models/fann/gated.py`)

- Wide path: raw flattened window through a linear layer
- Deep path: flattened window through residual blocks
- Gate: sigmoid gate over side-feature vector controls blending of wide and deep
- PRD experiment: **Experiment D**
- Deferred to epic after auxiliary feature pipeline exists

#### A5: Tail fusion FANN (`src/models/fann/fusion.py`)

- Input: concatenation of logit vectors from Family A best, Family B best, and optional engineered signals
- Architecture: `Linear → ReLU → Linear → ReLU → Linear(39)`
- Small capacity by design (fusion, not representation learning)
- PRD experiment: **Experiment G**

### 3.3 Family B — Sequence track

All sequence models are PyTorch `nn.Module` subclasses in `src/models/sequence/`.

#### B1: TCN (`src/models/sequence/tcn.py`)

- Input: `[batch, W, 39]`
- Architecture: stack of dilated causal 1D convolution blocks
- Dilation pattern: `[1, 2, 4, 8, 16]` (receptive field covers window length)
- Channel sizes: `[64, 64, 64, 64, 64]`
- Kernel size: 3
- Output: final time step features → `Linear(39)` head
- PRD experiment: **Experiment E**

#### B2: Transformer encoder (`src/models/sequence/transformer.py`)

- Input: `[batch, W, 39]` with learned positional encoding
- Architecture: standard Transformer encoder (no decoder)
- Layers: 4
- Heads: 4
- Model dim: 64
- Feedforward dim: 256
- Output: CLS token or mean-pool → `Linear(39)` head
- Causal attention mask: applied to prevent attending to future positions within the window (the window itself is already backward-only, but internal causal masking is used for consistency)
- PRD experiment: **Experiment F**

### 3.4 Family C — Fusion track

Implemented via A5 (`src/models/fann/fusion.py`).

The fusion model is a FANN by architecture. It is separated into Family C conceptually because its inputs are logits from other models rather than raw event data.

Fusion input assembly happens in `src/training/fusion_trainer.py`, which:
1. Loads pretrained Family A and Family B models
2. Generates logit predictions for each walk-forward step
3. Concatenates logit vectors as input to the fusion FANN
4. Trains the fusion model on the concatenated logit features

### 3.5 Extreme-aware calibration head (PRD Experiment H)

`src/models/calibration/extreme_head.py`

- Input: 39 logits from any upstream model
- Architecture: `Linear(39, 64) → ReLU → Linear(64, 39)` plus `Linear(64, 3)` for band classification
- The 3-class head predicts `{0–1 wrong, 2–3 wrong, 4–5 wrong}` band probability
- The 39-logit head re-ranks boundary cases near the Top-20 cut
- Lightweight — trained with frozen upstream model

---

## 4. Training architecture

### 4.1 Framework

**PyTorch** (>=2.1) with vanilla training loops. No PyTorch Lightning — the training logic is straightforward enough that the abstraction overhead is not justified.

### 4.2 Training loop

`src/training/trainer.py` — the single training entry point.

```
for each walk-forward step:
    1. Slice training data: events[0 : t]
    2. Build windows from training slice
    3. Create DataLoader (batch_size, no shuffle — chronological mini-batches)
    4. Train for N epochs with early stopping on validation loss
    5. Save checkpoint to artifacts/checkpoints/
    6. Predict logits for event t
    7. Record predictions and ground truth
    8. Advance t by step_size
    9. If retrain_interval reached, go to step 1; else go to step 6
```

Validation split for early stopping: the last 10% of the current training window (chronological, not random).

### 4.3 Loss functions

`src/training/losses.py`

#### Primary: Weighted binary cross-entropy

```python
loss = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
```

`pos_weight` accounts for the 5/39 class imbalance (default: `34/5 = 6.8`).

#### Auxiliary: Pairwise ranking loss

Encourages correct ordering between positive and negative QVs:

```python
# For each positive QV i and negative QV j:
ranking_loss = max(0, margin - (logit_i - logit_j))
```

#### Auxiliary: Extreme-band classification loss

Cross-entropy on the 3-class band prediction from the calibration head.

#### Combined loss

```python
total_loss = w_bce * bce_loss + w_rank * ranking_loss + w_extreme * extreme_loss
```

Default weights: `w_bce=1.0, w_rank=0.3, w_extreme=0.2`

Extreme loss is applied only when the calibration head is active (Experiment H and fusion experiments).

### 4.4 Optimizer and schedule

- Optimizer: AdamW (`lr=1e-3, weight_decay=1e-4`)
- Schedule: cosine annealing per walk-forward training cycle
- Gradient clipping: `max_norm=1.0`
- Early stopping patience: 10 epochs
- Max epochs per walk-forward step: 100

### 4.5 Reproducibility controls

`src/utils/reproducibility.py`

- Global random seed: `42` (configurable per experiment)
- `torch.manual_seed`, `numpy.random.seed`, `random.seed` set at startup
- `torch.use_deterministic_algorithms(True)` with `CUBLAS_WORKSPACE_CONFIG=:4096:8`
- DataLoader `worker_init_fn` seeds each worker deterministically
- All walk-forward fold boundaries are deterministic from dataset length and config parameters
- No data augmentation or stochastic preprocessing

---

## 5. Evaluation architecture

### 5.1 Evaluation module

`src/evaluation/metrics.py` — all metrics computed from (logits, ground_truth) pairs.

### 5.2 Primary metrics

#### Top-k hit rate

For a prediction of Top-k QVs and actual 5 active QVs:
```
hit_count = |predicted_top_k ∩ actual_active|
hit_rate = hit_count / 5
```

Computed for k = 10, 15, 20.

#### Miss count distribution

```
miss_count = 5 - hit_count   (range: 0 to 5)
```

#### Extreme-band metrics

```
band_0_1 = fraction of events with miss_count in {0, 1}
band_2_3 = fraction of events with miss_count in {2, 3}
band_4_5 = fraction of events with miss_count in {4, 5}
```

Primary targets:
- **Maximize** `band_0_1`
- **Minimize** `band_2_3`
- **Monitor** `band_4_5` (favorable when anti-consensus behavior is desired)

#### Composite extreme score

```
extreme_score = band_0_1 + band_4_5 - band_2_3
```

This is the single number that captures the extreme-band preference. Higher is better.

### 5.3 Secondary metrics

- **Hardest-QV capture**: hit rate on the 10 QVs with highest historical miss rate (computed from training data only)
- **Boundary calibration**: rank distribution of actual positives around positions 15–25
- **Stability**: standard deviation of hit rate across contiguous 50-event segments within the holdout
- **Per-model-family comparison**: every metric reported separately for FANN, sequence, and fusion families

### 5.4 Evaluation reports

`src/evaluation/reporter.py` — generates structured evaluation output.

Per experiment run, the reporter produces:
- `artifacts/reports/{experiment_id}/metrics.json` — all computed metrics
- `artifacts/reports/{experiment_id}/predictions.parquet` — per-event logits and rankings
- `artifacts/reports/{experiment_id}/band_distribution.json` — miss-count histogram
- `artifacts/reports/{experiment_id}/summary.txt` — human-readable comparison table

### 5.5 Ablation comparison

`src/evaluation/ablation.py` — compares metrics across experiment runs.

Input: list of experiment IDs to compare.
Output: side-by-side metric table with statistical significance indicators (bootstrap confidence intervals on hit rate and extreme-band metrics).

---

## 6. Configuration architecture

### 6.1 Config format

YAML files in `configs/`, loaded via `yaml.safe_load()` and validated by Python dataclasses.

This matches the sibling project pattern (plain YAML + dict-based loading) while adding type safety via dataclass validation at load time.

### 6.2 Config hierarchy

```
configs/
├── data/
│   └── default.yaml          # window lengths, min_train_events, holdout_size
├── model/
│   ├── fann_shallow.yaml      # A1 architecture and hyperparameters
│   ├── fann_deep_residual.yaml # A2
│   ├── fann_side_feature.yaml  # A3
│   ├── fann_gated.yaml         # A4
│   ├── fann_fusion.yaml        # A5 / fusion
│   ├── tcn.yaml                # B1
│   └── transformer.yaml        # B2
├── train/
│   └── default.yaml           # optimizer, scheduler, loss weights, early stopping
└── experiment/
    ├── exp_a_fann_baseline.yaml
    ├── exp_b_deep_fann.yaml
    ├── exp_c_fann_side.yaml
    ├── exp_d_fann_gated.yaml
    ├── exp_e_tcn.yaml
    ├── exp_f_transformer.yaml
    ├── exp_g_fusion.yaml
    └── exp_h_extreme_head.yaml
```

### 6.3 Experiment config structure

Each experiment config composes references to data, model, and train configs:

```yaml
# configs/experiment/exp_a_fann_baseline.yaml
experiment_id: exp_a_fann_baseline
description: "Shallow FANN on flattened rolling windows (PRD Experiment A)"
seed: 42

data:
  config: data/default.yaml
  window_length: 32

model:
  config: model/fann_shallow.yaml

train:
  config: train/default.yaml
  max_epochs: 100
  early_stopping_patience: 10
```

### 6.4 Config dataclasses

`src/utils/config.py` — dataclass definitions for type-checked config loading:

```python
@dataclass
class DataConfig:
    window_lengths: list[int]
    min_train_events: int
    holdout_size: int
    retrain_interval: int
    step_size: int

@dataclass
class ModelConfig:
    family: str           # "fann" | "sequence" | "fusion" | "calibration"
    variant: str          # "shallow" | "deep_residual" | "tcn" | "transformer" | ...
    hidden_sizes: list[int]
    dropout: float
    # ... variant-specific fields

@dataclass
class TrainConfig:
    optimizer: str
    lr: float
    weight_decay: float
    max_epochs: int
    early_stopping_patience: int
    loss_weights: dict[str, float]
    gradient_clip_norm: float

@dataclass
class ExperimentConfig:
    experiment_id: str
    description: str
    seed: int
    data: DataConfig
    model: ModelConfig
    train: TrainConfig
```

---

## 7. Experiment tracking and artifact storage

### 7.1 Artifact directory structure

```
artifacts/                         # GITIGNORED — all run outputs
├── checkpoints/
│   └── {experiment_id}/
│       └── fold_{t}/model.pt     # per walk-forward step checkpoint
├── logs/
│   └── {experiment_id}/
│       └── train.log             # training progress log
├── reports/
│   └── {experiment_id}/
│       ├── metrics.json
│       ├── predictions.parquet
│       ├── band_distribution.json
│       └── summary.txt
└── predictions/
    └── {experiment_id}/
        └── holdout_predictions.parquet
```

### 7.2 Run manifest

`artifacts/run_manifest.json` — append-only log of all completed experiment runs.

Each entry records:
```json
{
    "experiment_id": "exp_a_fann_baseline",
    "run_timestamp": "2026-03-12T18:00:00Z",
    "config_snapshot": { ... },
    "seed": 42,
    "git_sha": "abc1234",
    "metrics_path": "artifacts/reports/exp_a_fann_baseline/metrics.json",
    "status": "completed"
}
```

### 7.3 Reproducibility contract

Any experiment can be exactly reproduced by:
1. Checking out the recorded `git_sha`
2. Running with the recorded `config_snapshot`
3. Using the recorded `seed`

The system verifies at startup that `data/raw/c5_Matrix_binary.csv` has not changed (SHA-256 hash check against a stored reference).

---

## 8. Package structure

```
c5_LLN_AG_extreme_dl/
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py              # Dataset loading and validation
│   │   └── windows.py             # Window construction (sequence + flattened)
│   ├── models/
│   │   ├── __init__.py
│   │   ├── protocol.py            # PredictionModel protocol definition
│   │   ├── fann/
│   │   │   ├── __init__.py
│   │   │   ├── shallow.py         # A1: Shallow FANN baseline
│   │   │   ├── deep_residual.py   # A2: Deep residual FANN
│   │   │   ├── side_feature.py    # A3: FANN + side features
│   │   │   ├── gated.py           # A4: Wide-and-deep gated FANN
│   │   │   └── fusion.py          # A5/C: Tail fusion FANN
│   │   ├── sequence/
│   │   │   ├── __init__.py
│   │   │   ├── tcn.py             # B1: Temporal convolutional network
│   │   │   └── transformer.py     # B2: Transformer encoder
│   │   └── calibration/
│   │       ├── __init__.py
│   │       └── extreme_head.py    # Experiment H: Extreme-aware re-ranker
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py             # Walk-forward training loop
│   │   ├── losses.py              # Loss function definitions
│   │   └── fusion_trainer.py      # Fusion-specific training (logit assembly)
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py             # Hit rate, miss count, extreme bands
│   │   ├── reporter.py            # Report generation
│   │   └── ablation.py            # Cross-experiment comparison
│   └── utils/
│       ├── __init__.py
│       ├── config.py              # Config dataclasses and loading
│       └── reproducibility.py     # Seed management and determinism
├── configs/
│   ├── data/
│   │   └── default.yaml
│   ├── model/
│   │   ├── fann_shallow.yaml
│   │   ├── fann_deep_residual.yaml
│   │   ├── fann_side_feature.yaml
│   │   ├── fann_gated.yaml
│   │   ├── fann_fusion.yaml
│   │   ├── tcn.yaml
│   │   └── transformer.yaml
│   ├── train/
│   │   └── default.yaml
│   └── experiment/
│       ├── exp_a_fann_baseline.yaml
│       ├── exp_b_deep_fann.yaml
│       ├── exp_c_fann_side.yaml
│       ├── exp_d_fann_gated.yaml
│       ├── exp_e_tcn.yaml
│       ├── exp_f_transformer.yaml
│       ├── exp_g_fusion.yaml
│       └── exp_h_extreme_head.yaml
├── scripts/
│   ├── run_experiment.py          # CLI entry: run any experiment by config
│   ├── compare_experiments.py     # CLI entry: ablation comparison
│   └── export_predictions.py      # Export final predictions
├── tests/
│   ├── unit/
│   │   ├── test_loader.py
│   │   ├── test_windows.py
│   │   ├── test_metrics.py
│   │   └── test_losses.py
│   ├── integration/
│   │   ├── test_walk_forward.py
│   │   └── test_training_loop.py
│   └── regression/
│       └── test_baseline_metrics.py
├── data/
│   └── raw/
│       └── c5_Matrix_binary.csv
├── artifacts/                     # GITIGNORED
├── docs/
│   ├── c5_LLN_AG_extreme_dl_project_concept_rev.md
│   └── c5_LLN_AG_audit_2026-03-12.md
├── _bmad/
├── _bmad-output/
│   └── planning-artifacts/
│       ├── c5_LLN_AG_extreme_dl_prd_rev.md
│       └── architecture.md
├── .agent/
├── .gemini/
├── .windsurf/
├── .gitignore
├── pyproject.toml
└── README.md
```

---

## 9. Key technology decisions

| Decision | Choice | Rationale |
|---|---|---|
| DL framework | PyTorch >= 2.1 | Industry standard for research; sibling project uses sklearn but this project is DL-native |
| Training abstraction | Vanilla PyTorch loops | Scope is narrow enough that Lightning/Ignite adds overhead without proportional value |
| Config format | YAML + dataclass validation | Matches sibling project pattern; dataclasses add type safety without framework dependency |
| Experiment tracking | File-based run manifest (JSON) | Local-first, no external service dependency; MLflow can be added later as optional integration |
| Data format | CSV (raw), Parquet (intermediate), PT (tensors) | CSV for source data compatibility; Parquet for efficient tabular intermediates; PT for tensor caches |
| Package management | pyproject.toml with pip | Modern Python standard; no Poetry/PDM complexity needed |
| Testing | pytest | Standard; sufficient for unit + integration + regression |
| Python version | >= 3.11 | Matches sibling project; needed for modern type syntax |

### 9.1 Dependencies (pyproject.toml core)

```
torch >= 2.1
numpy >= 1.24
pandas >= 2.0
pyarrow >= 14.0
pyyaml >= 6.0
tqdm >= 4.65
pytest >= 7.0
```

No other frameworks required for v1.

---

## 10. Walk-forward leakage prevention

This is the single most critical architectural constraint, informed directly by the audit finding that the sibling project's walk-forward evaluation has leakage risk.

### 10.1 Leakage prevention rules

1. **No global statistics**: No feature, normalization parameter, or artifact is computed from the full dataset. Everything is computed from `events[0:t]` at prediction step `t`.

2. **No static artifact loading**: Unlike the sibling project's `holdout_backtest.py` which loads hardness and cluster files once before the loop, this project regenerates all derived quantities inside the walk-forward loop.

3. **No future-informed targets**: The binary target for event `t` is used only for loss computation after prediction, never as input to any feature for events `≤ t`.

4. **Window boundaries enforced in code**: The `WindowBuilder` class takes `max_index` as a required parameter and raises an error if any access exceeds it.

5. **Validation split is chronological**: Early stopping validation is always the tail of the current training window, never a random sample.

6. **Normalization is per-window**: If any normalization is applied (e.g., standardization of auxiliary features), statistics are computed only from the training portion of the current walk-forward step.

### 10.2 Leakage audit mechanism

`src/utils/reproducibility.py` includes a `LeakageGuard` context manager that:
- Tracks all dataset access indices during a walk-forward step
- Asserts that no accessed index exceeds the current prediction boundary
- Raises `LeakageError` immediately on violation
- Enabled by default in all training and evaluation code; can be disabled only via explicit config override for debugging

---

## 11. Epic decomposition path

The architecture supports the following iterative epic structure aligned to the PRD's implementation order. Each epic is independently testable and produces measurable output before the next epic begins.

### Epic 1: Foundation — Data pipeline and walk-forward harness

**Goal**: Load data, build windows, run a walk-forward loop with a dummy model, and compute evaluation metrics.

Scope:
- `src/data/loader.py` and `src/data/windows.py`
- `src/training/trainer.py` (walk-forward loop skeleton)
- `src/evaluation/metrics.py` (all metric functions)
- `src/evaluation/reporter.py`
- `src/utils/reproducibility.py` (seed management + leakage guard)
- `src/utils/config.py`
- `configs/data/default.yaml`
- `tests/unit/test_loader.py`, `test_windows.py`, `test_metrics.py`
- `.gitignore`, `pyproject.toml`

Exit criteria: Walk-forward loop runs end-to-end with a random baseline model. Metrics are computed and saved. Leakage guard is active.

### Epic 2: FANN baseline experiments

**Goal**: Train and evaluate shallow and deep residual FANNs (PRD Experiments A and B).

Scope:
- `src/models/protocol.py`
- `src/models/fann/shallow.py`
- `src/models/fann/deep_residual.py`
- `src/training/losses.py` (weighted BCE + pairwise ranking)
- `configs/model/fann_shallow.yaml`, `fann_deep_residual.yaml`
- `configs/train/default.yaml`
- `configs/experiment/exp_a_fann_baseline.yaml`, `exp_b_deep_fann.yaml`
- `scripts/run_experiment.py`
- `tests/unit/test_losses.py`
- `tests/integration/test_training_loop.py`

Exit criteria: Exp A and Exp B produce holdout metrics. Extreme-band distributions are reported. Results are reproducible from seed + config.

### Epic 3: Sequence model experiments

**Goal**: Train and evaluate TCN and Transformer (PRD Experiments E and F).

Scope:
- `src/models/sequence/tcn.py`
- `src/models/sequence/transformer.py`
- `configs/model/tcn.yaml`, `transformer.yaml`
- `configs/experiment/exp_e_tcn.yaml`, `exp_f_transformer.yaml`

Exit criteria: Exp E and Exp F produce holdout metrics. Head-to-head comparison with FANN baselines is available.

### Epic 4: Extreme-aware objectives and calibration

**Goal**: Add extreme-band auxiliary loss and calibration head (PRD Experiment H).

Scope:
- `src/models/calibration/extreme_head.py`
- Extended `src/training/losses.py` (extreme-band classification loss)
- `configs/experiment/exp_h_extreme_head.yaml`

Exit criteria: Experiment H metrics show whether extreme-aware loss shifts the band distribution. Comparison against baseline losses from Epics 2–3.

### Epic 5: Engineered side-feature FANN experiments

**Goal**: Integrate auxiliary features and test FANN + side features (PRD Experiments C and D).

Scope:
- Auxiliary feature pipeline (chronological regeneration within walk-forward loop)
- `src/models/fann/side_feature.py`
- `src/models/fann/gated.py`
- `configs/model/fann_side_feature.yaml`, `fann_gated.yaml`
- `configs/experiment/exp_c_fann_side.yaml`, `exp_d_fann_gated.yaml`

Exit criteria: Exp C and D metrics. Ablation: FANN with vs without side features.

### Epic 6: Fusion and ablation

**Goal**: Train fusion model and run full ablation suite (PRD Experiment G + required ablations).

Scope:
- `src/models/fann/fusion.py`
- `src/training/fusion_trainer.py`
- `src/evaluation/ablation.py`
- `scripts/compare_experiments.py`
- `configs/experiment/exp_g_fusion.yaml`
- `tests/regression/test_baseline_metrics.py`

Exit criteria: Fusion model metrics. Complete ablation table from PRD section "Required ablations" (items 1–7). Final comparison of all model families.

### Epic 7: Reporting, polish, and release readiness

**Goal**: Generate final evaluation reports, clean up, and prepare for release decision.

Scope:
- Full holdout evaluation report with all metrics
- Cross-family comparison report
- FANN standalone vs FANN-as-fusion comparison
- Stability and boundary calibration analysis
- `scripts/export_predictions.py`

Exit criteria: All PRD deliverables complete. Release decision rule can be evaluated.

---

## 12. Constraints and assumptions

### Confirmed constraints

1. Python >= 3.11, PyTorch >= 2.1
2. Single required dataset: `data/raw/c5_Matrix_binary.csv`
3. Walk-forward only — no random splits, no cross-validation on temporal data
4. All derived features regenerated chronologically at each walk-forward step
5. Reproducible from seed + config + git SHA
6. `artifacts/` directory is gitignored
7. Existing BMAD skill folders (`.agent/`, `.gemini/`, `.windsurf/`) are preserved and not modified by implementation code
8. `src/` is the sole location for Python source code
9. No external service dependencies for v1 (no MLflow server, no W&B, no database)

### Assumptions requiring validation

1. **GPU availability**: Architecture assumes CUDA-capable GPU for training. CPU fallback is supported but training times will be significantly longer. Walk-forward with retrain_interval=25 on 500 holdout events means ~20 full training cycles per experiment — GPU is strongly recommended.

2. **Dataset stability**: The 11,731 events in `c5_Matrix_binary.csv` are assumed to be the complete and final v1 dataset. If the dataset grows (new events appended), the architecture supports this naturally through walk-forward expansion, but holdout region parameters may need adjustment.

3. **Sibling project artifact format**: When Epic 5 introduces auxiliary features from `c5_LLN_AG`, the expected format is per-QV CSV/Parquet with columns matching the sibling project's `qv_confidence_factors.parquet` schema. This needs confirmation before Epic 5 begins.

4. **Window length 32 as default**: The default `W=32` is a reasonable starting point (~1 month of events given ~3 events per week). This may need tuning based on initial FANN baseline results.

---

## 13. Relationship to sibling project

This project is architecturally independent from `c5_LLN_AG`. It does not share code, configs, or runtime state.

Points of contact:
- **Shared dataset**: Both projects consume `c5_Matrix_binary.csv` (this project as sole v1 source; sibling as one of several inputs)
- **Feature import** (Epic 5+): Selected engineered features from the sibling may be imported as auxiliary inputs, subject to chronological regeneration
- **Logit import** (Epic 6): Sibling project model outputs may be consumed as fusion inputs
- **Benchmark comparison**: Evaluation metrics from this project are compared against sibling project baselines (corrected for leakage)

No code from the sibling project is imported or vendored. Any shared logic is reimplemented independently to maintain clean separation.

---

## 14. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Walk-forward training is slow (20 retrain cycles × multiple experiments) | Development velocity | Start with small holdout (100 events) for development iterations; full 500-event holdout for final evaluation only |
| FANN baselines may underperform trivially | Wasted epic effort | Epic 2 is designed to produce results early; if shallow FANN is below random, architectural review before proceeding to deep variants |
| Extreme-band optimization may destabilize hit rate | Conflicting objectives | Separate primary (BCE) and auxiliary (extreme) losses with tunable weights; monitor both metrics jointly |
| Dataset too small for deep Transformer | Overfitting | Transformer config is intentionally small (4 layers, dim 64); aggressive dropout and early stopping |
| Auxiliary feature integration introduces leakage | Invalidates results | LeakageGuard is active by default; Epic 5 deferred until walk-forward harness is battle-tested |
