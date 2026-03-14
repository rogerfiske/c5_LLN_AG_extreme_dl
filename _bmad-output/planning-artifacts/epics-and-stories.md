# Epics and Stories — c5_LLN_AG_extreme_dl

Generated: 2026-03-13
Architecture source: `_bmad-output/planning-artifacts/architecture.md` Section 11
PRD source: `_bmad-output/planning-artifacts/c5_LLN_AG_extreme_dl_prd_rev.md`
Project context: `_bmad-output/project-context.md`

---

## Epic 1: Foundation — Data Pipeline and Walk-Forward Harness

**Goal**: Load data, build windows, run a walk-forward loop with a dummy model, and compute evaluation metrics. Establish all project scaffolding, reproducibility controls, and the leakage guard.

**Exit criteria**: Walk-forward loop runs end-to-end with a random baseline model. All metrics are computed and saved to `artifacts/`. LeakageGuard is active. All unit tests pass.

**PRD alignment**: Implementation steps 1–2. Prerequisite for all subsequent epics.

---

### Story 1.1: Project scaffolding

**As a** developer,
**I want** the repository to have a clean Python project structure with all required directories, packaging, and gitignore,
**so that** all subsequent stories have a consistent foundation to build on.

**Acceptance criteria**:
- [ ] `pyproject.toml` exists with project name `c5-lln-ag-extreme-dl`, Python >= 3.11, and all v1 dependencies (torch, numpy, pandas, pyarrow, pyyaml, tqdm, pytest)
- [ ] `.gitignore` exists with entries for: `artifacts/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, `*.egg-info/`, `dist/`, `build/`, `.venv/`
- [ ] Directory tree created: `src/data/`, `src/models/fann/`, `src/models/sequence/`, `src/models/calibration/`, `src/training/`, `src/evaluation/`, `src/utils/`, `configs/data/`, `configs/model/`, `configs/train/`, `configs/experiment/`, `scripts/`, `tests/unit/`, `tests/integration/`, `tests/regression/`, `artifacts/`
- [ ] Every Python package directory has an `__init__.py`
- [ ] `pip install -e .` succeeds from the project root
- [ ] Existing BMAD directories (`.agent/`, `.gemini/`, `.windsurf/`, `_bmad/`, `_bmad-output/`) are untouched

**Files created**:
- `pyproject.toml`
- `.gitignore`
- All `__init__.py` files under `src/`
- Empty placeholder dirs: `scripts/`, `tests/unit/`, `tests/integration/`, `tests/regression/`, `artifacts/`

**Complexity**: Small

---

### Story 1.2: Data loader

**As a** developer,
**I want** a single-entry-point data loader that reads `c5_Matrix_binary.csv`, validates the 5-of-39 invariant, and exposes the binary matrix in chronological order,
**so that** all downstream modules access the dataset consistently and safely.

**Acceptance criteria**:
- [ ] `src/data/loader.py` implements `load_binary_matrix(csv_path) -> BinaryDataset` (a dataclass or named tuple holding the binary matrix as `np.ndarray[int8]` shape `[N, 39]`, dates as `np.ndarray[datetime64]`, and QS values as `np.ndarray[int]` shape `[N, 5]`)
- [ ] Validates every row has exactly 5 of 39 QV columns == 1; raises `ValueError` on violation
- [ ] Dataset is sorted by date ascending; raises `ValueError` if dates are not monotonically non-decreasing
- [ ] Computes SHA-256 hash of the CSV file and logs it; stores reference hash as a module constant for future verification
- [ ] `tests/unit/test_loader.py` covers: valid load, 5-of-39 violation, unsorted dates, empty file, correct shapes

**Files created**:
- `src/data/loader.py`
- `tests/unit/test_loader.py`

**Depends on**: Story 1.1
**Complexity**: Small

---

### Story 1.3: Window builder

**As a** developer,
**I want** a window builder that constructs backward-only event windows in both sequence and flattened formats,
**so that** FANN and sequence models receive correctly shaped, leakage-free inputs.

**Acceptance criteria**:
- [ ] `src/data/windows.py` implements `WindowBuilder` class
- [ ] Constructor takes `binary_matrix: np.ndarray` and `max_index: int` (prediction boundary)
- [ ] `build_sequence(t, W) -> torch.Tensor` returns shape `[W, 39]` float32
- [ ] `build_flattened(t, W) -> torch.Tensor` returns shape `[W * 39]` float32
- [ ] `build_multi_horizon(t, window_lengths) -> torch.Tensor` returns concatenated flattened windows
- [ ] When `t < W`, left-pads with zeros
- [ ] Raises `IndexError` if `t > max_index`
- [ ] `tests/unit/test_windows.py` covers: normal window, zero-padding, boundary enforcement, multi-horizon, correct shapes and dtypes

**Files created**:
- `src/data/windows.py`
- `tests/unit/test_windows.py`

**Depends on**: Story 1.2
**Complexity**: Medium

---

### Story 1.4: Configuration system

**As a** developer,
**I want** typed config dataclasses that load and validate YAML experiment configs,
**so that** every experiment run is fully specified by a single config file.

**Acceptance criteria**:
- [ ] `src/utils/config.py` defines `DataConfig`, `ModelConfig`, `TrainConfig`, `ExperimentConfig` dataclasses as specified in architecture Section 6.4
- [ ] `load_experiment_config(path) -> ExperimentConfig` loads a YAML file, resolves nested config references, validates all required fields, and returns a typed config
- [ ] Missing required fields raise `ValueError` with the field name
- [ ] `configs/data/default.yaml` created with defaults: `window_lengths: [16, 32, 64, 128]`, `min_train_events: 2000`, `holdout_size: 500`, `retrain_interval: 25`, `step_size: 1`
- [ ] `configs/train/default.yaml` created with defaults: optimizer AdamW, lr 1e-3, weight_decay 1e-4, max_epochs 100, early_stopping_patience 10, gradient_clip_norm 1.0, loss_weights (bce: 1.0, ranking: 0.3, extreme: 0.0)
- [ ] Unit test validates round-trip: write config to YAML, load it, verify all fields match

**Files created**:
- `src/utils/config.py`
- `configs/data/default.yaml`
- `configs/train/default.yaml`
- `tests/unit/test_config.py`

**Depends on**: Story 1.1
**Complexity**: Medium

---

### Story 1.5: Reproducibility utilities and LeakageGuard

**As a** developer,
**I want** seed management and a LeakageGuard context manager that enforces temporal boundaries on dataset access,
**so that** all experiments are reproducible and no walk-forward step can access future data.

**Acceptance criteria**:
- [ ] `src/utils/reproducibility.py` implements `set_global_seed(seed: int)` that sets `torch.manual_seed`, `torch.cuda.manual_seed_all`, `numpy.random.seed`, `random.seed`, and `torch.use_deterministic_algorithms(True)`
- [ ] Implements `get_git_sha() -> str | None` that returns current git commit hash or None if not in a git repo
- [ ] Implements `compute_dataset_hash(path) -> str` that returns SHA-256 hex digest of the file
- [ ] Implements `LeakageGuard` context manager that:
  - Takes `max_index: int` at construction
  - Provides `check(index: int)` method that raises `LeakageError` if index > max_index
  - `LeakageError` is a custom exception defined in the same module
- [ ] Unit test: seed setting produces deterministic torch tensors; LeakageGuard raises on violation; LeakageGuard passes on valid access

**Files created**:
- `src/utils/reproducibility.py`
- `tests/unit/test_reproducibility.py`

**Depends on**: Story 1.1
**Complexity**: Small

---

### Story 1.6: Evaluation metrics

**As a** developer,
**I want** all evaluation metric functions (hit rate, miss count, extreme bands, composite score),
**so that** any model's predictions can be evaluated consistently against the project's primary and secondary objectives.

**Acceptance criteria**:
- [ ] `src/evaluation/metrics.py` implements:
  - `compute_hit_rate(logits, target, k) -> float` — fraction of 5 active QVs found in Top-k
  - `compute_miss_count(logits, target, k) -> int` — `5 - hit_count` for Top-k
  - `compute_band_distribution(miss_counts) -> dict` — `{band_0_1: float, band_2_3: float, band_4_5: float}`
  - `compute_extreme_score(band_dist) -> float` — `band_0_1 + band_4_5 - band_2_3`
  - `compute_all_metrics(logits_list, targets_list, k_values) -> dict` — aggregates all metrics across a list of predictions for k = 10, 15, 20
- [ ] All functions accept PyTorch tensors
- [ ] `tests/unit/test_metrics.py` covers: perfect prediction (0 miss), complete miss (5 miss), known intermediate cases, correct band bucketing, extreme score computation, batch aggregation

**Files created**:
- `src/evaluation/metrics.py`
- `tests/unit/test_metrics.py`

**Depends on**: Story 1.1
**Complexity**: Medium

---

### Story 1.7: Evaluation reporter

**As a** developer,
**I want** a reporter that saves structured evaluation outputs to the artifacts directory,
**so that** every experiment run produces a persistent, machine-readable record.

**Acceptance criteria**:
- [ ] `src/evaluation/reporter.py` implements `ExperimentReporter` class
- [ ] `save_metrics(experiment_id, metrics_dict)` writes `artifacts/reports/{experiment_id}/metrics.json`
- [ ] `save_predictions(experiment_id, logits, targets, dates)` writes `artifacts/reports/{experiment_id}/predictions.parquet`
- [ ] `save_band_distribution(experiment_id, band_dist)` writes `artifacts/reports/{experiment_id}/band_distribution.json`
- [ ] `save_summary(experiment_id, metrics_dict)` writes `artifacts/reports/{experiment_id}/summary.txt` as human-readable table
- [ ] `append_run_manifest(experiment_id, config_snapshot, seed, git_sha, status)` appends to `artifacts/run_manifest.json`
- [ ] Creates directories automatically if they don't exist
- [ ] Unit test: verify files are created with correct structure

**Files created**:
- `src/evaluation/reporter.py`
- `tests/unit/test_reporter.py`

**Depends on**: Stories 1.5, 1.6
**Complexity**: Medium

---

### Story 1.8: Walk-forward training loop skeleton

**As a** developer,
**I want** a walk-forward training loop that iterates over the holdout region, retrains at the configured interval, and collects predictions,
**so that** any model can be plugged in and evaluated under the project's strict temporal protocol.

**Acceptance criteria**:
- [ ] `src/training/trainer.py` implements `WalkForwardTrainer` class
- [ ] Constructor takes `ExperimentConfig`, a model factory callable, and a `BinaryDataset`
- [ ] `run() -> dict` executes the full walk-forward loop and returns aggregated metrics
- [ ] Walk-forward logic:
  - Holdout region = last `holdout_size` events
  - First prediction index = `N - holdout_size`
  - Retrains every `retrain_interval` steps
  - Validation split = last 10% of current training window (chronological)
  - Early stopping on validation loss with configured patience
- [ ] Uses `LeakageGuard` with `max_index = current_prediction_index - 1` at each step
- [ ] Uses `WindowBuilder` with enforced boundary
- [ ] Calls `ExperimentReporter` to save all outputs
- [ ] Logs progress via `tqdm`
- [ ] For this story, the model factory returns a `RandomBaselineModel` that outputs `torch.randn(batch, 39)`

**Files created**:
- `src/training/trainer.py`

**Depends on**: Stories 1.2, 1.3, 1.4, 1.5, 1.6, 1.7
**Complexity**: Large

---

### Story 1.9: End-to-end integration test with random baseline

**As a** developer,
**I want** an integration test that runs the full walk-forward loop on the real dataset with a random baseline model and a small holdout,
**so that** the entire Epic 1 pipeline is validated end-to-end before any real models are added.

**Acceptance criteria**:
- [ ] `tests/integration/test_walk_forward.py` runs the `WalkForwardTrainer` with:
  - `holdout_size=50`, `retrain_interval=25`, `window_length=16`
  - `RandomBaselineModel` as model factory
- [ ] Completes without error
- [ ] Produces `artifacts/reports/test_random_baseline/metrics.json` with all expected keys
- [ ] `metrics.json` contains: `top_20_hit_rate`, `band_0_1`, `band_2_3`, `band_4_5`, `extreme_score`
- [ ] `run_manifest.json` has exactly one entry with status `completed`
- [ ] LeakageGuard does not raise (random model cannot leak)
- [ ] Test cleans up artifacts after completion

**Files created**:
- `tests/integration/test_walk_forward.py`

**Depends on**: Story 1.8
**Complexity**: Medium

---

## Epic 2: FANN Baseline Experiments

**Goal**: Train and evaluate shallow and deep residual FANNs (PRD Experiments A and B). Establish the model protocol, loss functions, and experiment runner script.

**Exit criteria**: Exp A and Exp B produce holdout metrics on the full 500-event holdout. Extreme-band distributions are reported. Results are reproducible from seed + config.

**PRD alignment**: Experiments A, B. Implementation steps 3–4.

**Depends on**: Epic 1 complete.

---

### Story 2.1: Model protocol definition

**As a** developer,
**I want** a formal `PredictionModel` protocol that all model families implement,
**so that** the trainer and evaluation code are model-agnostic.

**Acceptance criteria**:
- [ ] `src/models/protocol.py` defines `PredictionModel` as a `typing.Protocol` with methods: `fit(X, y, config)`, `predict_logits(X) -> Tensor`, `state_dict() -> dict`, `load_state_dict(state)`
- [ ] Includes a `RandomBaselineModel` class implementing the protocol (moved from trainer.py if it was inline)
- [ ] Both classes have docstrings

**Files created**:
- `src/models/protocol.py`

**Depends on**: Epic 1
**Complexity**: Small

---

### Story 2.2: Loss functions — weighted BCE and pairwise ranking

**As a** developer,
**I want** the primary and auxiliary loss functions used for FANN and sequence model training,
**so that** training optimizes for both multi-label classification and Top-k ranking quality.

**Acceptance criteria**:
- [ ] `src/training/losses.py` implements:
  - `weighted_bce_loss(logits, target, pos_weight=6.8) -> Tensor`
  - `pairwise_ranking_loss(logits, target, margin=1.0) -> Tensor` — for each sample, computes mean hinge loss over all (positive, negative) QV pairs
  - `combined_loss(logits, target, loss_weights: dict) -> Tensor` — weighted sum of enabled losses
- [ ] `pos_weight` default is `34/5 = 6.8`
- [ ] `tests/unit/test_losses.py` covers: BCE with known values, ranking loss with perfect ordering (should be 0), ranking loss with reversed ordering, combined loss weight application

**Files created**:
- `src/training/losses.py`
- `tests/unit/test_losses.py`

**Depends on**: Epic 1
**Complexity**: Medium

---

### Story 2.3: Shallow FANN model (Experiment A)

**As a** developer,
**I want** a shallow feedforward neural network model on flattened rolling windows,
**so that** we have a FANN baseline to compare against all other model families.

**Acceptance criteria**:
- [ ] `src/models/fann/shallow.py` implements `ShallowFANN(nn.Module)` with architecture: `Linear(input_dim, 512) -> ReLU -> Dropout(0.3) -> Linear(512, 256) -> ReLU -> Dropout(0.3) -> Linear(256, 39)`
- [ ] `input_dim` is derived from config (`window_length * 39`)
- [ ] Implements `PredictionModel` protocol: `fit()` trains with provided loss function and optimizer, `predict_logits()` returns raw output
- [ ] `configs/model/fann_shallow.yaml` created with hidden_sizes, dropout, family, variant
- [ ] `configs/experiment/exp_a_fann_baseline.yaml` created composing data/default, model/fann_shallow, train/default
- [ ] Forward pass test: verify output shape `[batch, 39]` for input shape `[batch, W*39]`

**Files created**:
- `src/models/fann/shallow.py`
- `configs/model/fann_shallow.yaml`
- `configs/experiment/exp_a_fann_baseline.yaml`
- `tests/unit/test_fann_shallow.py`

**Depends on**: Stories 2.1, 2.2
**Complexity**: Medium

---

### Story 2.4: Deep residual FANN model (Experiment B)

**As a** developer,
**I want** a deeper feedforward network with residual blocks,
**so that** we can test whether increased FANN depth improves extreme-band performance.

**Acceptance criteria**:
- [ ] `src/models/fann/deep_residual.py` implements `DeepResidualFANN(nn.Module)` with architecture: input projection `Linear(input_dim, hidden_size)` -> N residual blocks -> `Linear(hidden_size, 39)` output head
- [ ] Residual block: `Linear -> LayerNorm -> ReLU -> Dropout -> Linear -> residual add`
- [ ] Default: 4 blocks, hidden_size 384, dropout 0.3
- [ ] Number of blocks and hidden_size are configurable from `ModelConfig`
- [ ] Implements `PredictionModel` protocol
- [ ] `configs/model/fann_deep_residual.yaml` created
- [ ] `configs/experiment/exp_b_deep_fann.yaml` created
- [ ] Forward pass test: verify output shape; verify residual connections (output of block != input)

**Files created**:
- `src/models/fann/deep_residual.py`
- `configs/model/fann_deep_residual.yaml`
- `configs/experiment/exp_b_deep_fann.yaml`
- `tests/unit/test_fann_deep_residual.py`

**Depends on**: Stories 2.1, 2.2
**Complexity**: Medium

---

### Story 2.5: Experiment runner script

**As a** developer,
**I want** a CLI script that runs any experiment from a config path,
**so that** experiments are launched uniformly with a single command.

**Acceptance criteria**:
- [ ] `scripts/run_experiment.py` takes `--config` argument (path to experiment YAML)
- [ ] Loads config, sets global seed, verifies dataset hash, instantiates model from config, runs `WalkForwardTrainer`, saves all outputs
- [ ] Prints summary metrics to stdout on completion
- [ ] Returns exit code 0 on success, 1 on failure
- [ ] Usage: `python scripts/run_experiment.py --config configs/experiment/exp_a_fann_baseline.yaml`

**Files created**:
- `scripts/run_experiment.py`

**Depends on**: Stories 2.3, 2.4, and Epic 1 trainer
**Complexity**: Small

---

### Story 2.6: Integrate trainer with real FANN models

**As a** developer,
**I want** the `WalkForwardTrainer` to support real PyTorch model training with backpropagation, optimizer, scheduler, and early stopping,
**so that** Experiments A and B can be trained end-to-end.

**Acceptance criteria**:
- [ ] `WalkForwardTrainer.run()` trains the model using:
  - AdamW optimizer with config lr and weight_decay
  - Cosine annealing scheduler (reset per retrain cycle)
  - Gradient clipping at `max_norm` from config
  - Combined loss from `losses.py`
  - Early stopping on chronological validation loss (last 10% of training window)
- [ ] Saves model checkpoint to `artifacts/checkpoints/{experiment_id}/fold_{t}/model.pt` after each retrain
- [ ] Logs epoch loss and validation loss to `artifacts/logs/{experiment_id}/train.log`
- [ ] `tests/integration/test_training_loop.py`: trains ShallowFANN for 2 walk-forward steps on a small dataset (50 events, holdout 10, retrain_interval 5). Verifies: loss decreases over epochs, checkpoint files exist, metrics are produced.

**Files modified**:
- `src/training/trainer.py` (extend from skeleton to full training)

**Files created**:
- `tests/integration/test_training_loop.py`

**Depends on**: Stories 2.2, 2.3, 2.4, 2.5
**Complexity**: Large

---

### Story 2.7: Run Experiments A and B, produce baseline metrics

**As a** developer,
**I want** to execute Experiments A and B on the full 500-event holdout and produce complete evaluation reports,
**so that** we have FANN baseline metrics for all subsequent comparisons.

**Acceptance criteria**:
- [ ] Exp A (`exp_a_fann_baseline`) completes on full holdout (500 events)
- [ ] Exp B (`exp_b_deep_fann`) completes on full holdout (500 events)
- [ ] For each experiment: `metrics.json`, `predictions.parquet`, `band_distribution.json`, `summary.txt` exist in `artifacts/reports/`
- [ ] `run_manifest.json` has two entries with status `completed`
- [ ] Extreme-band metrics are reported: `band_0_1`, `band_2_3`, `band_4_5`, `extreme_score`
- [ ] Both experiments are reproducible: re-running with same config + seed produces identical metrics

**Depends on**: Story 2.6
**Complexity**: Medium (execution time may be significant)

---

## Epic 3: Sequence Model Experiments

**Goal**: Train and evaluate TCN and Transformer (PRD Experiments E and F). Produce head-to-head comparison with FANN baselines.

**Exit criteria**: Exp E and Exp F produce holdout metrics. Cross-family comparison table is available.

**PRD alignment**: Experiments E, F. Implementation steps 6–7.

**Depends on**: Epic 2 complete (for baseline comparison).

---

### Story 3.1: TCN model (Experiment E)

**As a** developer,
**I want** a temporal convolutional network that processes ordered event windows,
**so that** we can test whether causal convolutions capture temporal patterns better than FANNs.

**Acceptance criteria**:
- [ ] `src/models/sequence/tcn.py` implements `TCN(nn.Module)` with:
  - Stack of dilated causal 1D conv blocks with dilation `[1, 2, 4, 8, 16]`
  - Channel sizes `[64, 64, 64, 64, 64]`, kernel size 3
  - Each block: `Conv1d -> BatchNorm -> ReLU -> Dropout -> Conv1d -> residual add`
  - Causal padding (no future leakage within the convolution)
  - Output: features from final time step -> `Linear(64, 39)` head
- [ ] Input shape: `[batch, W, 39]` (permuted internally to `[batch, 39, W]` for Conv1d)
- [ ] Implements `PredictionModel` protocol
- [ ] `configs/model/tcn.yaml` created
- [ ] `configs/experiment/exp_e_tcn.yaml` created
- [ ] Forward pass test: verify output shape, verify causal property (changing future input doesn't affect past output)

**Files created**:
- `src/models/sequence/tcn.py`
- `configs/model/tcn.yaml`
- `configs/experiment/exp_e_tcn.yaml`
- `tests/unit/test_tcn.py`

**Depends on**: Epic 2 (trainer, losses, protocol)
**Complexity**: Medium

---

### Story 3.2: Transformer encoder model (Experiment F)

**As a** developer,
**I want** a Transformer encoder that processes ordered event windows with positional encoding,
**so that** we can test whether self-attention captures event patterns better than convolution or feedforward approaches.

**Acceptance criteria**:
- [ ] `src/models/sequence/transformer.py` implements `TransformerPredictor(nn.Module)` with:
  - Input projection `Linear(39, model_dim)` + learned positional encoding
  - Standard `nn.TransformerEncoder` with 4 layers, 4 heads, model_dim 64, ff_dim 256
  - Causal attention mask
  - Output: mean-pool over sequence -> `Linear(model_dim, 39)` head
  - Dropout 0.3
- [ ] Input shape: `[batch, W, 39]`
- [ ] Implements `PredictionModel` protocol
- [ ] `configs/model/transformer.yaml` created
- [ ] `configs/experiment/exp_f_transformer.yaml` created
- [ ] Forward pass test: verify output shape, verify attention mask prevents future positions from influencing earlier ones

**Files created**:
- `src/models/sequence/transformer.py`
- `configs/model/transformer.yaml`
- `configs/experiment/exp_f_transformer.yaml`
- `tests/unit/test_transformer.py`

**Depends on**: Epic 2 (trainer, losses, protocol)
**Complexity**: Medium

---

### Story 3.3: Adapt trainer for sequence input format

**As a** developer,
**I want** the `WalkForwardTrainer` to handle both flattened (FANN) and sequence-shaped (TCN/Transformer) inputs based on the model config family,
**so that** the same trainer drives all model families.

**Acceptance criteria**:
- [ ] `WalkForwardTrainer` checks `config.model.family`:
  - `"fann"` -> uses `WindowBuilder.build_flattened()`
  - `"sequence"` -> uses `WindowBuilder.build_sequence()`
- [ ] DataLoader produces correctly shaped batches for each family
- [ ] No code duplication — the family check is a single dispatch point in the data preparation step

**Files modified**:
- `src/training/trainer.py`

**Depends on**: Stories 3.1, 3.2
**Complexity**: Small

---

### Story 3.4: Run Experiments E and F, produce holdout metrics

**As a** developer,
**I want** to execute Experiments E and F on the full holdout and produce evaluation reports,
**so that** sequence model baselines are available for cross-family comparison.

**Acceptance criteria**:
- [ ] Exp E (`exp_e_tcn`) completes on full holdout (500 events)
- [ ] Exp F (`exp_f_transformer`) completes on full holdout (500 events)
- [ ] Complete evaluation reports for each in `artifacts/reports/`
- [ ] Results are reproducible

**Depends on**: Story 3.3
**Complexity**: Medium (execution time)

---

### Story 3.5: Cross-family comparison — FANN vs Sequence

**As a** developer,
**I want** a side-by-side comparison of all four baseline experiments (A, B, E, F),
**so that** we understand relative model family strengths before fusion.

**Acceptance criteria**:
- [ ] `src/evaluation/ablation.py` implements `compare_experiments(experiment_ids: list[str]) -> dict` that:
  - Loads `metrics.json` from each experiment's report directory
  - Produces a comparison dict with per-experiment metrics and deltas
  - Computes bootstrap 95% confidence intervals on hit rate and extreme score (1000 resamples from per-event predictions)
- [ ] `scripts/compare_experiments.py` CLI script: `python scripts/compare_experiments.py --experiments exp_a,exp_b,exp_e,exp_f`
- [ ] Outputs comparison table to stdout and saves to `artifacts/reports/comparison_epic3.json`

**Files created**:
- `src/evaluation/ablation.py`
- `scripts/compare_experiments.py`

**Depends on**: Story 3.4
**Complexity**: Medium

---

## Epic 4: Extreme-Aware Objectives and Calibration

**Goal**: Add extreme-band auxiliary loss and calibration head (PRD Experiment H). Test whether explicit extreme-band optimization shifts the miss-count distribution.

**Exit criteria**: Experiment H metrics show impact of extreme-aware loss on band distribution. Comparison against standard-loss baselines from Epics 2–3.

**PRD alignment**: Experiment H, training objectives (auxiliary losses).

**Depends on**: Epics 2 and 3 complete (baselines needed for comparison).

---

### Story 4.1: Extreme-band classification loss

**As a** developer,
**I want** an auxiliary loss function that penalizes predictions landing in the 2–3 wrong band,
**so that** models can be trained to shift the miss-count distribution toward extreme bands.

**Acceptance criteria**:
- [ ] `src/training/losses.py` extended with `extreme_band_loss(logits, target, k=20) -> Tensor`:
  - Computes predicted Top-k set from logits
  - Determines the miss-count for the batch
  - Assigns 3-class labels: 0 = band 0–1, 1 = band 2–3, 2 = band 4–5
  - Returns cross-entropy loss against these labels from a small classification head
- [ ] `combined_loss()` updated to include extreme loss when `loss_weights["extreme"] > 0`
- [ ] Test: known logits producing each band are correctly classified

**Files modified**:
- `src/training/losses.py`
- `tests/unit/test_losses.py`

**Depends on**: Epic 2 losses
**Complexity**: Medium

---

### Story 4.2: Extreme-aware calibration head (Experiment H)

**As a** developer,
**I want** a lightweight calibration head that re-ranks boundary cases around the Top-20 cut,
**so that** we can test post-hoc extreme optimization without modifying upstream models.

**Acceptance criteria**:
- [ ] `src/models/calibration/extreme_head.py` implements `ExtremeCalibrationHead(nn.Module)`:
  - Input: 39 logits from a frozen upstream model
  - Architecture: `Linear(39, 64) -> ReLU -> Linear(64, 39)` for re-ranked logits, plus `Linear(64, 3)` for band classification
  - Forward returns both the re-ranked 39-logit vector and the 3-class band logits
- [ ] Implements `PredictionModel` protocol (wraps a frozen upstream model)
- [ ] `configs/model/extreme_head.yaml` created
- [ ] `configs/experiment/exp_h_extreme_head.yaml` created (references best-performing baseline as upstream)
- [ ] Forward pass test: verify shapes, verify upstream model gradients are not affected

**Files created**:
- `src/models/calibration/extreme_head.py`
- `configs/model/extreme_head.yaml`
- `configs/experiment/exp_h_extreme_head.yaml`
- `tests/unit/test_extreme_head.py`

**Depends on**: Story 4.1
**Complexity**: Medium

---

### Story 4.3: Run Experiment H, compare against baselines

**As a** developer,
**I want** to execute Experiment H and compare its band distribution against the best baseline,
**so that** we know whether explicit extreme-aware optimization provides value.

**Acceptance criteria**:
- [ ] Exp H completes on full holdout
- [ ] Comparison report generated: Exp H vs best baseline (by extreme_score)
- [ ] Report shows band distribution shift (if any)
- [ ] Comparison saved to `artifacts/reports/comparison_epic4.json`

**Depends on**: Story 4.2
**Complexity**: Medium (execution time)

---

## Epic 5: Engineered Side-Feature FANN Experiments

**Goal**: Integrate auxiliary features from the sibling project and test FANN + side features (PRD Experiments C and D).

**Exit criteria**: Exp C and D metrics available. Ablation: FANN with vs without side features.

**PRD alignment**: Experiments C, D. Implementation step 5.

**Depends on**: Epic 2 complete. Confirmation of sibling project artifact schema (assumption 3 from architecture Section 12).

**Blocker note**: This epic requires access to sibling project feature schemas. Story 5.1 must be validated against actual sibling project outputs before Stories 5.2+ proceed.

---

### Story 5.1: Auxiliary feature pipeline

**As a** developer,
**I want** a feature pipeline that regenerates auxiliary features (CF, skip, hardness) from the historical slice at each walk-forward step,
**so that** side-feature FANN experiments have leakage-free inputs.

**Acceptance criteria**:
- [ ] `src/data/auxiliary_features.py` implements `AuxiliaryFeatureBuilder`:
  - Takes binary matrix and max_index
  - Computes per-QV features from `events[0:max_index]` only: cumulative frequency, skip count (events since last active), recency-weighted probability
  - Returns feature vector of shape `[F]` for each QV at each prediction step
  - All computations are O(N) or better — no nested recomputation
- [ ] LeakageGuard integration: feature builder respects max_index boundary
- [ ] Test: verify features computed from first 100 events match manual computation; verify boundary enforcement

**Files created**:
- `src/data/auxiliary_features.py`
- `tests/unit/test_auxiliary_features.py`

**Depends on**: Epic 1 (loader, LeakageGuard)
**Complexity**: Large

---

### Story 5.2: Side-feature FANN model (Experiment C)

**As a** developer,
**I want** a FANN that takes flattened windows concatenated with auxiliary features,
**so that** we test whether engineered features improve FANN predictions.

**Acceptance criteria**:
- [ ] `src/models/fann/side_feature.py` implements `SideFeatureFANN(nn.Module)`:
  - Input: concatenation of flattened window `[W * 39]` and side-feature vector `[F]`
  - Architecture: same as `DeepResidualFANN` but with input_dim = `W * 39 + F`
- [ ] Implements `PredictionModel` protocol
- [ ] `configs/model/fann_side_feature.yaml` and `configs/experiment/exp_c_fann_side.yaml` created
- [ ] Forward pass test

**Files created**:
- `src/models/fann/side_feature.py`
- `configs/model/fann_side_feature.yaml`
- `configs/experiment/exp_c_fann_side.yaml`

**Depends on**: Stories 5.1, 2.4 (deep residual as base)
**Complexity**: Small

---

### Story 5.3: Gated wide-and-deep FANN model (Experiment D)

**As a** developer,
**I want** a gated FANN architecture that blends raw history with heterogeneous side features,
**so that** we test whether gating provides better fusion than simple concatenation.

**Acceptance criteria**:
- [ ] `src/models/fann/gated.py` implements `GatedFANN(nn.Module)`:
  - Wide path: `Linear(W * 39, wide_dim)` on raw flattened window
  - Deep path: residual blocks on flattened window (reuse `ResidualBlock` from deep_residual.py)
  - Gate: `Linear(F, gate_dim) -> Sigmoid` from side-feature vector
  - Blend: `gate * wide_output + (1 - gate) * deep_output`
  - Output: `Linear(blend_dim, 39)`
- [ ] Implements `PredictionModel` protocol
- [ ] `configs/model/fann_gated.yaml` and `configs/experiment/exp_d_fann_gated.yaml` created
- [ ] Forward pass test: verify gating changes output when side features change

**Files created**:
- `src/models/fann/gated.py`
- `configs/model/fann_gated.yaml`
- `configs/experiment/exp_d_fann_gated.yaml`

**Depends on**: Stories 5.1, 2.4
**Complexity**: Medium

---

### Story 5.4: Run Experiments C and D, ablation with vs without side features

**As a** developer,
**I want** to run Experiments C and D and compare them against Experiments A and B,
**so that** we know whether side features add value to FANN predictions.

**Acceptance criteria**:
- [ ] Exp C and D complete on full holdout
- [ ] Ablation comparison: A vs C (shallow baseline vs side-feature), B vs D (deep baseline vs gated)
- [ ] Comparison saved to `artifacts/reports/comparison_epic5.json`

**Depends on**: Stories 5.2, 5.3
**Complexity**: Medium (execution time)

---

## Epic 6: Fusion and Ablation

**Goal**: Train fusion model and run the full ablation suite from the PRD.

**Exit criteria**: Fusion model metrics available. Complete ablation table covering all 7 required ablations from the PRD. Final cross-family comparison.

**PRD alignment**: Experiment G, all 7 required ablations, implementation steps 8–9.

**Depends on**: Epics 2, 3, 4, 5 complete.

---

### Story 6.1: Fusion FANN model (Experiment G)

**As a** developer,
**I want** a tail fusion FANN that combines logits from the best FANN, best sequence model, and optional auxiliary signals,
**so that** we test whether nonlinear late-fusion improves over any single model.

**Acceptance criteria**:
- [ ] `src/models/fann/fusion.py` implements `FusionFANN(nn.Module)`:
  - Input: concatenation of logit vectors from upstream models (dimensionality = `N_models * 39 + optional_side_features`)
  - Architecture: `Linear(input_dim, 128) -> ReLU -> Linear(128, 64) -> ReLU -> Linear(64, 39)`
  - Small capacity by design
- [ ] Implements `PredictionModel` protocol
- [ ] `configs/model/fann_fusion.yaml` and `configs/experiment/exp_g_fusion.yaml` created

**Files created**:
- `src/models/fann/fusion.py`
- `configs/model/fann_fusion.yaml`
- `configs/experiment/exp_g_fusion.yaml`

**Depends on**: Epic 2, 3 models
**Complexity**: Small

---

### Story 6.2: Fusion trainer

**As a** developer,
**I want** a specialized fusion training pipeline that generates logit inputs from pretrained upstream models,
**so that** the fusion model is trained on real model outputs rather than raw data.

**Acceptance criteria**:
- [ ] `src/training/fusion_trainer.py` implements `FusionTrainer`:
  - Loads pretrained upstream models from checkpoints
  - At each walk-forward step, generates logit predictions from each upstream model
  - Concatenates logits as input to the fusion model
  - Trains fusion model on concatenated logit features
  - Upstream models are frozen (no gradient flow)
- [ ] Respects walk-forward protocol: upstream logits are generated only from models trained on data up to step t
- [ ] LeakageGuard active on fusion inputs

**Files created**:
- `src/training/fusion_trainer.py`

**Depends on**: Story 6.1
**Complexity**: Large

---

### Story 6.3: Run Experiment G

**As a** developer,
**I want** to execute the fusion experiment on the full holdout,
**so that** we have fusion metrics for the final comparison.

**Acceptance criteria**:
- [ ] Exp G completes on full holdout
- [ ] Reports: metrics.json, predictions.parquet, band_distribution.json, summary.txt
- [ ] Results are reproducible

**Depends on**: Story 6.2
**Complexity**: Medium (execution time)

---

### Story 6.4: Full ablation suite

**As a** developer,
**I want** to run all 7 required ablations from the PRD and produce a comprehensive comparison,
**so that** every research question is answered with evidence.

**Acceptance criteria**:
- [ ] Ablation 1: FANN with raw history only (Exp A) — already available
- [ ] Ablation 2: FANN with raw history + side features (Exp C) — already available
- [ ] Ablation 3: FANN with and without extreme-aware loss — requires re-running best FANN with extreme loss enabled vs disabled (new experiment config with `loss_weights.extreme: 0.2` vs `0.0`)
- [ ] Ablation 4: FANN standalone vs FANN as fusion combiner — compare Exp A/B vs Exp G
- [ ] Ablation 5: FANN vs TCN vs Transformer under identical folds — compare Exp A, E, F (already available, verify identical holdout boundaries)
- [ ] Ablation 6: FANN using short (16), medium (32), long (64) windows — requires 3 experiment configs with different window lengths for best FANN model
- [ ] Ablation 7: FANN with and without benchmark-project logits as features — deferred if sibling project logits are not yet exported; document gap if so
- [ ] Master ablation report saved to `artifacts/reports/ablation_full.json` with all comparisons
- [ ] Human-readable ablation table saved to `artifacts/reports/ablation_full.txt`
- [ ] `tests/regression/test_baseline_metrics.py`: captures Exp A metrics as regression anchors (test fails if re-run produces different metrics — verifies reproducibility)

**Files created**:
- Additional experiment configs for ablation variants
- `tests/regression/test_baseline_metrics.py`

**Files modified**:
- `src/evaluation/ablation.py` (extend for full ablation report format)

**Depends on**: Stories 6.3, and Epics 2–5 experiment results
**Complexity**: Large (many experiment runs)

---

## Epic 7: Reporting, Polish, and Release Readiness

**Goal**: Generate final evaluation reports, clean up, and prepare for release decision.

**Exit criteria**: All PRD deliverables complete. Release decision rule can be evaluated. Export script works.

**PRD alignment**: Deliverables section, release decision rule.

**Depends on**: Epic 6 complete.

---

### Story 7.1: Final holdout evaluation report

**As a** developer,
**I want** a comprehensive evaluation report covering all experiments on the full holdout,
**so that** results are documented for the release decision.

**Acceptance criteria**:
- [ ] Report includes all experiments (A–H plus ablation variants)
- [ ] Per-experiment: hit rates (Top-10, 15, 20), band distribution, extreme score, stability, hardest-QV capture
- [ ] Saved to `artifacts/reports/final_evaluation.json` and `final_evaluation.txt`

**Depends on**: Epic 6
**Complexity**: Medium

---

### Story 7.2: Cross-family comparison report

**As a** developer,
**I want** a summary answering the PRD's core question: do FANNs help more as standalone models or as fusion models,
**so that** the research conclusion is documented.

**Acceptance criteria**:
- [ ] Report compares:
  - Best standalone FANN vs best standalone sequence model
  - Best standalone FANN vs fusion FANN
  - Best standalone sequence model vs fusion
  - All three vs random baseline
- [ ] Report includes confidence intervals
- [ ] Saved to `artifacts/reports/cross_family_comparison.json` and `.txt`

**Depends on**: Story 7.1
**Complexity**: Small

---

### Story 7.3: Stability and boundary calibration analysis

**As a** developer,
**I want** segment-level stability analysis and boundary calibration metrics,
**so that** we understand whether extreme-band improvements are robust or fragile.

**Acceptance criteria**:
- [ ] Stability: hit rate std across contiguous 50-event segments for each experiment
- [ ] Boundary calibration: rank distribution of actual positives at positions 15–25 for each experiment
- [ ] Saved to `artifacts/reports/stability_analysis.json`

**Depends on**: Story 7.1
**Complexity**: Medium

---

### Story 7.4: Export predictions script

**As a** developer,
**I want** a script that exports the best model's predictions in a format compatible with downstream use,
**so that** results can be consumed by other processes or the sibling project.

**Acceptance criteria**:
- [ ] `scripts/export_predictions.py` takes `--experiment_id` and `--output_path`
- [ ] Exports: date, Top-20 QV list, all 39 logits, miss count, band label
- [ ] Output format: CSV and Parquet

**Files created**:
- `scripts/export_predictions.py`

**Depends on**: Story 7.1
**Complexity**: Small

---

### Story 7.5: Release decision evaluation

**As a** developer,
**I want** the release decision rule from the PRD to be formally evaluated,
**so that** we can make a go/no-go recommendation based on evidence.

**Acceptance criteria**:
- [ ] Evaluate each release criterion from PRD:
  - Top-20 hit rate vs corrected benchmark
  - Preferred extreme-band frequency vs benchmark
  - Suppression of 2–3 wrong vs benchmark
  - Hardest-QV capture vs benchmark
- [ ] Evaluate FANN success criteria:
  - Best standalone neural performance
  - Best fusion performance
  - Strongest middle-band suppression
  - Best extreme-outcome controllability
- [ ] Document results in `artifacts/reports/release_decision.md`
- [ ] Clear recommendation: proceed / iterate / park

**Files created**:
- `artifacts/reports/release_decision.md` (generated at runtime, gitignored)

**Depends on**: Stories 7.1, 7.2, 7.3
**Complexity**: Small

---

## Summary

| Epic | Stories | Key Deliverable | PRD Experiments |
|------|---------|-----------------|-----------------|
| 1 — Foundation | 9 | Walk-forward harness + metrics + random baseline | (infrastructure) |
| 2 — FANN Baselines | 7 | Exp A + Exp B holdout results | A, B |
| 3 — Sequence Models | 5 | Exp E + Exp F holdout results | E, F |
| 4 — Extreme Objectives | 3 | Exp H holdout results | H |
| 5 — Side-Feature FANNs | 4 | Exp C + Exp D holdout results | C, D |
| 6 — Fusion & Ablation | 4 | Exp G + full ablation table | G + ablations 1–7 |
| 7 — Reporting & Release | 5 | Final reports + release decision | (all) |
| **Total** | **37** | | **A–H + 7 ablations** |

### Dependency chain

```
Epic 1 ──> Epic 2 ──> Epic 3 ──> Epic 4
               │           │         │
               └───────────┴─────────┴──> Epic 5 ──> Epic 6 ──> Epic 7
```

Epics 2–4 can partially overlap (sequence models don't depend on FANN completion, only on the Epic 1 foundation). Epic 5 depends on Epics 2 results for comparison. Epic 6 depends on all prior epics. Epic 7 depends on Epic 6.
