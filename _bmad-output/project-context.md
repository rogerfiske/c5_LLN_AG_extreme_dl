# Project Context — c5_LLN_AG_extreme_dl

This file defines concrete implementation rules for all agents working in this repository. It is the single source of truth for coding standards, naming conventions, and structural expectations.

Architecture source: `_bmad-output/planning-artifacts/architecture.md`
PRD source: `_bmad-output/planning-artifacts/c5_LLN_AG_extreme_dl_prd_rev.md`

---

## Project identity

- **Canonical name**: `c5_LLN_AG_extreme_dl`
- **Python package name**: `c5_lln_ag_extreme_dl` (lowercase with underscores, used in imports and pyproject.toml)
- **Repository**: `rogerfiske/c5_LLN_AG_extreme_dl`
- **Sibling project**: `c5_LLN_AG` (separate repository, no code sharing)

---

## Language and runtime

- **Python**: >= 3.11
- **DL framework**: PyTorch >= 2.1
- **Package manager**: pip with pyproject.toml
- **OS targets**: Windows 11 (primary dev), Linux (optional training)

---

## Directory rules

### Source code

All Python source lives under `src/`. No Python files at the repository root except scripts in `scripts/`.

```
src/                   # Python package root
├── data/              # Data loading and window construction
├── models/            # All model definitions (fann/, sequence/, calibration/)
├── training/          # Training loops and loss functions
├── evaluation/        # Metrics, reporting, ablation
└── utils/             # Config, reproducibility, shared utilities
```

### Configuration

All YAML configs live under `configs/`. Configs are read-only at runtime. Never write to `configs/` programmatically.

### Scripts

`scripts/` contains CLI entry points. Each script is a thin wrapper that loads config and calls into `src/`.

### Tests

`tests/` contains `unit/`, `integration/`, and `regression/` subdirectories. Test files mirror the source structure: `test_loader.py` tests `src/data/loader.py`.

### Artifacts

`artifacts/` is gitignored. All run outputs, checkpoints, logs, reports, and predictions go here. Never commit artifacts.

### Preserved directories

These directories are managed by BMAD and must not be modified by implementation code:
- `.agent/skills/`
- `.gemini/skills/`
- `.windsurf/skills/`
- `_bmad/`
- `_bmad-output/` (except when BMAD workflows produce planning artifacts)

---

## Coding standards

### Imports

```python
# Standard library first
import json
from pathlib import Path

# Third-party second
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# Project imports last
from src.data.loader import load_binary_matrix
from src.utils.config import ExperimentConfig
```

Use absolute imports from `src.` prefix. No relative imports.

### Naming

- Functions and variables: `snake_case`
- Classes: `PascalCase`
- Constants: `UPPER_SNAKE_CASE`
- Config keys (YAML): `snake_case`
- File names: `snake_case.py`
- Experiment IDs: `exp_a_fann_baseline` (lowercase, underscores, descriptive)

### Type annotations

Use type annotations on all public function signatures. Use `from __future__ import annotations` at the top of every module.

```python
from __future__ import annotations

def build_windows(
    binary_matrix: np.ndarray,
    window_length: int,
    max_index: int,
) -> torch.Tensor:
    ...
```

### Error handling

- Raise `ValueError` for invalid inputs (wrong shape, bad config values)
- Raise `LeakageError` (custom) for any temporal leakage violation
- Do not catch and silence exceptions in training loops — let them propagate
- Use assertions only in tests, not in production code

### Docstrings

Add docstrings only to public functions and classes. Use Google style:

```python
def compute_hit_rate(logits: torch.Tensor, target: torch.Tensor, k: int) -> float:
    """Compute Top-k hit rate for a single prediction.

    Args:
        logits: Shape [39] prediction logits.
        target: Shape [39] binary ground truth.
        k: Number of top positions to consider.

    Returns:
        Fraction of actual positives found in the top-k predictions.
    """
```

Do not add docstrings to private helper functions or obvious one-liners.

---

## Data rules

### The dataset

`data/raw/c5_Matrix_binary.csv` is the sole required v1 dataset. It must not be modified, renamed, or moved.

### Chronological order

All data access is chronological. The dataset is sorted by date. Event index 0 is the earliest event. No shuffling anywhere in the pipeline.

### The 5-of-39 invariant

Every event has exactly 5 of the 39 QV columns set to 1. The data loader must validate this on every load. If violated, raise `ValueError` immediately.

### Window construction

- Windows are backward-only: `events[t-W : t]` for prediction at event `t`
- Event `t` is the target and is never included in the input
- `W` is the window length
- If `t < W`, pad with zeros from the left (zero-padding indicates "no history")

### No global statistics

No mean, std, min, max, or any other statistic may be computed from the full dataset and used in training or inference. All statistics are computed from the training portion of the current walk-forward step only.

---

## Training rules

### Walk-forward only

The only valid evaluation protocol is walk-forward expanding window. No random splits. No k-fold CV. No stratified sampling across time.

### Retrain interval

Models are retrained every `retrain_interval` prediction steps (default: 25). Between retrains, the model from the last training cycle is reused.

### Early stopping

Validation for early stopping uses the last 10% of the current training window (chronological tail). This is not a random split.

### Reproducibility

- Set all seeds (torch, numpy, random) from the experiment config at the start of every run
- Use `torch.use_deterministic_algorithms(True)`
- Record the git SHA and full config snapshot in every run manifest entry
- SHA-256 hash of `c5_Matrix_binary.csv` is checked at startup against a stored reference

### LeakageGuard

The `LeakageGuard` context manager is active by default during all walk-forward steps. It tracks data access indices and raises `LeakageError` if any access exceeds the current prediction boundary.

---

## Model rules

### Common interface

Every model implements the `PredictionModel` protocol defined in `src/models/protocol.py`:
- `fit(X, y, config)` — train on provided data
- `predict_logits(X)` — return shape `[batch, 39]` raw logits
- `state_dict()` — return serializable model state
- `load_state_dict(state)` — restore model from state

### Output format

All models output 39 raw logits. Conversion to rankings, Top-k selections, and probabilities happens only in the evaluation layer. Models never apply sigmoid or softmax to their output.

### Model files

One model variant per file. File naming matches the architecture document:
- `src/models/fann/shallow.py` — FANN A1
- `src/models/fann/deep_residual.py` — FANN A2
- `src/models/sequence/tcn.py` — Sequence B1
- etc.

### No model-specific evaluation logic

Models do not compute their own metrics. All evaluation happens in `src/evaluation/`.

---

## Config rules

### Format

YAML files loaded with `yaml.safe_load()`. Validated by Python dataclasses in `src/utils/config.py`.

### Composition

Experiment configs reference data, model, and train configs by path. The experiment config is the top-level entry point for any run.

### Immutability

Configs are never modified at runtime. If a run needs to override a parameter, the override is specified in the experiment config, not by mutating a shared config file.

### No secrets

No API keys, passwords, or sensitive data in config files. The project has no external service dependencies in v1.

---

## Testing rules

### Framework

pytest. Run with `pytest tests/` from the project root.

### Coverage expectations

- `src/data/`: high coverage (data loading and windowing are correctness-critical)
- `src/evaluation/metrics.py`: high coverage (metric correctness is essential)
- `src/training/losses.py`: high coverage (loss function correctness)
- `src/models/`: moderate coverage (architecture shapes and forward pass validation)
- `scripts/`: low coverage (thin wrappers)

### Test data

Tests use small synthetic datasets (10–50 events) constructed in test fixtures. Tests never depend on the real `c5_Matrix_binary.csv` for unit tests. Integration tests may use a small slice of the real dataset.

### Naming

```
tests/unit/test_loader.py       # tests src/data/loader.py
tests/unit/test_windows.py      # tests src/data/windows.py
tests/unit/test_metrics.py      # tests src/evaluation/metrics.py
tests/integration/test_walk_forward.py  # tests full walk-forward cycle
```

---

## Git rules

### .gitignore must include

```
artifacts/
__pycache__/
*.pyc
.pytest_cache/
*.egg-info/
dist/
build/
.venv/
```

### Commit discipline

- One logical change per commit
- Commit messages reference the epic/story ID when applicable
- Never commit artifacts, checkpoints, or large binary files

---

## Evaluation rules (from PRD)

1. Walk-forward only
2. Any auxiliary artifact must be regenerated from the historical slice only
3. Any fusion with sibling-project artifacts must use values available at that prediction step only
4. Report both standard hit metrics and extreme-band metrics
5. Report FANN results separately from sequence-model results
6. Report whether FANNs help more as standalone models or as fusion models
7. Preserve exact reproducibility of each walk-forward fold
