"""Seed management, determinism controls, and LeakageGuard."""
from __future__ import annotations

import hashlib
import random
import subprocess
from pathlib import Path

import numpy as np
import torch


class LeakageError(Exception):
    """Raised when a walk-forward step accesses data beyond the prediction boundary."""


class LeakageGuard:
    """Context manager that enforces temporal boundaries on dataset access.

    Args:
        max_index: Maximum allowed data access index (inclusive).
    """

    def __init__(self, max_index: int) -> None:
        self._max_index = max_index

    def __enter__(self) -> LeakageGuard:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        pass

    def check(self, index: int) -> None:
        """Verify that the accessed index does not exceed the prediction boundary.

        Raises:
            LeakageError: If index > max_index.
        """
        if index > self._max_index:
            raise LeakageError(
                f"Temporal leakage detected: accessed index {index}, "
                f"but max allowed is {self._max_index}."
            )

    @property
    def max_index(self) -> int:
        return self._max_index


def set_global_seed(seed: int) -> None:
    """Set all random seeds for reproducibility.

    Sets seeds for: random, numpy, torch (CPU and CUDA).
    Enables deterministic algorithms where supported.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_git_sha() -> str | None:
    """Return the current git commit hash, or None if not in a git repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return None


def compute_dataset_hash(path: str | Path) -> str:
    """Return SHA-256 hex digest of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
