"""Data loader for c5_Matrix_binary.csv — single entry point for all dataset access."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_DATASET_HASH = "46971189699994d38a15b72957f03730a65a07a3f16a2ae851e158aab3c10243"
QV_COLUMNS = [f"QV_{i}" for i in range(1, 40)]
QS_COLUMNS = [f"QS_{i}" for i in range(1, 6)]
NUM_QVS = 39
ACTIVE_PER_EVENT = 5


@dataclass(frozen=True)
class BinaryDataset:
    """Immutable container for the loaded binary event dataset.

    Attributes:
        binary_matrix: Shape [N, 39] int8 array of QV binary indicators.
        dates: Shape [N] datetime64 array, chronologically sorted.
        qs_values: Shape [N, 5] int array of drawn QS values.
    """
    binary_matrix: np.ndarray
    dates: np.ndarray
    qs_values: np.ndarray

    @property
    def num_events(self) -> int:
        return self.binary_matrix.shape[0]


def compute_file_hash(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_binary_matrix(csv_path: str | Path) -> BinaryDataset:
    """Load and validate c5_Matrix_binary.csv.

    Args:
        csv_path: Path to the CSV file.

    Returns:
        BinaryDataset with validated binary matrix, dates, and QS values.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: If validation fails (5-of-39 invariant, date ordering, hash mismatch).
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    # Hash check
    file_hash = compute_file_hash(csv_path)
    if file_hash != EXPECTED_DATASET_HASH:
        raise ValueError(
            f"Dataset hash mismatch. Expected {EXPECTED_DATASET_HASH}, got {file_hash}. "
            "The dataset may have been modified."
        )

    df = pd.read_csv(csv_path)

    # Parse dates
    dates = pd.to_datetime(df["date"], format="mixed").values
    if not np.all(dates[:-1] <= dates[1:]):
        raise ValueError("Dataset dates are not in chronological (non-decreasing) order.")

    # Extract binary matrix
    missing_qv = [c for c in QV_COLUMNS if c not in df.columns]
    if missing_qv:
        raise ValueError(f"Missing QV columns: {missing_qv}")
    binary_matrix = df[QV_COLUMNS].values.astype(np.int8)

    # Validate 5-of-39 invariant
    row_sums = binary_matrix.sum(axis=1)
    bad_rows = np.where(row_sums != ACTIVE_PER_EVENT)[0]
    if len(bad_rows) > 0:
        raise ValueError(
            f"5-of-39 invariant violated at {len(bad_rows)} row(s). "
            f"First violation at index {bad_rows[0]}: sum={row_sums[bad_rows[0]]}"
        )

    # Extract QS values
    missing_qs = [c for c in QS_COLUMNS if c not in df.columns]
    if missing_qs:
        raise ValueError(f"Missing QS columns: {missing_qs}")
    qs_values = df[QS_COLUMNS].values.astype(np.int32)

    return BinaryDataset(
        binary_matrix=binary_matrix,
        dates=dates,
        qs_values=qs_values,
    )
