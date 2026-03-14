"""Auxiliary per-QV feature computation for side-feature FANN experiments."""
from __future__ import annotations

import numpy as np
import torch

from src.utils.reproducibility import LeakageGuard

# Number of features per QV slot
FEATURES_PER_QV = 3  # cumulative frequency, skip count, recency-weighted probability
NUM_QVS = 39
TOTAL_AUX_FEATURES = FEATURES_PER_QV * NUM_QVS  # 117


class AuxiliaryFeatureBuilder:
    """Computes per-QV auxiliary features from historical binary event data.

    Features (per QV):
        1. Cumulative frequency: fraction of past events where this QV was active
        2. Skip count: number of events since this QV was last active (normalized)
        3. Recency-weighted probability: exponentially weighted mean of activations

    All features are computed strictly from events[0:max_index], respecting
    the temporal boundary for leakage prevention.

    Args:
        binary_matrix: Shape [N, 39] int8 array.
        max_index: Exclusive upper bound on accessible events.
        leakage_guard: Optional guard for boundary enforcement.
        decay: Exponential decay factor for recency weighting. Default 0.99.
    """

    def __init__(
        self,
        binary_matrix: np.ndarray,
        max_index: int,
        leakage_guard: LeakageGuard | None = None,
        decay: float = 0.99,
    ) -> None:
        self._matrix = binary_matrix
        self._max_index = max_index
        self._guard = leakage_guard
        self._decay = decay
        self._num_events = binary_matrix.shape[0]

        # Precompute cumulative sums for O(1) frequency queries
        self._cumsum = np.cumsum(binary_matrix.astype(np.float64), axis=0)

        # Precompute last-active index for each QV at each time step
        # last_active[t, j] = most recent event index <= t where QV j was active
        self._last_active = self._build_last_active()

        # Precompute recency-weighted running averages
        self._recency = self._build_recency()

    def _build_last_active(self) -> np.ndarray:
        """Build last-active index table. O(N * 39)."""
        n = self._num_events
        last = np.full((n, NUM_QVS), -1, dtype=np.int64)
        for t in range(n):
            if t > 0:
                last[t] = last[t - 1]
            active = self._matrix[t] == 1
            last[t, active] = t
        return last

    def _build_recency(self) -> np.ndarray:
        """Build exponentially weighted running average. O(N * 39)."""
        n = self._num_events
        recency = np.zeros((n, NUM_QVS), dtype=np.float64)
        alpha = 1.0 - self._decay
        for t in range(n):
            if t == 0:
                recency[t] = self._matrix[t].astype(np.float64)
            else:
                recency[t] = self._decay * recency[t - 1] + alpha * self._matrix[t].astype(np.float64)
        return recency

    def _check_boundary(self, t: int) -> None:
        if t > self._max_index:
            raise IndexError(
                f"Feature index {t} exceeds max_index {self._max_index}."
            )
        if self._guard is not None:
            self._guard.check(t - 1)

    def compute_features(self, t: int) -> torch.Tensor:
        """Compute auxiliary feature vector for prediction at event t.

        Uses only events[0:t] (exclusive of t itself) to avoid leakage.

        Args:
            t: Prediction target index. Features use events before t.

        Returns:
            Tensor of shape [117] (39 * 3 features), dtype float32.
        """
        self._check_boundary(t)

        features = np.zeros(TOTAL_AUX_FEATURES, dtype=np.float32)

        if t == 0:
            return torch.from_numpy(features)

        # Index of last event we can use: t-1
        last_idx = t - 1
        n_history = t  # number of past events

        # 1. Cumulative frequency: cumsum[last_idx] / n_history
        cum_freq = self._cumsum[last_idx] / n_history
        features[0:NUM_QVS] = cum_freq.astype(np.float32)

        # 2. Skip count: normalized (events since last active) / n_history
        last_act = self._last_active[last_idx]
        skip = np.where(last_act >= 0, last_idx - last_act, n_history)
        skip_norm = skip.astype(np.float32) / max(n_history, 1)
        features[NUM_QVS:2 * NUM_QVS] = skip_norm

        # 3. Recency-weighted probability
        features[2 * NUM_QVS:3 * NUM_QVS] = self._recency[last_idx].astype(np.float32)

        return torch.from_numpy(features)
