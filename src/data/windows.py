"""Backward-only event window construction for model input."""
from __future__ import annotations

import numpy as np
import torch

from src.utils.reproducibility import LeakageGuard


class WindowBuilder:
    """Constructs backward-only windows from a binary event matrix.

    Args:
        binary_matrix: Shape [N, 39] int8 array of QV binary indicators.
        max_index: Maximum prediction index (exclusive). Windows can only
            access events with index < max_index.
        leakage_guard: Optional LeakageGuard for boundary enforcement.
    """

    def __init__(
        self,
        binary_matrix: np.ndarray,
        max_index: int,
        leakage_guard: LeakageGuard | None = None,
    ) -> None:
        self._matrix = binary_matrix
        self._max_index = max_index
        self._guard = leakage_guard
        self._num_events, self._num_qvs = binary_matrix.shape

    def _check_boundary(self, t: int) -> None:
        """Verify prediction index is within bounds."""
        if t > self._max_index:
            raise IndexError(
                f"Prediction index {t} exceeds max_index {self._max_index}."
            )
        if self._guard is not None:
            self._guard.check(t - 1)

    def build_sequence(self, t: int, window_length: int) -> torch.Tensor:
        """Build a sequence-shaped window for event t.

        Args:
            t: Prediction target index. Window is events[t-W : t].
            window_length: Number of preceding events in the window.

        Returns:
            Tensor of shape [window_length, 39], dtype float32.
            Left-padded with zeros if t < window_length.
        """
        self._check_boundary(t)

        start = max(0, t - window_length)
        pad_len = max(0, window_length - t)

        window = self._matrix[start:t].astype(np.float32)

        if pad_len > 0:
            padding = np.zeros((pad_len, self._num_qvs), dtype=np.float32)
            window = np.concatenate([padding, window], axis=0)

        return torch.from_numpy(window)

    def build_flattened(self, t: int, window_length: int) -> torch.Tensor:
        """Build a flattened window for FANN input.

        Args:
            t: Prediction target index.
            window_length: Number of preceding events.

        Returns:
            Tensor of shape [window_length * 39], dtype float32.
        """
        return self.build_sequence(t, window_length).reshape(-1)

    def build_multi_horizon(
        self, t: int, window_lengths: list[int]
    ) -> torch.Tensor:
        """Build concatenated flattened windows at multiple time horizons.

        Args:
            t: Prediction target index.
            window_lengths: List of window lengths (e.g., [16, 32, 64]).

        Returns:
            Tensor of shape [sum(W_i * 39)], dtype float32.
        """
        parts = [self.build_flattened(t, w) for w in window_lengths]
        return torch.cat(parts, dim=0)

    def get_target(self, t: int) -> torch.Tensor:
        """Get the binary target vector for event t.

        Args:
            t: Event index.

        Returns:
            Tensor of shape [39], dtype float32.
        """
        if t < 0 or t >= self._num_events:
            raise IndexError(f"Target index {t} out of range [0, {self._num_events}).")
        return torch.from_numpy(self._matrix[t].astype(np.float32))
