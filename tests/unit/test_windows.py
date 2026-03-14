"""Tests for src/data/windows.py."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data.windows import WindowBuilder
from src.utils.reproducibility import LeakageError, LeakageGuard


def _make_matrix(n: int = 20) -> np.ndarray:
    """Create a synthetic binary matrix with 5-of-39 per row."""
    rng = np.random.RandomState(42)
    matrix = np.zeros((n, 39), dtype=np.int8)
    for i in range(n):
        active = rng.choice(39, size=5, replace=False)
        matrix[i, active] = 1
    return matrix


class TestWindowBuilder:
    def test_sequence_shape(self):
        matrix = _make_matrix(20)
        wb = WindowBuilder(matrix, max_index=15)
        window = wb.build_sequence(10, window_length=5)
        assert window.shape == (5, 39)
        assert window.dtype == torch.float32

    def test_flattened_shape(self):
        matrix = _make_matrix(20)
        wb = WindowBuilder(matrix, max_index=15)
        flat = wb.build_flattened(10, window_length=5)
        assert flat.shape == (5 * 39,)
        assert flat.dtype == torch.float32

    def test_multi_horizon_shape(self):
        matrix = _make_matrix(100)
        wb = WindowBuilder(matrix, max_index=80)
        mh = wb.build_multi_horizon(50, [8, 16, 32])
        expected = (8 + 16 + 32) * 39
        assert mh.shape == (expected,)

    def test_zero_padding(self):
        matrix = _make_matrix(10)
        wb = WindowBuilder(matrix, max_index=10)
        # t=2, W=5 -> need 3 rows of padding
        window = wb.build_sequence(2, window_length=5)
        assert window.shape == (5, 39)
        # First 3 rows should be all zeros
        assert torch.all(window[:3] == 0)
        # Last 2 rows should match matrix[0:2]
        expected = torch.from_numpy(matrix[0:2].astype(np.float32))
        assert torch.allclose(window[3:], expected)

    def test_boundary_enforcement(self):
        matrix = _make_matrix(20)
        wb = WindowBuilder(matrix, max_index=10)
        with pytest.raises(IndexError):
            wb.build_sequence(11, window_length=5)

    def test_leakage_guard_integration(self):
        matrix = _make_matrix(20)
        guard = LeakageGuard(max_index=9)
        wb = WindowBuilder(matrix, max_index=10, leakage_guard=guard)
        # This should work — accessing up to index 9
        window = wb.build_sequence(10, window_length=5)
        assert window.shape == (5, 39)

    def test_leakage_guard_violation(self):
        matrix = _make_matrix(20)
        guard = LeakageGuard(max_index=8)
        wb = WindowBuilder(matrix, max_index=10, leakage_guard=guard)
        with pytest.raises(LeakageError):
            wb.build_sequence(10, window_length=5)

    def test_get_target(self):
        matrix = _make_matrix(10)
        wb = WindowBuilder(matrix, max_index=10)
        target = wb.get_target(5)
        assert target.shape == (39,)
        assert target.sum().item() == 5

    def test_window_content_correctness(self):
        """Verify window contains exactly the right events."""
        matrix = _make_matrix(20)
        wb = WindowBuilder(matrix, max_index=20)
        window = wb.build_sequence(10, window_length=3)
        # Should contain events 7, 8, 9
        expected = torch.from_numpy(matrix[7:10].astype(np.float32))
        assert torch.allclose(window, expected)
