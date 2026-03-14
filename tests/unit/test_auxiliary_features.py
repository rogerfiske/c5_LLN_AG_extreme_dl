"""Tests for src/data/auxiliary_features.py."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data.auxiliary_features import (
    FEATURES_PER_QV,
    NUM_QVS,
    TOTAL_AUX_FEATURES,
    AuxiliaryFeatureBuilder,
)
from src.utils.reproducibility import LeakageGuard


def _make_matrix(n_events: int = 20) -> np.ndarray:
    """Create a deterministic 5-of-39 binary matrix for testing."""
    rng = np.random.RandomState(42)
    matrix = np.zeros((n_events, 39), dtype=np.int8)
    for i in range(n_events):
        active = rng.choice(39, size=5, replace=False)
        matrix[i, active] = 1
    return matrix


class TestAuxiliaryFeatureBuilder:
    def test_output_shape(self):
        matrix = _make_matrix(50)
        builder = AuxiliaryFeatureBuilder(matrix, max_index=50)
        features = builder.compute_features(10)
        assert features.shape == (TOTAL_AUX_FEATURES,)
        assert features.dtype == torch.float32

    def test_output_shape_at_zero(self):
        """Features at t=0 should be all zeros (no history)."""
        matrix = _make_matrix(50)
        builder = AuxiliaryFeatureBuilder(matrix, max_index=50)
        features = builder.compute_features(0)
        assert features.shape == (TOTAL_AUX_FEATURES,)
        assert torch.allclose(features, torch.zeros(TOTAL_AUX_FEATURES))

    def test_cumulative_frequency_manual(self):
        """Verify cumulative frequency matches manual computation."""
        matrix = _make_matrix(10)
        builder = AuxiliaryFeatureBuilder(matrix, max_index=10)
        features = builder.compute_features(5)
        # Manual: frequency = sum(matrix[0:5]) / 5
        expected_freq = matrix[:5].sum(axis=0) / 5.0
        actual_freq = features[:NUM_QVS].numpy()
        np.testing.assert_allclose(actual_freq, expected_freq, atol=1e-6)

    def test_skip_count_manual(self):
        """Verify skip count with a known pattern."""
        # Create simple pattern: QV_0 active every event, QV_1 active only at event 0
        matrix = np.zeros((10, 39), dtype=np.int8)
        # Make valid 5-of-39 by activating 5 QVs each row
        for i in range(10):
            matrix[i, 0] = 1  # QV_0 always active
            matrix[i, 2:6] = 1  # QV_2-5 always active
        matrix[0, 1] = 1
        matrix[0, 5] = 0  # At event 0: swap QV_5 for QV_1

        builder = AuxiliaryFeatureBuilder(matrix, max_index=10)
        features = builder.compute_features(5)
        skip = features[NUM_QVS:2 * NUM_QVS].numpy()

        # QV_0 was active at event 4 (last_idx=4), skip = (4-4)/5 = 0
        assert skip[0] == pytest.approx(0.0, abs=1e-6)

        # QV_1 was active at event 0 only, skip = (4-0)/5 = 0.8
        assert skip[1] == pytest.approx(0.8, abs=1e-6)

    def test_recency_weighted_probability(self):
        """Recency-weighted probability should differ from raw frequency for recent patterns."""
        matrix = _make_matrix(100)
        builder = AuxiliaryFeatureBuilder(matrix, max_index=100)
        features = builder.compute_features(100)
        freq = features[:NUM_QVS]
        recency = features[2 * NUM_QVS:3 * NUM_QVS]
        # They should generally differ (recency weighs recent events more)
        assert not torch.allclose(freq, recency)

    def test_boundary_enforcement(self):
        """Should raise when t exceeds max_index."""
        matrix = _make_matrix(50)
        builder = AuxiliaryFeatureBuilder(matrix, max_index=20)
        with pytest.raises(IndexError):
            builder.compute_features(21)

    def test_leakage_guard_integration(self):
        """Should raise when accessing beyond leakage guard boundary."""
        matrix = _make_matrix(50)
        guard = LeakageGuard(max_index=9)
        builder = AuxiliaryFeatureBuilder(matrix, max_index=50, leakage_guard=guard)
        # t=10 checks guard(9) which is fine
        features = builder.compute_features(10)
        assert features.shape == (TOTAL_AUX_FEATURES,)

    def test_leakage_guard_violation(self):
        """Should raise when guard boundary is violated."""
        matrix = _make_matrix(50)
        guard = LeakageGuard(max_index=9)
        builder = AuxiliaryFeatureBuilder(matrix, max_index=50, leakage_guard=guard)
        with pytest.raises(Exception):
            builder.compute_features(12)  # checks guard(11) > 9

    def test_features_change_with_more_history(self):
        """Features at t=5 should differ from features at t=20."""
        matrix = _make_matrix(50)
        builder = AuxiliaryFeatureBuilder(matrix, max_index=50)
        f5 = builder.compute_features(5)
        f20 = builder.compute_features(20)
        assert not torch.allclose(f5, f20)

    def test_constants(self):
        assert FEATURES_PER_QV == 3
        assert NUM_QVS == 39
        assert TOTAL_AUX_FEATURES == 117
