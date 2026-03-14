"""Tests for src/evaluation/metrics.py."""
from __future__ import annotations

import torch
import pytest

from src.evaluation.metrics import (
    compute_all_metrics,
    compute_band_distribution,
    compute_extreme_score,
    compute_hit_rate,
    compute_miss_count,
)


class TestHitRate:
    def test_perfect_prediction(self):
        """All 5 active QVs are in the top-20."""
        target = torch.zeros(39)
        target[:5] = 1.0
        logits = torch.zeros(39)
        logits[:5] = 10.0  # High logits for active QVs
        assert compute_hit_rate(logits, target, k=20) == 1.0

    def test_complete_miss(self):
        """None of the 5 active QVs are in the top-20."""
        target = torch.zeros(39)
        target[:5] = 1.0
        logits = torch.zeros(39)
        logits[:5] = -10.0  # Low logits for active QVs
        logits[5:25] = 10.0  # High logits for inactive QVs
        assert compute_hit_rate(logits, target, k=20) == 0.0

    def test_partial_hit(self):
        """3 of 5 active QVs in top-20."""
        target = torch.zeros(39)
        target[:5] = 1.0
        logits = torch.zeros(39)
        logits[:3] = 10.0   # 3 active QVs ranked high
        logits[3:5] = -10.0 # 2 active QVs ranked low
        logits[5:22] = 5.0  # Fill top-20 with inactive
        assert compute_hit_rate(logits, target, k=20) == pytest.approx(3.0 / 5.0)


class TestMissCount:
    def test_zero_miss(self):
        target = torch.zeros(39)
        target[:5] = 1.0
        logits = torch.zeros(39)
        logits[:5] = 10.0
        assert compute_miss_count(logits, target, k=20) == 0

    def test_five_miss(self):
        target = torch.zeros(39)
        target[:5] = 1.0
        logits = torch.zeros(39)
        logits[:5] = -10.0
        logits[5:25] = 10.0
        assert compute_miss_count(logits, target, k=20) == 5

    def test_two_miss(self):
        target = torch.zeros(39)
        target[:5] = 1.0
        logits = torch.zeros(39)
        logits[:3] = 10.0
        logits[3:5] = -10.0
        logits[5:22] = 5.0
        assert compute_miss_count(logits, target, k=20) == 2


class TestBandDistribution:
    def test_all_band_0_1(self):
        miss_counts = [0, 0, 1, 1, 0]
        dist = compute_band_distribution(miss_counts)
        assert dist["band_0_1"] == 1.0
        assert dist["band_2_3"] == 0.0
        assert dist["band_4_5"] == 0.0

    def test_all_band_2_3(self):
        miss_counts = [2, 3, 2, 3]
        dist = compute_band_distribution(miss_counts)
        assert dist["band_0_1"] == 0.0
        assert dist["band_2_3"] == 1.0
        assert dist["band_4_5"] == 0.0

    def test_mixed_bands(self):
        miss_counts = [0, 2, 4, 1, 3]
        dist = compute_band_distribution(miss_counts)
        assert dist["band_0_1"] == pytest.approx(2 / 5)
        assert dist["band_2_3"] == pytest.approx(2 / 5)
        assert dist["band_4_5"] == pytest.approx(1 / 5)

    def test_empty(self):
        dist = compute_band_distribution([])
        assert dist["band_0_1"] == 0.0


class TestExtremeScore:
    def test_computation(self):
        band = {"band_0_1": 0.4, "band_2_3": 0.4, "band_4_5": 0.2}
        assert compute_extreme_score(band) == pytest.approx(0.2)

    def test_best_case(self):
        band = {"band_0_1": 1.0, "band_2_3": 0.0, "band_4_5": 0.0}
        assert compute_extreme_score(band) == pytest.approx(1.0)


class TestComputeAllMetrics:
    def test_aggregation(self):
        logits_list = [torch.randn(39) for _ in range(10)]
        targets_list = []
        for _ in range(10):
            t = torch.zeros(39)
            idx = torch.randperm(39)[:5]
            t[idx] = 1.0
            targets_list.append(t)

        metrics = compute_all_metrics(logits_list, targets_list)
        assert "num_events" in metrics
        assert metrics["num_events"] == 10
        assert "top_20_hit_rate" in metrics
        assert "top_20_band_0_1" in metrics
        assert "top_20_extreme_score" in metrics
        assert 0.0 <= metrics["top_20_hit_rate"] <= 1.0

    def test_empty(self):
        assert compute_all_metrics([], []) == {}
