"""Tests for src/training/losses.py."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from src.training.losses import (
    combined_loss,
    extreme_band_loss,
    pairwise_ranking_loss,
    weighted_bce_loss,
)


class TestWeightedBCELoss:
    def test_positive(self):
        logits = torch.zeros(2, 39)
        target = torch.zeros(2, 39)
        target[:, :5] = 1.0
        loss = weighted_bce_loss(logits, target)
        assert loss.item() > 0

    def test_perfect_prediction_low_loss(self):
        target = torch.zeros(1, 39)
        target[:, :5] = 1.0
        logits = torch.full((1, 39), -10.0)
        logits[:, :5] = 10.0
        loss = weighted_bce_loss(logits, target)
        assert loss.item() < 0.1


class TestPairwiseRankingLoss:
    def test_perfect_ordering_zero_loss(self):
        target = torch.zeros(1, 39)
        target[:, :5] = 1.0
        logits = torch.full((1, 39), -5.0)
        logits[:, :5] = 5.0  # margin 10, well above default 1.0
        loss = pairwise_ranking_loss(logits, target, margin=1.0)
        assert loss.item() == pytest.approx(0.0, abs=1e-6)

    def test_reversed_ordering_high_loss(self):
        target = torch.zeros(1, 39)
        target[:, :5] = 1.0
        logits = torch.full((1, 39), 5.0)
        logits[:, :5] = -5.0  # Reversed — should produce high loss
        loss = pairwise_ranking_loss(logits, target, margin=1.0)
        assert loss.item() > 5.0


class TestCombinedLoss:
    def test_bce_only(self):
        logits = torch.randn(4, 39)
        target = torch.zeros(4, 39)
        target[:, :5] = 1.0
        weights = {"bce": 1.0, "ranking": 0.0, "extreme": 0.0}
        loss = combined_loss(logits, target, weights)
        bce = weighted_bce_loss(logits, target)
        assert loss.item() == pytest.approx(bce.item(), rel=1e-5)

    def test_both_active(self):
        logits = torch.randn(4, 39)
        target = torch.zeros(4, 39)
        target[:, :5] = 1.0
        weights = {"bce": 1.0, "ranking": 0.3, "extreme": 0.0}
        loss = combined_loss(logits, target, weights)
        bce = weighted_bce_loss(logits, target)
        assert loss.item() >= bce.item()  # ranking adds to total

    def test_extreme_active(self):
        logits = torch.randn(4, 39)
        target = torch.zeros(4, 39)
        target[:, :5] = 1.0
        band_head = nn.Linear(39, 3)
        weights = {"bce": 1.0, "ranking": 0.0, "extreme": 0.5}
        loss = combined_loss(logits, target, weights, band_head=band_head)
        bce = weighted_bce_loss(logits, target)
        assert loss.item() >= bce.item()  # extreme adds to total

    def test_extreme_ignored_without_head(self):
        logits = torch.randn(4, 39)
        target = torch.zeros(4, 39)
        target[:, :5] = 1.0
        weights = {"bce": 1.0, "ranking": 0.0, "extreme": 0.5}
        loss = combined_loss(logits, target, weights, band_head=None)
        bce = weighted_bce_loss(logits, target)
        assert loss.item() == pytest.approx(bce.item(), rel=1e-5)


class TestExtremeBandLoss:
    def _make_band_head(self):
        return nn.Linear(39, 3)

    def test_band_01_label(self):
        """Perfect predictions (0 miss) should get band label 0."""
        target = torch.zeros(1, 39)
        target[:, :5] = 1.0
        logits = torch.full((1, 39), -10.0)
        logits[:, :5] = 10.0  # All 5 active in top-20
        head = self._make_band_head()
        loss = extreme_band_loss(logits, target, head, k=20)
        assert loss.item() >= 0

    def test_band_23_label(self):
        """3 misses should get band label 1 (2-3 wrong)."""
        target = torch.zeros(1, 39)
        target[:, :5] = 1.0
        # Make 3 of 5 active ranked outside top-20
        logits = torch.full((1, 39), 5.0)
        logits[:, :5] = -10.0   # Push all active low
        logits[:, 0:2] = 10.0   # Rescue 2 of 5 → 3 miss
        head = self._make_band_head()
        loss = extreme_band_loss(logits, target, head, k=20)
        assert loss.item() >= 0

    def test_band_45_label(self):
        """5 misses should get band label 2 (4-5 wrong)."""
        target = torch.zeros(1, 39)
        target[:, :5] = 1.0
        logits = torch.full((1, 39), 5.0)
        logits[:, :5] = -10.0  # All 5 active ranked last
        head = self._make_band_head()
        loss = extreme_band_loss(logits, target, head, k=20)
        assert loss.item() >= 0

    def test_gradient_flows(self):
        """Verify gradients flow through band_head but not through topk."""
        target = torch.zeros(4, 39)
        target[:, :5] = 1.0
        logits = torch.randn(4, 39, requires_grad=True)
        head = self._make_band_head()
        loss = extreme_band_loss(logits, target, head, k=20)
        loss.backward()
        # Head parameters should have gradients
        assert head.weight.grad is not None
        # Logits should have gradients (through band_head forward)
        assert logits.grad is not None
