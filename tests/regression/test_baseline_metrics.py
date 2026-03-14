"""Regression tests: anchor Experiment A baseline metrics to prevent silent degradation."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent.parent / "artifacts"


def _load_metrics(experiment_id: str) -> dict | None:
    path = ARTIFACTS_DIR / "reports" / experiment_id / "metrics.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


@pytest.fixture
def exp_a_metrics():
    m = _load_metrics("exp_a_fann_baseline")
    if m is None:
        pytest.skip("Exp A metrics not available (run experiment first)")
    return m


class TestExpABaseline:
    """Regression anchors for Experiment A (Shallow FANN baseline)."""

    def test_top_20_hit_rate_in_range(self, exp_a_metrics):
        hr = exp_a_metrics["top_20_hit_rate"]
        # Baseline hit rate should be around 0.50 +/- 0.05
        assert 0.45 <= hr <= 0.55, f"Top-20 hit rate {hr} outside expected range"

    def test_top_20_extreme_score_in_range(self, exp_a_metrics):
        es = exp_a_metrics["top_20_extreme_score"]
        # Baseline extreme score around -0.264 +/- 0.10
        assert -0.40 <= es <= -0.10, f"Top-20 extreme {es} outside expected range"

    def test_top_20_band_distribution_sums_to_one(self, exp_a_metrics):
        b01 = exp_a_metrics["top_20_band_0_1"]
        b23 = exp_a_metrics["top_20_band_2_3"]
        b45 = exp_a_metrics["top_20_band_4_5"]
        total = b01 + b23 + b45
        assert abs(total - 1.0) < 0.01, f"Band distribution sums to {total}, expected ~1.0"

    def test_num_events(self, exp_a_metrics):
        assert exp_a_metrics["num_events"] == 500

    def test_top_10_hit_rate_below_top_20(self, exp_a_metrics):
        hr_10 = exp_a_metrics["top_10_hit_rate"]
        hr_20 = exp_a_metrics["top_20_hit_rate"]
        assert hr_10 < hr_20, "Top-10 hit rate should be lower than Top-20"
