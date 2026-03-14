"""Integration test: full walk-forward loop with random baseline model."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from src.data.loader import load_binary_matrix
from src.models.protocol import RandomBaselineModel
from src.training.trainer import WalkForwardTrainer
from src.utils.config import DataConfig, ExperimentConfig, ModelConfig, TrainConfig
from src.utils.reproducibility import set_global_seed


@pytest.fixture
def artifacts_dir(tmp_path):
    """Provide a temporary artifacts directory, cleaned up after test."""
    d = tmp_path / "artifacts"
    d.mkdir()
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def dataset():
    """Load the real dataset."""
    csv_path = Path(__file__).resolve().parents[2] / "data" / "raw" / "c5_Matrix_binary.csv"
    if not csv_path.exists():
        pytest.skip("Real dataset not available")
    return load_binary_matrix(csv_path)


class TestWalkForwardIntegration:
    def test_random_baseline_end_to_end(self, dataset, artifacts_dir):
        """Run walk-forward with random baseline on small holdout."""
        set_global_seed(42)

        config = ExperimentConfig(
            experiment_id="test_random_baseline",
            description="Integration test with random baseline",
            seed=42,
            window_length=16,
            data=DataConfig(
                holdout_size=50,
                retrain_interval=25,
                min_train_events=100,
                step_size=1,
            ),
            model=ModelConfig(family="fann", variant="random"),
            train=TrainConfig(),
        )

        trainer = WalkForwardTrainer(
            config=config,
            model_factory=RandomBaselineModel,
            dataset=dataset,
            artifacts_dir=artifacts_dir,
        )

        metrics = trainer.run()

        # Verify metrics structure
        assert "num_events" in metrics
        assert metrics["num_events"] == 50
        assert "top_20_hit_rate" in metrics
        assert "top_20_band_0_1" in metrics
        assert "top_20_band_2_3" in metrics
        assert "top_20_band_4_5" in metrics
        assert "top_20_extreme_score" in metrics

        # Verify hit rate is in valid range
        assert 0.0 <= metrics["top_20_hit_rate"] <= 1.0

        # Verify report files exist
        report_dir = artifacts_dir / "reports" / "test_random_baseline"
        assert (report_dir / "metrics.json").exists()
        assert (report_dir / "predictions.parquet").exists()
        assert (report_dir / "band_distribution.json").exists()
        assert (report_dir / "summary.txt").exists()

        # Verify run manifest
        manifest_path = artifacts_dir / "run_manifest.json"
        assert manifest_path.exists()
        with open(manifest_path) as f:
            manifest = json.load(f)
        assert len(manifest) == 1
        assert manifest[0]["experiment_id"] == "test_random_baseline"
        assert manifest[0]["status"] == "completed"
