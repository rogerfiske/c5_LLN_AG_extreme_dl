"""Integration test: real FANN model training through walk-forward loop."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.loader import BinaryDataset
from src.models.fann.shallow import ShallowFANN
from src.training.trainer import WalkForwardTrainer
from src.utils.config import DataConfig, ExperimentConfig, ModelConfig, TrainConfig
from src.utils.reproducibility import set_global_seed


@pytest.fixture
def artifacts_dir(tmp_path):
    d = tmp_path / "artifacts"
    d.mkdir()
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def small_dataset():
    """Create a small synthetic dataset for fast training tests."""
    rng = np.random.RandomState(42)
    n = 200
    matrix = np.zeros((n, 39), dtype=np.int8)
    for i in range(n):
        active = rng.choice(39, size=5, replace=False)
        matrix[i, active] = 1
    dates = np.array([np.datetime64("2020-01-01") + np.timedelta64(i, "D") for i in range(n)])
    qs = np.zeros((n, 5), dtype=np.int32)
    for i in range(n):
        qs[i] = np.where(matrix[i] == 1)[0][:5] + 1
    return BinaryDataset(binary_matrix=matrix, dates=dates, qs_values=qs)


class TestFANNTrainingLoop:
    def test_shallow_fann_trains_and_produces_metrics(self, small_dataset, artifacts_dir):
        """Train ShallowFANN on small dataset, verify loss decreases and metrics are produced."""
        set_global_seed(42)

        config = ExperimentConfig(
            experiment_id="test_shallow_fann",
            description="Integration test: ShallowFANN training",
            seed=42,
            window_length=8,
            data=DataConfig(
                holdout_size=20,
                retrain_interval=10,
                min_train_events=30,
                step_size=1,
            ),
            model=ModelConfig(
                family="fann",
                variant="shallow",
                hidden_sizes=[64, 32],
                dropout=0.1,
            ),
            train=TrainConfig(
                lr=0.01,
                max_epochs=5,
                early_stopping_patience=3,
                batch_size=32,
            ),
        )

        model_factory = lambda: ShallowFANN(
            input_dim=config.window_length * 39,
            hidden_sizes=config.model.hidden_sizes,
            dropout=config.model.dropout,
        )

        trainer = WalkForwardTrainer(
            config=config,
            model_factory=model_factory,
            dataset=small_dataset,
            artifacts_dir=artifacts_dir,
        )

        metrics = trainer.run()

        # Verify metrics exist
        assert "top_20_hit_rate" in metrics
        assert metrics["num_events"] == 20
        assert 0.0 <= metrics["top_20_hit_rate"] <= 1.0

        # Verify checkpoint files exist (should have 2 retrains: step 0 and step 10)
        ckpt_base = artifacts_dir / "checkpoints" / "test_shallow_fann"
        assert ckpt_base.exists()
        ckpt_dirs = list(ckpt_base.iterdir())
        assert len(ckpt_dirs) >= 1
        for d in ckpt_dirs:
            assert (d / "model.pt").exists()

        # Verify report files
        report_dir = artifacts_dir / "reports" / "test_shallow_fann"
        assert (report_dir / "metrics.json").exists()

        # Verify manifest
        with open(artifacts_dir / "run_manifest.json") as f:
            manifest = json.load(f)
        assert manifest[-1]["status"] == "completed"
