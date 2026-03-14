"""Tests for src/utils/config.py."""
from __future__ import annotations

import pytest
import yaml

from src.utils.config import (
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    TrainConfig,
    load_experiment_config,
)


class TestDataclassDefaults:
    def test_data_config_defaults(self):
        dc = DataConfig()
        assert dc.window_lengths == [16, 32, 64, 128]
        assert dc.min_train_events == 2000
        assert dc.holdout_size == 500

    def test_model_config_defaults(self):
        mc = ModelConfig()
        assert mc.family == "fann"
        assert mc.variant == "shallow"

    def test_train_config_defaults(self):
        tc = TrainConfig()
        assert tc.optimizer == "adamw"
        assert tc.lr == 0.001
        assert tc.loss_weights["bce"] == 1.0

    def test_experiment_config_defaults(self):
        ec = ExperimentConfig()
        assert ec.seed == 42
        assert ec.window_length == 32


class TestLoadExperimentConfig:
    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_experiment_config("nonexistent.yaml")

    def test_round_trip(self, tmp_path):
        """Write a config, load it, verify fields match."""
        # Create nested config dirs
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        train_dir = tmp_path / "train"
        train_dir.mkdir()
        exp_dir = tmp_path / "experiment"
        exp_dir.mkdir()

        # Write referenced configs
        data_cfg = {"window_lengths": [16, 32], "min_train_events": 1000,
                     "holdout_size": 200, "retrain_interval": 10, "step_size": 1}
        with open(data_dir / "test.yaml", "w") as f:
            yaml.dump(data_cfg, f)

        model_cfg = {"family": "fann", "variant": "shallow",
                      "hidden_sizes": [256], "dropout": 0.2}
        with open(model_dir / "test.yaml", "w") as f:
            yaml.dump(model_cfg, f)

        train_cfg = {"optimizer": "adamw", "lr": 0.01, "weight_decay": 0.001,
                      "max_epochs": 50, "early_stopping_patience": 5,
                      "gradient_clip_norm": 0.5, "batch_size": 32, "pos_weight": 6.8,
                      "loss_weights": {"bce": 1.0, "ranking": 0.0, "extreme": 0.0}}
        with open(train_dir / "test.yaml", "w") as f:
            yaml.dump(train_cfg, f)

        # Write experiment config
        exp_cfg = {
            "experiment_id": "test_exp",
            "description": "Test experiment",
            "seed": 123,
            "window_length": 16,
            "data": {"config": "data/test.yaml"},
            "model": {"config": "model/test.yaml"},
            "train": {"config": "train/test.yaml"},
        }
        exp_path = exp_dir / "test.yaml"
        with open(exp_path, "w") as f:
            yaml.dump(exp_cfg, f)

        loaded = load_experiment_config(exp_path)
        assert loaded.experiment_id == "test_exp"
        assert loaded.seed == 123
        assert loaded.window_length == 16
        assert loaded.data.holdout_size == 200
        assert loaded.model.family == "fann"
        assert loaded.train.lr == 0.01

    def test_missing_experiment_id(self, tmp_path):
        exp_path = tmp_path / "bad.yaml"
        with open(exp_path, "w") as f:
            yaml.dump({"description": "no id"}, f)
        with pytest.raises(ValueError, match="experiment_id"):
            load_experiment_config(exp_path)
