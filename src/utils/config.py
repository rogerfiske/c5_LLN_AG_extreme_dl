"""Typed config dataclasses and YAML loading for experiment configuration."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    """Data pipeline configuration."""
    window_lengths: list[int] = field(default_factory=lambda: [16, 32, 64, 128])
    min_train_events: int = 2000
    holdout_size: int = 500
    retrain_interval: int = 25
    step_size: int = 1


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    family: str = "fann"
    variant: str = "shallow"
    hidden_sizes: list[int] = field(default_factory=lambda: [512, 256])
    dropout: float = 0.3
    num_blocks: int = 4
    num_heads: int = 4
    model_dim: int = 64
    ff_dim: int = 256
    kernel_size: int = 3
    dilations: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16])
    channel_sizes: list[int] = field(default_factory=lambda: [64, 64, 64, 64, 64])
    upstream_family: str = ""
    upstream_variant: str = ""
    upstream_experiments: list[str] = field(default_factory=list)


@dataclass
class TrainConfig:
    """Training loop configuration."""
    optimizer: str = "adamw"
    lr: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 100
    early_stopping_patience: int = 10
    loss_weights: dict[str, float] = field(
        default_factory=lambda: {"bce": 1.0, "ranking": 0.3, "extreme": 0.0}
    )
    gradient_clip_norm: float = 1.0
    batch_size: int = 64
    pos_weight: float = 6.8


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""
    experiment_id: str = "unnamed"
    description: str = ""
    seed: int = 42
    window_length: int = 32
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _merge_dict_into_dataclass(dc_class, base: dict, overrides: dict) -> dict:
    """Merge override values into a base dict for dataclass construction."""
    merged = dict(base)
    merged.update(overrides)
    return merged


def _load_yaml(path: Path) -> dict:
    """Load a YAML file and return its contents as a dict."""
    with open(path) as f:
        data = yaml.safe_load(f)
    return data if data is not None else {}


def load_experiment_config(config_path: str | Path) -> ExperimentConfig:
    """Load an experiment config from YAML, resolving nested config references.

    Args:
        config_path: Path to the experiment YAML file.

    Returns:
        Fully resolved ExperimentConfig.

    Raises:
        FileNotFoundError: If a referenced config file does not exist.
        ValueError: If required fields are missing.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    raw = _load_yaml(config_path)
    configs_dir = config_path.parent.parent  # experiment/ -> configs/

    # Resolve nested data config
    data_raw = raw.get("data", {})
    data_base = {}
    if "config" in data_raw:
        ref_path = configs_dir / data_raw["config"]
        if not ref_path.exists():
            raise FileNotFoundError(f"Referenced data config not found: {ref_path}")
        data_base = _load_yaml(ref_path)
    data_overrides = {k: v for k, v in data_raw.items() if k != "config"}
    data_merged = _merge_dict_into_dataclass(DataConfig, data_base, data_overrides)
    data_config = DataConfig(**{k: v for k, v in data_merged.items() if k in DataConfig.__dataclass_fields__})

    # Resolve nested model config
    model_raw = raw.get("model", {})
    model_base = {}
    if "config" in model_raw:
        ref_path = configs_dir / model_raw["config"]
        if not ref_path.exists():
            raise FileNotFoundError(f"Referenced model config not found: {ref_path}")
        model_base = _load_yaml(ref_path)
    model_overrides = {k: v for k, v in model_raw.items() if k != "config"}
    model_merged = _merge_dict_into_dataclass(ModelConfig, model_base, model_overrides)
    model_config = ModelConfig(**{k: v for k, v in model_merged.items() if k in ModelConfig.__dataclass_fields__})

    # Resolve nested train config
    train_raw = raw.get("train", {})
    train_base = {}
    if "config" in train_raw:
        ref_path = configs_dir / train_raw["config"]
        if not ref_path.exists():
            raise FileNotFoundError(f"Referenced train config not found: {ref_path}")
        train_base = _load_yaml(ref_path)
    train_overrides = {k: v for k, v in train_raw.items() if k != "config"}
    train_merged = _merge_dict_into_dataclass(TrainConfig, train_base, train_overrides)
    train_config = TrainConfig(**{k: v for k, v in train_merged.items() if k in TrainConfig.__dataclass_fields__})

    # Build top-level config
    experiment_id = raw.get("experiment_id")
    if not experiment_id:
        raise ValueError("experiment_id is required in experiment config.")

    return ExperimentConfig(
        experiment_id=experiment_id,
        description=raw.get("description", ""),
        seed=raw.get("seed", 42),
        window_length=raw.get("window_length", data_raw.get("window_length", 32)),
        data=data_config,
        model=model_config,
        train=train_config,
    )
