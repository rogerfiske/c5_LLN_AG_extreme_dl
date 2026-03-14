"""CLI entry point: run any experiment from a config path."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import EXPECTED_DATASET_HASH, compute_file_hash, load_binary_matrix
from src.training.trainer import WalkForwardTrainer
from src.training.fusion_trainer import FusionTrainer
from src.utils.config import load_experiment_config
from src.utils.reproducibility import set_global_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Model factory registry
MODEL_FACTORIES = {}


def _register_factories():
    """Register all known model factories."""
    from src.models.fann.shallow import ShallowFANN
    from src.models.fann.deep_residual import DeepResidualFANN
    from src.models.sequence.tcn import TCN
    from src.models.sequence.transformer import TransformerPredictor
    from src.models.fann.side_feature import SideFeatureFANN
    from src.models.fann.gated import GatedFANN
    from src.models.calibration.extreme_head import ExtremeCalibrationHead

    MODEL_FACTORIES["fann.shallow"] = lambda cfg: ShallowFANN(
        input_dim=cfg.window_length * 39,
        hidden_sizes=cfg.model.hidden_sizes,
        dropout=cfg.model.dropout,
    )
    MODEL_FACTORIES["fann.deep_residual"] = lambda cfg: DeepResidualFANN(
        input_dim=cfg.window_length * 39,
        hidden_size=cfg.model.hidden_sizes[0] if cfg.model.hidden_sizes else 384,
        num_blocks=cfg.model.num_blocks,
        dropout=cfg.model.dropout,
    )
    MODEL_FACTORIES["sequence.tcn"] = lambda cfg: TCN(
        input_channels=39,
        channel_sizes=cfg.model.channel_sizes,
        kernel_size=cfg.model.kernel_size,
        dilations=cfg.model.dilations,
        dropout=cfg.model.dropout,
    )
    MODEL_FACTORIES["sequence.transformer"] = lambda cfg: TransformerPredictor(
        input_dim=39,
        model_dim=cfg.model.model_dim,
        num_heads=cfg.model.num_heads,
        num_layers=cfg.model.num_blocks,
        ff_dim=cfg.model.ff_dim,
        max_seq_len=max(cfg.data.window_lengths) if cfg.data.window_lengths else 256,
        dropout=cfg.model.dropout,
    )

    MODEL_FACTORIES["fann.side_feature"] = lambda cfg: SideFeatureFANN(
        input_dim=cfg.window_length * 39,
        aux_dim=117,
        hidden_size=cfg.model.hidden_sizes[0] if cfg.model.hidden_sizes else 384,
        num_blocks=cfg.model.num_blocks,
        dropout=cfg.model.dropout,
    )
    MODEL_FACTORIES["fann.gated"] = lambda cfg: GatedFANN(
        window_dim=cfg.window_length * 39,
        aux_dim=117,
        wide_dim=cfg.model.hidden_sizes[0] if cfg.model.hidden_sizes else 256,
        deep_hidden=cfg.model.hidden_sizes[0] if cfg.model.hidden_sizes else 256,
        num_blocks=cfg.model.num_blocks,
        dropout=cfg.model.dropout,
    )

    def _build_calibration_head(cfg):
        upstream_key = f"{cfg.model.upstream_family}.{cfg.model.upstream_variant}"
        if upstream_key not in MODEL_FACTORIES:
            raise ValueError(f"Unknown upstream model: {upstream_key}")
        upstream = MODEL_FACTORIES[upstream_key](cfg)
        hidden_dim = cfg.model.hidden_sizes[0] if cfg.model.hidden_sizes else 64
        return ExtremeCalibrationHead(upstream_model=upstream, hidden_dim=hidden_dim)

    MODEL_FACTORIES["calibration.extreme_head"] = _build_calibration_head

    from src.models.fann.fusion import FusionFANN

    MODEL_FACTORIES["fann.fusion"] = lambda cfg: FusionFANN(
        input_dim=39 * len(cfg.model.upstream_experiments),
        hidden_dims=cfg.model.hidden_sizes if cfg.model.hidden_sizes else [128, 64],
    )


def get_model_factory(config):
    """Return a no-arg callable that creates the correct model."""
    _register_factories()
    key = f"{config.model.family}.{config.model.variant}"
    if key not in MODEL_FACTORIES:
        raise ValueError(
            f"Unknown model: {key}. Available: {list(MODEL_FACTORIES.keys())}"
        )
    return lambda: MODEL_FACTORIES[key](config)


def main():
    parser = argparse.ArgumentParser(description="Run a c5_LLN_AG_extreme_dl experiment")
    parser.add_argument("--config", required=True, help="Path to experiment YAML config")
    parser.add_argument("--artifacts-dir", default="artifacts", help="Artifacts output directory")
    parser.add_argument("--dataset", default=None, help="Path to c5_Matrix_binary.csv (auto-detected if omitted)")
    args = parser.parse_args()

    # Load config
    config = load_experiment_config(args.config)
    logger.info(f"Experiment: {config.experiment_id} — {config.description}")

    # Set seed
    set_global_seed(config.seed)
    logger.info(f"Seed: {config.seed}")

    # Load dataset
    if args.dataset:
        dataset_path = Path(args.dataset)
    else:
        dataset_path = Path(__file__).resolve().parent.parent / "data" / "raw" / "c5_Matrix_binary.csv"

    logger.info(f"Loading dataset: {dataset_path}")
    file_hash = compute_file_hash(dataset_path)
    if file_hash != EXPECTED_DATASET_HASH:
        logger.warning(f"Dataset hash mismatch! Expected {EXPECTED_DATASET_HASH}, got {file_hash}")
    dataset = load_binary_matrix(dataset_path)
    logger.info(f"Dataset: {dataset.num_events} events")

    # Create model factory
    _register_factories()
    model_factory = get_model_factory(config)

    # Determine if this is a fusion experiment
    is_fusion = (
        config.model.family == "fann"
        and config.model.variant == "fusion"
        and config.model.upstream_experiments
    )

    if is_fusion:
        # Build upstream configs for fusion trainer
        configs_dir = Path(args.config).resolve().parent.parent
        upstream_configs = []
        for exp_id in config.model.upstream_experiments:
            ucfg_path = configs_dir / "experiment" / f"{exp_id}.yaml"
            ucfg = load_experiment_config(ucfg_path)
            ukey = f"{ucfg.model.family}.{ucfg.model.variant}"
            ufactory = lambda c=ucfg, k=ukey: MODEL_FACTORIES[k](c)
            upstream_configs.append((exp_id, ucfg, ufactory))

        trainer = FusionTrainer(
            config=config,
            fusion_model_factory=model_factory,
            upstream_configs=upstream_configs,
            dataset=dataset,
            artifacts_dir=args.artifacts_dir,
        )
    else:
        trainer = WalkForwardTrainer(
            config=config,
            model_factory=model_factory,
            dataset=dataset,
            artifacts_dir=args.artifacts_dir,
        )

    logger.info("Starting walk-forward evaluation...")
    metrics = trainer.run()

    # Print summary
    print("\n" + "=" * 60)
    print(f"EXPERIMENT COMPLETE: {config.experiment_id}")
    print("=" * 60)
    for k in [10, 15, 20]:
        prefix = f"top_{k}"
        hr = metrics.get(f"{prefix}_hit_rate", 0)
        b01 = metrics.get(f"{prefix}_band_0_1", 0)
        b23 = metrics.get(f"{prefix}_band_2_3", 0)
        b45 = metrics.get(f"{prefix}_band_4_5", 0)
        es = metrics.get(f"{prefix}_extreme_score", 0)
        print(f"Top-{k}: hit_rate={hr:.4f}  band_0_1={b01:.4f}  band_2_3={b23:.4f}  band_4_5={b45:.4f}  extreme={es:.4f}")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
