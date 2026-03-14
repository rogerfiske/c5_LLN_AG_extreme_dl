"""Walk-forward training loop with temporal leakage prevention."""
from __future__ import annotations

import dataclasses
import logging
import math
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.data.auxiliary_features import AuxiliaryFeatureBuilder
from src.data.loader import BinaryDataset
from src.data.windows import WindowBuilder
from src.evaluation.metrics import compute_all_metrics, compute_band_distribution
from src.evaluation.reporter import ExperimentReporter
from src.training.losses import combined_loss
from src.utils.config import ExperimentConfig
from src.utils.reproducibility import LeakageGuard, get_git_sha

logger = logging.getLogger(__name__)

# Variants that require auxiliary features concatenated with the flattened window
_AUX_VARIANTS = {"side_feature", "gated"}


class WalkForwardTrainer:
    """Walk-forward expanding window trainer with strict temporal controls.

    Args:
        config: Experiment configuration.
        model_factory: Callable that returns a fresh model instance.
        dataset: Loaded BinaryDataset.
        artifacts_dir: Root artifacts directory.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        model_factory: Callable,
        dataset: BinaryDataset,
        artifacts_dir: str | Path = "artifacts",
    ) -> None:
        self._config = config
        self._model_factory = model_factory
        self._dataset = dataset
        self._artifacts_dir = Path(artifacts_dir)
        self._reporter = ExperimentReporter(self._artifacts_dir)
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _get_input_family(self) -> str:
        """Determine the input format family.

        For calibration models, the input format is determined by the upstream model.
        """
        cfg = self._config
        if cfg.model.family == "calibration" and cfg.model.upstream_family:
            return cfg.model.upstream_family
        return cfg.model.family

    def _needs_aux_features(self) -> bool:
        """Check if the model variant requires auxiliary side features."""
        return self._config.model.variant in _AUX_VARIANTS

    def _get_band_head(self, model) -> nn.Module | None:
        """Get the band classification head from a model, if available."""
        if hasattr(model, "get_band_head_module"):
            return model.get_band_head_module()
        return None

    def _build_input(
        self,
        builder: WindowBuilder,
        aux_builder: AuxiliaryFeatureBuilder | None,
        t: int,
        window_length: int,
    ) -> torch.Tensor:
        """Build the model input tensor for prediction at event t.

        For standard FANN: flattened window [W*39].
        For side-feature/gated FANN: flattened window + aux features [W*39 + 117].
        For sequence models: sequence window [W, 39].
        """
        input_family = self._get_input_family()

        if input_family == "sequence":
            return builder.build_sequence(t, window_length)

        flat = builder.build_flattened(t, window_length)
        if self._needs_aux_features() and aux_builder is not None:
            aux = aux_builder.compute_features(t)
            return torch.cat([flat, aux], dim=0)
        return flat

    def run(self) -> dict:
        """Execute the full walk-forward evaluation loop.

        Returns:
            Dict of aggregated metrics across the holdout region.
        """
        cfg = self._config
        n_events = self._dataset.num_events
        holdout_size = cfg.data.holdout_size
        retrain_interval = cfg.data.retrain_interval
        window_length = cfg.window_length

        # Holdout region: last holdout_size events
        holdout_start = n_events - holdout_size
        if holdout_start < cfg.data.min_train_events + window_length:
            raise ValueError(
                f"Not enough training data. Need at least "
                f"{cfg.data.min_train_events + window_length} events before holdout, "
                f"but holdout starts at index {holdout_start}."
            )

        model = self._model_factory()
        if isinstance(model, nn.Module):
            model = model.to(self._device)

        all_logits: list[torch.Tensor] = []
        all_targets: list[torch.Tensor] = []
        all_dates: list = []
        steps_since_retrain = retrain_interval  # Force initial training

        for t in tqdm(range(holdout_start, n_events), desc=f"Walk-forward [{cfg.experiment_id}]"):
            # Retrain if interval reached
            if steps_since_retrain >= retrain_interval:
                guard = LeakageGuard(max_index=t - 1)
                builder = WindowBuilder(
                    self._dataset.binary_matrix,
                    max_index=t,
                    leakage_guard=guard,
                )
                self._train_model(model, builder, t, window_length)
                steps_since_retrain = 0

                # Save checkpoint
                if isinstance(model, nn.Module):
                    ckpt_dir = self._artifacts_dir / "checkpoints" / cfg.experiment_id / f"fold_{t}"
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(model.state_dict(), ckpt_dir / "model.pt")

            # Predict for event t
            guard = LeakageGuard(max_index=t - 1)
            builder = WindowBuilder(
                self._dataset.binary_matrix,
                max_index=t,
                leakage_guard=guard,
            )
            aux_builder = None
            if self._needs_aux_features():
                aux_builder = AuxiliaryFeatureBuilder(
                    self._dataset.binary_matrix,
                    max_index=t,
                    leakage_guard=guard,
                )

            x = self._build_input(builder, aux_builder, t, window_length)
            x = x.unsqueeze(0).to(self._device)

            if isinstance(model, nn.Module):
                model.eval()
            with torch.no_grad():
                logits = model.predict_logits(x)
            if logits.dim() == 2:
                logits = logits.squeeze(0)

            target = builder.get_target(t)

            all_logits.append(logits.cpu())
            all_targets.append(target)
            all_dates.append(self._dataset.dates[t])
            steps_since_retrain += 1

        # Compute metrics
        metrics = compute_all_metrics(all_logits, all_targets)

        # Save outputs
        config_snapshot = dataclasses.asdict(self._config)
        self._reporter.save_metrics(cfg.experiment_id, metrics)
        self._reporter.save_predictions(
            cfg.experiment_id, all_logits, all_targets, all_dates
        )

        miss_counts_20 = metrics.get("top_20_miss_counts", [])
        if miss_counts_20:
            band_dist = compute_band_distribution(miss_counts_20)
            self._reporter.save_band_distribution(cfg.experiment_id, band_dist)

        self._reporter.save_summary(cfg.experiment_id, metrics)
        self._reporter.append_run_manifest(
            experiment_id=cfg.experiment_id,
            config_snapshot=config_snapshot,
            seed=cfg.seed,
            git_sha=get_git_sha(),
            status="completed",
        )

        return metrics

    def _train_model(
        self,
        model,
        builder: WindowBuilder,
        current_t: int,
        window_length: int,
    ) -> None:
        """Train or retrain the model on data up to current_t.

        Uses AdamW optimizer, cosine annealing scheduler, gradient clipping,
        and early stopping on a chronological validation split.
        """
        cfg = self._config
        train_start = window_length
        train_end = current_t

        if train_end - train_start < 10:
            return

        # Build auxiliary feature builder if needed
        aux_builder = None
        if self._needs_aux_features():
            guard = LeakageGuard(max_index=current_t - 1)
            aux_builder = AuxiliaryFeatureBuilder(
                self._dataset.binary_matrix,
                max_index=current_t,
                leakage_guard=guard,
            )

        # Build all training windows
        X_list = []
        y_list = []
        for i in range(train_start, train_end):
            x = self._build_input(builder, aux_builder, i, window_length)
            y = builder.get_target(i)
            X_list.append(x)
            y_list.append(y)

        X_all = torch.stack(X_list)
        y_all = torch.stack(y_list)

        # If model is not an nn.Module (e.g. RandomBaseline), just call fit
        if not isinstance(model, nn.Module):
            model.fit(X_all, y_all, cfg)
            return

        # Chronological validation split: last 10%
        n_total = X_all.shape[0]
        n_val = max(1, n_total // 10)
        n_train = n_total - n_val

        X_train, y_train = X_all[:n_train], y_all[:n_train]
        X_val, y_val = X_all[n_train:], y_all[n_train:]

        # Move to device
        X_train = X_train.to(self._device)
        y_train = y_train.to(self._device)
        X_val = X_val.to(self._device)
        y_val = y_val.to(self._device)

        # DataLoader (chronological order, no shuffle)
        train_ds = TensorDataset(X_train, y_train)
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.train.batch_size,
            shuffle=False,
        )

        # Collect trainable parameters
        trainable_params = [p for p in model.parameters() if p.requires_grad]

        # Detect or create band head for extreme loss
        band_head = self._get_band_head(model)
        loss_weights = cfg.train.loss_weights
        if loss_weights.get("extreme", 0.0) > 0 and band_head is None:
            band_head = nn.Sequential(
                nn.Linear(39, 64), nn.ReLU(), nn.Linear(64, 3)
            ).to(self._device)
            trainable_params = trainable_params + list(band_head.parameters())

        # Optimizer: train all collected parameters
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=cfg.train.lr,
            weight_decay=cfg.train.weight_decay,
        )
        steps_per_epoch = math.ceil(n_train / cfg.train.batch_size)
        total_steps = steps_per_epoch * cfg.train.max_epochs
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps
        )

        # Training loop with early stopping
        best_val_loss = float("inf")
        patience_counter = 0

        model.train()
        for epoch in range(cfg.train.max_epochs):
            # Training pass
            epoch_loss = 0.0
            n_batches = 0
            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()
                logits = model(X_batch)
                loss = combined_loss(
                    logits, y_batch, loss_weights,
                    pos_weight=cfg.train.pos_weight,
                    band_head=band_head,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    trainable_params, cfg.train.gradient_clip_norm
                )
                optimizer.step()
                scheduler.step()
                epoch_loss += loss.item()
                n_batches += 1

            avg_train_loss = epoch_loss / max(n_batches, 1)

            # Validation pass
            model.eval()
            with torch.no_grad():
                val_logits = model(X_val)
                val_loss = combined_loss(
                    val_logits, y_val, loss_weights,
                    pos_weight=cfg.train.pos_weight,
                ).item()
            model.train()

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= cfg.train.early_stopping_patience:
                    logger.debug(
                        f"Early stopping at epoch {epoch + 1}, "
                        f"best val loss: {best_val_loss:.6f}"
                    )
                    break

        # Restore best model
        if best_val_loss < float("inf"):
            model.load_state_dict(best_state)
            model.to(self._device)
