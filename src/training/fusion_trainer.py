"""Walk-forward fusion trainer that combines upstream model logits."""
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
from src.utils.config import ExperimentConfig, load_experiment_config
from src.utils.reproducibility import LeakageGuard, get_git_sha

logger = logging.getLogger(__name__)

_AUX_VARIANTS = {"side_feature", "gated"}


class FusionTrainer:
    """Walk-forward trainer for fusion models that combine upstream model logits.

    At each retrain interval:
      1. Loads upstream models from their latest walk-forward checkpoints.
      2. Generates upstream logit features for the training window.
      3. Trains the fusion model on concatenated logit features.

    At each prediction step:
      1. Generates upstream logit predictions for the current event.
      2. Feeds concatenated logits through the fusion model.

    Args:
        config: Fusion experiment configuration.
        fusion_model_factory: Callable that returns a fresh fusion model.
        upstream_configs: List of (experiment_id, ExperimentConfig, model_factory) tuples.
        dataset: Loaded BinaryDataset.
        artifacts_dir: Root artifacts directory.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        fusion_model_factory: Callable,
        upstream_configs: list[tuple[str, ExperimentConfig, Callable]],
        dataset: BinaryDataset,
        artifacts_dir: str | Path = "artifacts",
    ) -> None:
        self._config = config
        self._fusion_factory = fusion_model_factory
        self._dataset = dataset
        self._artifacts_dir = Path(artifacts_dir)
        self._reporter = ExperimentReporter(self._artifacts_dir)
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._upstream_info = [
            {"experiment_id": exp_id, "config": ucfg, "factory": ufactory}
            for exp_id, ucfg, ufactory in upstream_configs
        ]

    def _find_latest_checkpoint(self, experiment_id: str, max_t: int) -> Path | None:
        """Find the most recent checkpoint at or before max_t."""
        ckpt_base = self._artifacts_dir / "checkpoints" / experiment_id
        if not ckpt_base.exists():
            return None

        best_t = -1
        best_path = None
        for fold_dir in ckpt_base.iterdir():
            if fold_dir.is_dir() and fold_dir.name.startswith("fold_"):
                fold_t = int(fold_dir.name.split("_")[1])
                if fold_t <= max_t and fold_t > best_t:
                    model_path = fold_dir / "model.pt"
                    if model_path.exists():
                        best_t = fold_t
                        best_path = model_path
        return best_path

    def _load_upstream_model(self, info: dict, max_t: int) -> nn.Module:
        """Load an upstream model from the latest available checkpoint."""
        model = info["factory"]()
        if isinstance(model, nn.Module):
            ckpt_path = self._find_latest_checkpoint(info["experiment_id"], max_t)
            if ckpt_path is not None:
                state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                model.load_state_dict(state)
                logger.debug(
                    f"Loaded checkpoint for {info['experiment_id']} from {ckpt_path}"
                )
            else:
                logger.warning(
                    f"No checkpoint found for {info['experiment_id']} at t<={max_t}"
                )
            model = model.to(self._device)
            model.eval()
            for p in model.parameters():
                p.requires_grad = False
        return model

    def _get_upstream_input_family(self, info: dict) -> str:
        ucfg = info["config"]
        if ucfg.model.family == "calibration" and ucfg.model.upstream_family:
            return ucfg.model.upstream_family
        return ucfg.model.family

    def _needs_aux(self, info: dict) -> bool:
        return info["config"].model.variant in _AUX_VARIANTS

    def _build_upstream_input(
        self,
        info: dict,
        builder: WindowBuilder,
        aux_builder: AuxiliaryFeatureBuilder | None,
        t: int,
    ) -> torch.Tensor:
        """Build input tensor for a single upstream model at event t."""
        family = self._get_upstream_input_family(info)
        wl = info["config"].window_length

        if family == "sequence":
            return builder.build_sequence(t, wl)

        flat = builder.build_flattened(t, wl)
        if self._needs_aux(info) and aux_builder is not None:
            aux = aux_builder.compute_features(t)
            return torch.cat([flat, aux], dim=0)
        return flat

    def _generate_upstream_logits_single(
        self,
        upstream_models: list[nn.Module],
        builder: WindowBuilder,
        aux_builder: AuxiliaryFeatureBuilder | None,
        t: int,
    ) -> torch.Tensor:
        """Generate concatenated logits from all upstream models for a single event."""
        parts = []
        for model, info in zip(upstream_models, self._upstream_info):
            x = self._build_upstream_input(info, builder, aux_builder, t)
            x = x.unsqueeze(0).to(self._device)
            with torch.no_grad():
                logits = model(x)
            if logits.dim() == 2:
                logits = logits.squeeze(0)
            parts.append(logits.cpu())
        return torch.cat(parts, dim=0)

    def _generate_upstream_logits_batch(
        self,
        upstream_models: list[nn.Module],
        builder: WindowBuilder,
        aux_builder: AuxiliaryFeatureBuilder | None,
        event_indices: range,
        batch_size: int = 512,
    ) -> torch.Tensor:
        """Generate concatenated logits for a range of events (mini-batched)."""
        indices_list = list(event_indices)
        all_model_logits = []

        for model, info in zip(upstream_models, self._upstream_info):
            model_logits_parts = []
            for start in range(0, len(indices_list), batch_size):
                batch_indices = indices_list[start : start + batch_size]
                inputs = [
                    self._build_upstream_input(info, builder, aux_builder, t)
                    for t in batch_indices
                ]
                X = torch.stack(inputs).to(self._device)
                with torch.no_grad():
                    logits = model(X)
                model_logits_parts.append(logits.cpu())
            all_model_logits.append(torch.cat(model_logits_parts, dim=0))

        # Concatenate along feature dim: [N, 39*n_upstream]
        return torch.cat(all_model_logits, dim=1)

    def run(self) -> dict:
        """Execute the fusion walk-forward evaluation loop."""
        cfg = self._config
        n_events = self._dataset.num_events
        holdout_size = cfg.data.holdout_size
        retrain_interval = cfg.data.retrain_interval
        window_length = cfg.window_length

        holdout_start = n_events - holdout_size
        min_window = max(
            info["config"].window_length for info in self._upstream_info
        )
        if holdout_start < cfg.data.min_train_events + min_window:
            raise ValueError("Not enough training data for fusion walk-forward.")

        fusion_model = self._fusion_factory()
        if isinstance(fusion_model, nn.Module):
            fusion_model = fusion_model.to(self._device)

        all_logits: list[torch.Tensor] = []
        all_targets: list[torch.Tensor] = []
        all_dates: list = []
        steps_since_retrain = retrain_interval
        upstream_models = None

        for t in tqdm(
            range(holdout_start, n_events),
            desc=f"Walk-forward [{cfg.experiment_id}]",
        ):
            if steps_since_retrain >= retrain_interval:
                # Load/reload upstream models with latest checkpoints.
                # Use max_t=t because checkpoint at fold_t was trained on
                # data[:t-1], so it's safe for predicting event t.
                upstream_models = [
                    self._load_upstream_model(info, t)
                    for info in self._upstream_info
                ]

                # Train fusion model on upstream logit features
                self._train_fusion(fusion_model, upstream_models, t, window_length)
                steps_since_retrain = 0

                # Save fusion checkpoint
                if isinstance(fusion_model, nn.Module):
                    ckpt_dir = (
                        self._artifacts_dir
                        / "checkpoints"
                        / cfg.experiment_id
                        / f"fold_{t}"
                    )
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(fusion_model.state_dict(), ckpt_dir / "model.pt")

            # Predict for event t
            guard = LeakageGuard(max_index=t - 1)
            builder = WindowBuilder(
                self._dataset.binary_matrix,
                max_index=t,
                leakage_guard=guard,
            )
            any_aux = any(self._needs_aux(info) for info in self._upstream_info)
            aux_builder = None
            if any_aux:
                aux_builder = AuxiliaryFeatureBuilder(
                    self._dataset.binary_matrix,
                    max_index=t,
                    leakage_guard=guard,
                )

            fusion_input = self._generate_upstream_logits_single(
                upstream_models, builder, aux_builder, t
            )
            fusion_input = fusion_input.unsqueeze(0).to(self._device)

            if isinstance(fusion_model, nn.Module):
                fusion_model.eval()
            with torch.no_grad():
                logits = fusion_model(fusion_input)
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

    _MAX_FUSION_TRAIN_EVENTS = 2000

    def _train_fusion(
        self,
        fusion_model: nn.Module,
        upstream_models: list[nn.Module],
        current_t: int,
        window_length: int,
    ) -> None:
        """Train the fusion model on upstream logit features.

        Caps training data to the most recent _MAX_FUSION_TRAIN_EVENTS events
        to keep upstream logit generation tractable.
        """
        cfg = self._config
        min_window = max(
            info["config"].window_length for info in self._upstream_info
        )
        train_end = current_t
        train_start = max(min_window, train_end - self._MAX_FUSION_TRAIN_EVENTS)

        if train_end - train_start < 10:
            return

        # Build window/aux builders for training data
        guard = LeakageGuard(max_index=current_t - 1)
        builder = WindowBuilder(
            self._dataset.binary_matrix,
            max_index=current_t,
            leakage_guard=guard,
        )
        any_aux = any(self._needs_aux(info) for info in self._upstream_info)
        aux_builder = None
        if any_aux:
            aux_builder = AuxiliaryFeatureBuilder(
                self._dataset.binary_matrix,
                max_index=current_t,
                leakage_guard=guard,
            )

        # Generate upstream logit features for all training events (batched)
        event_range = range(train_start, train_end)
        X_fusion = self._generate_upstream_logits_batch(
            upstream_models, builder, aux_builder, event_range
        )

        # Build targets
        y_list = [builder.get_target(i) for i in event_range]
        y_all = torch.stack(y_list)

        # Chronological validation split: last 10%
        n_total = X_fusion.shape[0]
        n_val = max(1, n_total // 10)
        n_train = n_total - n_val

        X_train = X_fusion[:n_train].to(self._device)
        y_train = y_all[:n_train].to(self._device)
        X_val = X_fusion[n_train:].to(self._device)
        y_val = y_all[n_train:].to(self._device)

        # DataLoader (chronological order)
        train_ds = TensorDataset(X_train, y_train)
        train_loader = DataLoader(
            train_ds, batch_size=cfg.train.batch_size, shuffle=False
        )

        # Optimizer
        trainable_params = [p for p in fusion_model.parameters() if p.requires_grad]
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

        loss_weights = cfg.train.loss_weights

        # Training loop with early stopping
        best_val_loss = float("inf")
        patience_counter = 0
        best_state = None

        fusion_model.train()
        for epoch in range(cfg.train.max_epochs):
            epoch_loss = 0.0
            n_batches = 0
            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()
                logits = fusion_model(X_batch)
                loss = combined_loss(
                    logits,
                    y_batch,
                    loss_weights,
                    pos_weight=cfg.train.pos_weight,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    trainable_params, cfg.train.gradient_clip_norm
                )
                optimizer.step()
                scheduler.step()
                epoch_loss += loss.item()
                n_batches += 1

            # Validation pass
            fusion_model.eval()
            with torch.no_grad():
                val_logits = fusion_model(X_val)
                val_loss = combined_loss(
                    val_logits,
                    y_val,
                    loss_weights,
                    pos_weight=cfg.train.pos_weight,
                ).item()
            fusion_model.train()

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_state = {
                    k: v.cpu().clone() for k, v in fusion_model.state_dict().items()
                }
            else:
                patience_counter += 1
                if patience_counter >= cfg.train.early_stopping_patience:
                    logger.debug(
                        f"Fusion early stopping at epoch {epoch + 1}, "
                        f"best val loss: {best_val_loss:.6f}"
                    )
                    break

        # Restore best model
        if best_state is not None:
            fusion_model.load_state_dict(best_state)
            fusion_model.to(self._device)
