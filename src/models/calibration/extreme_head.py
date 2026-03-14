"""H: Extreme-aware calibration head for re-ranking boundary cases (PRD Experiment H)."""
from __future__ import annotations

import torch
import torch.nn as nn

from src.utils.config import ExperimentConfig


class BandClassificationHead(nn.Module):
    """Small MLP that classifies 39-dim logits into 3 extreme bands.

    Used as the auxiliary head in the extreme-band loss.
    Maps [batch, 39] -> [batch, 3] band class logits.
    """

    def __init__(self, input_dim: int = 39, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ExtremeCalibrationHead(nn.Module):
    """Lightweight calibration head that re-ranks logits from a frozen upstream model.

    Architecture:
        - Upstream model is frozen (no gradient flow)
        - Re-ranker: Linear(39, 64) -> ReLU -> Linear(64, 39) for adjusted logits
        - Band head: Linear(64, 3) for band classification (shared hidden layer)

    Forward returns both the re-ranked 39-logit vector and the 3-class band logits.

    Args:
        upstream_model: Frozen nn.Module that produces [batch, 39] logits.
        hidden_dim: Hidden layer dimension.
    """

    def __init__(
        self,
        upstream_model: nn.Module,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self._upstream = upstream_model
        # Freeze upstream parameters
        for param in self._upstream.parameters():
            param.requires_grad = False

        self.shared = nn.Sequential(
            nn.Linear(39, hidden_dim),
            nn.ReLU(),
        )
        self.reranker = nn.Linear(hidden_dim, 39)
        self.band_head = nn.Linear(hidden_dim, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning re-ranked logits.

        Args:
            x: Input tensor for the upstream model (shape depends on upstream).

        Returns:
            Re-ranked logits [batch, 39].
        """
        with torch.no_grad():
            upstream_logits = self._upstream(x)

        h = self.shared(upstream_logits)
        return self.reranker(h)

    def predict_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Return re-ranked logits for evaluation."""
        self.eval()
        with torch.no_grad():
            return self.forward(x)

    def get_band_head_module(self) -> nn.Module:
        """Return a module mapping [batch, 39] -> [batch, 3] for use in extreme_band_loss.

        This wraps shared + band_head into a single callable.
        """
        return _BandHeadWrapper(self.shared, self.band_head)

    def fit(self, X: torch.Tensor, y: torch.Tensor, config: ExperimentConfig) -> None:
        pass


class _BandHeadWrapper(nn.Module):
    """Wraps shared hidden + band classifier into a single [39] -> [3] module."""

    def __init__(self, shared: nn.Module, band_head: nn.Module) -> None:
        super().__init__()
        self.shared = shared
        self.band_head = band_head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.band_head(self.shared(x))


def create_extreme_calibration_head(
    upstream_model: nn.Module,
    config: ExperimentConfig,
) -> ExtremeCalibrationHead:
    """Factory function for ExtremeCalibrationHead."""
    hidden_dim = config.model.hidden_sizes[0] if config.model.hidden_sizes else 64
    return ExtremeCalibrationHead(
        upstream_model=upstream_model,
        hidden_dim=hidden_dim,
    )
