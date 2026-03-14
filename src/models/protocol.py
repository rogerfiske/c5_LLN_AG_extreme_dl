"""PredictionModel protocol — the common interface all model families implement."""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch

from src.utils.config import ExperimentConfig


@runtime_checkable
class PredictionModel(Protocol):
    """Protocol that every model in the project must implement.

    All models output 39 raw logits. Ranking and threshold decisions
    happen downstream in the evaluation layer.
    """

    def fit(self, X: torch.Tensor, y: torch.Tensor, config: ExperimentConfig) -> None:
        """Train the model on the provided data.

        Args:
            X: Input tensor (shape depends on model family).
            y: Target tensor, shape [batch, 39].
            config: Full experiment configuration.
        """
        ...

    def predict_logits(self, X: torch.Tensor) -> torch.Tensor:
        """Produce 39 raw logits per sample.

        Args:
            X: Input tensor.

        Returns:
            Tensor of shape [batch, 39] (raw logits, no sigmoid/softmax).
        """
        ...

    def state_dict(self) -> dict:
        """Return serializable model state for checkpointing."""
        ...

    def load_state_dict(self, state: dict) -> None:
        """Restore model from a previously saved state dict."""
        ...


class RandomBaselineModel:
    """Random baseline model for pipeline validation.

    Outputs uniform noise — used to verify the walk-forward harness
    works end-to-end before real models are available.
    """

    def fit(self, X: torch.Tensor, y: torch.Tensor, config: ExperimentConfig | None = None) -> None:
        pass

    def predict_logits(self, X: torch.Tensor) -> torch.Tensor:
        if X.dim() == 1:
            return torch.randn(39)
        return torch.randn(X.shape[0], 39)

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state: dict) -> None:
        pass
