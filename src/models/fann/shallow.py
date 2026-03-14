"""A1: Shallow FANN baseline on flattened rolling windows (PRD Experiment A)."""
from __future__ import annotations

import torch
import torch.nn as nn

from src.training.losses import combined_loss
from src.utils.config import ExperimentConfig


class ShallowFANN(nn.Module):
    """Shallow feedforward ANN: Linear-ReLU-Dropout x2 -> Linear(39).

    Args:
        input_dim: Flattened input dimension (window_length * 39).
        hidden_sizes: List of hidden layer sizes. Default [512, 256].
        dropout: Dropout probability. Default 0.3.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_sizes: list[int] | None = None,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if hidden_sizes is None:
            hidden_sizes = [512, 256]

        layers: list[nn.Module] = []
        prev_dim = input_dim
        for h in hidden_sizes:
            layers.extend([
                nn.Linear(prev_dim, h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = h
        layers.append(nn.Linear(prev_dim, 39))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Shape [batch, input_dim] flattened window.

        Returns:
            Shape [batch, 39] raw logits.
        """
        return self.network(x)

    def fit(self, X: torch.Tensor, y: torch.Tensor, config: ExperimentConfig) -> None:
        """Train the model (called by WalkForwardTrainer)."""
        # Actual training logic is in the trainer (Story 2.6)
        pass

    def predict_logits(self, X: torch.Tensor) -> torch.Tensor:
        """Produce raw logits."""
        self.eval()
        with torch.no_grad():
            return self.forward(X)


def create_shallow_fann(config: ExperimentConfig) -> ShallowFANN:
    """Factory function for ShallowFANN from experiment config."""
    input_dim = config.window_length * 39
    return ShallowFANN(
        input_dim=input_dim,
        hidden_sizes=config.model.hidden_sizes,
        dropout=config.model.dropout,
    )
