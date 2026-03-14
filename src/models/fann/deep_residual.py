"""A2: Deep residual FANN with residual blocks (PRD Experiment B)."""
from __future__ import annotations

import torch
import torch.nn as nn

from src.utils.config import ExperimentConfig


class ResidualBlock(nn.Module):
    """Single residual block: Linear -> LayerNorm -> ReLU -> Dropout -> Linear -> add."""

    def __init__(self, dim: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class DeepResidualFANN(nn.Module):
    """Deep feedforward ANN with residual dense blocks.

    Architecture: Input projection -> N residual blocks -> Output head.

    Args:
        input_dim: Flattened input dimension (window_length * 39).
        hidden_size: Width of residual blocks. Default 384.
        num_blocks: Number of residual blocks. Default 4.
        dropout: Dropout probability. Default 0.3.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_size: int = 384,
        num_blocks: int = 4,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.Sequential(
            *[ResidualBlock(hidden_size, dropout) for _ in range(num_blocks)]
        )
        self.output_head = nn.Linear(hidden_size, 39)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Shape [batch, input_dim] flattened window.

        Returns:
            Shape [batch, 39] raw logits.
        """
        h = self.input_proj(x)
        h = self.blocks(h)
        return self.output_head(h)

    def fit(self, X: torch.Tensor, y: torch.Tensor, config: ExperimentConfig) -> None:
        pass

    def predict_logits(self, X: torch.Tensor) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            return self.forward(X)


def create_deep_residual_fann(config: ExperimentConfig) -> DeepResidualFANN:
    """Factory function for DeepResidualFANN from experiment config."""
    input_dim = config.window_length * 39
    return DeepResidualFANN(
        input_dim=input_dim,
        hidden_size=config.model.hidden_sizes[0] if config.model.hidden_sizes else 384,
        num_blocks=config.model.num_blocks,
        dropout=config.model.dropout,
    )
