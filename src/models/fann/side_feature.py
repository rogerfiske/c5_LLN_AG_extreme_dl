"""A3: Deep residual FANN with auxiliary side features (PRD Experiment C)."""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.fann.deep_residual import ResidualBlock
from src.utils.config import ExperimentConfig


class SideFeatureFANN(nn.Module):
    """FANN that concatenates flattened event windows with auxiliary features.

    Architecture is identical to DeepResidualFANN but with expanded input_dim
    to accommodate the side-feature vector.

    Input: concatenation of flattened window [W * 39] and side-feature vector [F].

    Args:
        input_dim: W * 39 (flattened window only, before side features).
        aux_dim: Auxiliary feature dimension (default 117 = 39 * 3).
        hidden_size: Width of residual blocks.
        num_blocks: Number of residual blocks.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        input_dim: int,
        aux_dim: int = 117,
        hidden_size: int = 384,
        num_blocks: int = 4,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        total_input = input_dim + aux_dim
        self.input_proj = nn.Sequential(
            nn.Linear(total_input, hidden_size),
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
            x: Shape [batch, W*39 + F] concatenated flattened window + aux features.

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
