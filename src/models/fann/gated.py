"""A4: Gated wide-and-deep FANN with side features (PRD Experiment D)."""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.fann.deep_residual import ResidualBlock
from src.utils.config import ExperimentConfig


class GatedFANN(nn.Module):
    """Gated architecture blending raw history with side features.

    Architecture:
        Wide path: Linear(W*39, wide_dim) on raw flattened window
        Deep path: Residual blocks on flattened window
        Gate: Linear(F, gate_dim) -> Sigmoid from side-feature vector
        Blend: gate * wide + (1 - gate) * deep
        Output: Linear(blend_dim, 39)

    Args:
        window_dim: W * 39 (flattened window dimension).
        aux_dim: Auxiliary feature dimension (default 117).
        wide_dim: Width of the wide path output.
        deep_hidden: Hidden size for the deep residual path.
        num_blocks: Number of residual blocks in the deep path.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        window_dim: int,
        aux_dim: int = 117,
        wide_dim: int = 256,
        deep_hidden: int = 256,
        num_blocks: int = 4,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        # Blend dim must match between wide and deep
        blend_dim = wide_dim

        # Wide path
        self.wide = nn.Sequential(
            nn.Linear(window_dim, wide_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Deep path: project + residual blocks + project to blend_dim
        self.deep_proj = nn.Sequential(
            nn.Linear(window_dim, deep_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.deep_blocks = nn.Sequential(
            *[ResidualBlock(deep_hidden, dropout) for _ in range(num_blocks)]
        )
        self.deep_out = nn.Linear(deep_hidden, blend_dim)

        # Gate from side features
        self.gate = nn.Sequential(
            nn.Linear(aux_dim, blend_dim),
            nn.Sigmoid(),
        )

        # Output head
        self.output_head = nn.Linear(blend_dim, 39)

    def forward(self, x: torch.Tensor, aux: torch.Tensor | None = None) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Shape [batch, W*39 + F] concatenated window + aux features.
                If aux is None, the last 117 dims are treated as aux features.
            aux: Optional separate aux tensor. If provided, x is just the window.

        Returns:
            Shape [batch, 39] raw logits.
        """
        if aux is not None:
            window = x
            side = aux
        else:
            # Split concatenated input
            window = x[:, :-117]
            side = x[:, -117:]

        wide_out = self.wide(window)

        deep_h = self.deep_proj(window)
        deep_h = self.deep_blocks(deep_h)
        deep_out = self.deep_out(deep_h)

        g = self.gate(side)
        blended = g * wide_out + (1 - g) * deep_out

        return self.output_head(blended)

    def fit(self, X: torch.Tensor, y: torch.Tensor, config: ExperimentConfig) -> None:
        pass

    def predict_logits(self, X: torch.Tensor) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            return self.forward(X)
