"""Tail fusion FANN that combines logits from multiple upstream models (PRD Experiment G)."""
from __future__ import annotations

import torch
import torch.nn as nn


class FusionFANN(nn.Module):
    """Small-capacity dense ANN for late fusion of upstream model logits.

    Architecture: Linear(input_dim, 128) -> ReLU -> Linear(128, 64) -> ReLU -> Linear(64, 39).

    Args:
        input_dim: Total dimension of concatenated upstream logits (39 * n_upstream).
        hidden_dims: List of hidden layer sizes. Default [128, 64].
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int] | None = None,
    ) -> None:
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64]

        layers: list[nn.Module] = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev_dim, h), nn.ReLU()])
            prev_dim = h
        layers.append(nn.Linear(prev_dim, 39))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Shape [batch, input_dim] concatenated upstream logits.

        Returns:
            Shape [batch, 39] raw logits.
        """
        return self.net(x)

    def predict_logits(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            return self.forward(x)
