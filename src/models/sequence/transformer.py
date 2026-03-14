"""B2: Transformer encoder on ordered event windows (PRD Experiment F)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from src.utils.config import ExperimentConfig


class LearnedPositionalEncoding(nn.Module):
    """Learned positional encoding for sequence positions."""

    def __init__(self, max_len: int, model_dim: int) -> None:
        super().__init__()
        self.encoding = nn.Embedding(max_len, model_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input.

        Args:
            x: Shape [batch, seq_len, model_dim].

        Returns:
            Shape [batch, seq_len, model_dim] with position encoding added.
        """
        seq_len = x.shape[1]
        positions = torch.arange(seq_len, device=x.device)
        return x + self.encoding(positions).unsqueeze(0)


class TransformerPredictor(nn.Module):
    """Transformer encoder for binary event sequence prediction.

    Architecture: Input projection + learned positional encoding,
    standard TransformerEncoder with causal attention mask,
    mean-pool over sequence, linear output head.

    Args:
        input_dim: Features per time step (39).
        model_dim: Internal model dimension.
        num_heads: Number of attention heads.
        num_layers: Number of Transformer encoder layers.
        ff_dim: Feedforward dimension in encoder layers.
        max_seq_len: Maximum supported sequence length.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        input_dim: int = 39,
        model_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 4,
        ff_dim: int = 256,
        max_seq_len: int = 256,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_dim, model_dim)
        self.pos_encoding = LearnedPositionalEncoding(max_seq_len, model_dim)
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_head = nn.Linear(model_dim, 39)

    def _generate_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Generate causal attention mask preventing future position attention."""
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        return mask.masked_fill(mask == 1, float("-inf"))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Shape [batch, seq_len, 39] (time-major sequence).

        Returns:
            Shape [batch, 39] raw logits.
        """
        h = self.input_proj(x)
        h = self.pos_encoding(h)
        h = self.dropout(h)

        causal_mask = self._generate_causal_mask(h.shape[1], h.device)
        h = self.encoder(h, mask=causal_mask)

        # Mean-pool over sequence
        h = h.mean(dim=1)
        return self.output_head(h)

    def fit(self, X: torch.Tensor, y: torch.Tensor, config: ExperimentConfig) -> None:
        pass

    def predict_logits(self, X: torch.Tensor) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            return self.forward(X)


def create_transformer(config: ExperimentConfig) -> TransformerPredictor:
    """Factory function for TransformerPredictor from experiment config."""
    return TransformerPredictor(
        input_dim=39,
        model_dim=config.model.model_dim,
        num_heads=config.model.num_heads,
        num_layers=config.model.num_blocks,
        ff_dim=config.model.ff_dim,
        max_seq_len=max(config.data.window_lengths) if config.data.window_lengths else 256,
        dropout=config.model.dropout,
    )
