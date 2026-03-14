"""B1: Temporal Convolutional Network on ordered event windows (PRD Experiment E)."""
from __future__ import annotations

import torch
import torch.nn as nn

from src.utils.config import ExperimentConfig


class CausalConv1dBlock(nn.Module):
    """Single causal dilated convolution block with residual connection.

    Applies left-padding to ensure causality — no future leakage within
    the convolution. Output length equals input length.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        # 1x1 conv for residual when channel dims differ
        self.residual = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Shape [batch, channels, seq_len].

        Returns:
            Shape [batch, out_channels, seq_len].
        """
        # Causal padding on the left
        out = nn.functional.pad(x, (self.padding, 0))
        out = self.relu(self.bn1(self.conv1(out)))
        out = self.dropout(out)

        out = nn.functional.pad(out, (self.padding, 0))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.dropout(out)

        res = self.residual(x)
        return out + res


class TCN(nn.Module):
    """Temporal Convolutional Network for binary event sequence prediction.

    Architecture: Stack of dilated causal 1D convolution blocks, followed
    by extraction of the final time step and a linear output head.

    Args:
        input_channels: Number of input features per time step (39).
        channel_sizes: List of output channels for each block.
        kernel_size: Convolution kernel size.
        dilations: List of dilation factors for each block.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        input_channels: int = 39,
        channel_sizes: list[int] | None = None,
        kernel_size: int = 3,
        dilations: list[int] | None = None,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if channel_sizes is None:
            channel_sizes = [64, 64, 64, 64, 64]
        if dilations is None:
            dilations = [1, 2, 4, 8, 16]

        blocks: list[nn.Module] = []
        in_ch = input_channels
        for out_ch, dil in zip(channel_sizes, dilations):
            blocks.append(CausalConv1dBlock(in_ch, out_ch, kernel_size, dil, dropout))
            in_ch = out_ch
        self.network = nn.Sequential(*blocks)
        self.output_head = nn.Linear(channel_sizes[-1], 39)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Shape [batch, seq_len, 39] (time-major sequence).

        Returns:
            Shape [batch, 39] raw logits.
        """
        # Conv1d expects [batch, channels, seq_len]
        h = x.permute(0, 2, 1)
        h = self.network(h)
        # Take final time step
        h = h[:, :, -1]
        return self.output_head(h)

    def fit(self, X: torch.Tensor, y: torch.Tensor, config: ExperimentConfig) -> None:
        pass

    def predict_logits(self, X: torch.Tensor) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            return self.forward(X)


def create_tcn(config: ExperimentConfig) -> TCN:
    """Factory function for TCN from experiment config."""
    return TCN(
        input_channels=39,
        channel_sizes=config.model.channel_sizes,
        kernel_size=config.model.kernel_size,
        dilations=config.model.dilations,
        dropout=config.model.dropout,
    )
