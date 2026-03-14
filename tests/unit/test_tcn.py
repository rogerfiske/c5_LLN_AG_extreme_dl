"""Tests for src/models/sequence/tcn.py."""
from __future__ import annotations

import torch

from src.models.sequence.tcn import CausalConv1dBlock, TCN


class TestCausalConv1dBlock:
    def test_output_shape(self):
        block = CausalConv1dBlock(in_channels=39, out_channels=64, kernel_size=3, dilation=1)
        x = torch.randn(4, 39, 32)  # [batch, channels, seq_len]
        out = block(x)
        assert out.shape == (4, 64, 32)

    def test_preserves_seq_length(self):
        """Causal padding must preserve temporal dimension."""
        block = CausalConv1dBlock(in_channels=64, out_channels=64, kernel_size=3, dilation=4)
        x = torch.randn(2, 64, 16)
        out = block(x)
        assert out.shape[2] == x.shape[2]

    def test_residual_same_channels(self):
        """When in/out channels match, residual is identity."""
        block = CausalConv1dBlock(in_channels=64, out_channels=64, kernel_size=3, dilation=1)
        assert isinstance(block.residual, torch.nn.Identity)

    def test_residual_different_channels(self):
        """When in/out channels differ, residual is 1x1 conv."""
        block = CausalConv1dBlock(in_channels=39, out_channels=64, kernel_size=3, dilation=1)
        assert isinstance(block.residual, torch.nn.Conv1d)


class TestTCN:
    def test_output_shape(self):
        model = TCN(input_channels=39)
        x = torch.randn(4, 32, 39)  # [batch, seq_len, 39]
        out = model(x)
        assert out.shape == (4, 39)

    def test_output_shape_single(self):
        model = TCN(input_channels=39)
        x = torch.randn(1, 16, 39)
        out = model(x)
        assert out.shape == (1, 39)

    def test_custom_channels(self):
        model = TCN(
            input_channels=39,
            channel_sizes=[32, 32, 32],
            dilations=[1, 2, 4],
        )
        x = torch.randn(2, 32, 39)
        out = model(x)
        assert out.shape == (2, 39)

    def test_predict_logits(self):
        model = TCN(input_channels=39)
        x = torch.randn(4, 32, 39)
        logits = model.predict_logits(x)
        assert logits.shape == (4, 39)

    def test_state_dict_roundtrip(self):
        model = TCN(input_channels=39, channel_sizes=[32, 32], dilations=[1, 2])
        model.eval()
        state = model.state_dict()
        model2 = TCN(input_channels=39, channel_sizes=[32, 32], dilations=[1, 2])
        model2.load_state_dict(state)
        model2.eval()
        x = torch.randn(1, 16, 39)
        assert torch.allclose(model(x), model2(x))
