"""Tests for src/models/fann/deep_residual.py."""
from __future__ import annotations

import torch

from src.models.fann.deep_residual import DeepResidualFANN, ResidualBlock


class TestResidualBlock:
    def test_output_shape(self):
        block = ResidualBlock(dim=64)
        x = torch.randn(4, 64)
        out = block(x)
        assert out.shape == (4, 64)

    def test_residual_connection(self):
        block = ResidualBlock(dim=64)
        block.eval()
        x = torch.randn(4, 64)
        out = block(x)
        # Output should differ from input (block transforms it)
        assert not torch.allclose(out, x)
        # But should also differ from pure block output (residual adds input)
        block_only = block.block(x)
        assert torch.allclose(out, x + block_only)


class TestDeepResidualFANN:
    def test_output_shape(self):
        model = DeepResidualFANN(input_dim=32 * 39, hidden_size=128, num_blocks=2)
        x = torch.randn(4, 32 * 39)
        out = model(x)
        assert out.shape == (4, 39)

    def test_default_config(self):
        model = DeepResidualFANN(input_dim=32 * 39)
        x = torch.randn(2, 32 * 39)
        out = model(x)
        assert out.shape == (2, 39)

    def test_predict_logits(self):
        model = DeepResidualFANN(input_dim=32 * 39, hidden_size=64, num_blocks=2)
        x = torch.randn(4, 32 * 39)
        logits = model.predict_logits(x)
        assert logits.shape == (4, 39)

    def test_state_dict_roundtrip(self):
        model = DeepResidualFANN(input_dim=32 * 39, hidden_size=64, num_blocks=2)
        model.eval()
        state = model.state_dict()
        model2 = DeepResidualFANN(input_dim=32 * 39, hidden_size=64, num_blocks=2)
        model2.load_state_dict(state)
        model2.eval()
        x = torch.randn(1, 32 * 39)
        assert torch.allclose(model(x), model2(x))
