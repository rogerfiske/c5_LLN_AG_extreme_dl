"""Tests for src/models/fann/shallow.py."""
from __future__ import annotations

import torch

from src.models.fann.shallow import ShallowFANN


class TestShallowFANN:
    def test_output_shape(self):
        model = ShallowFANN(input_dim=32 * 39)
        x = torch.randn(4, 32 * 39)
        out = model(x)
        assert out.shape == (4, 39)

    def test_output_shape_single(self):
        model = ShallowFANN(input_dim=16 * 39)
        x = torch.randn(1, 16 * 39)
        out = model(x)
        assert out.shape == (1, 39)

    def test_predict_logits(self):
        model = ShallowFANN(input_dim=32 * 39)
        x = torch.randn(4, 32 * 39)
        logits = model.predict_logits(x)
        assert logits.shape == (4, 39)

    def test_custom_hidden_sizes(self):
        model = ShallowFANN(input_dim=32 * 39, hidden_sizes=[128, 64, 32])
        x = torch.randn(2, 32 * 39)
        out = model(x)
        assert out.shape == (2, 39)

    def test_state_dict_roundtrip(self):
        model = ShallowFANN(input_dim=32 * 39)
        model.eval()
        state = model.state_dict()
        model2 = ShallowFANN(input_dim=32 * 39)
        model2.load_state_dict(state)
        model2.eval()
        x = torch.randn(1, 32 * 39)
        assert torch.allclose(model(x), model2(x))
