"""Tests for src/models/fann/fusion.py."""
from __future__ import annotations

import torch

from src.models.fann.fusion import FusionFANN


class TestFusionFANN:
    def test_output_shape_two_upstream(self):
        model = FusionFANN(input_dim=39 * 2, hidden_dims=[128, 64])
        x = torch.randn(4, 78)
        out = model(x)
        assert out.shape == (4, 39)

    def test_output_shape_three_upstream(self):
        model = FusionFANN(input_dim=39 * 3, hidden_dims=[128, 64])
        x = torch.randn(4, 117)
        out = model(x)
        assert out.shape == (4, 39)

    def test_output_shape_single(self):
        model = FusionFANN(input_dim=78)
        x = torch.randn(1, 78)
        out = model(x)
        assert out.shape == (1, 39)

    def test_predict_logits(self):
        model = FusionFANN(input_dim=78)
        x = torch.randn(4, 78)
        logits = model.predict_logits(x)
        assert logits.shape == (4, 39)

    def test_default_hidden_dims(self):
        model = FusionFANN(input_dim=78)
        # Default should be [128, 64]
        x = torch.randn(2, 78)
        out = model(x)
        assert out.shape == (2, 39)

    def test_state_dict_roundtrip(self):
        model = FusionFANN(input_dim=78, hidden_dims=[128, 64])
        model.eval()
        state = model.state_dict()
        model2 = FusionFANN(input_dim=78, hidden_dims=[128, 64])
        model2.load_state_dict(state)
        model2.eval()
        x = torch.randn(1, 78)
        assert torch.allclose(model(x), model2(x))
