"""Tests for src/models/fann/side_feature.py."""
from __future__ import annotations

import torch

from src.models.fann.side_feature import SideFeatureFANN


class TestSideFeatureFANN:
    def test_output_shape(self):
        model = SideFeatureFANN(input_dim=32 * 39, aux_dim=117, hidden_size=128, num_blocks=2)
        x = torch.randn(4, 32 * 39 + 117)
        out = model(x)
        assert out.shape == (4, 39)

    def test_output_shape_single(self):
        model = SideFeatureFANN(input_dim=32 * 39, aux_dim=117, hidden_size=128, num_blocks=2)
        x = torch.randn(1, 32 * 39 + 117)
        out = model(x)
        assert out.shape == (1, 39)

    def test_predict_logits(self):
        model = SideFeatureFANN(input_dim=32 * 39, aux_dim=117, hidden_size=64, num_blocks=2)
        x = torch.randn(4, 32 * 39 + 117)
        logits = model.predict_logits(x)
        assert logits.shape == (4, 39)

    def test_state_dict_roundtrip(self):
        model = SideFeatureFANN(input_dim=32 * 39, aux_dim=117, hidden_size=64, num_blocks=2)
        model.eval()
        state = model.state_dict()
        model2 = SideFeatureFANN(input_dim=32 * 39, aux_dim=117, hidden_size=64, num_blocks=2)
        model2.load_state_dict(state)
        model2.eval()
        x = torch.randn(1, 32 * 39 + 117)
        assert torch.allclose(model(x), model2(x))

    def test_different_aux_dims(self):
        model = SideFeatureFANN(input_dim=16 * 39, aux_dim=50, hidden_size=64, num_blocks=2)
        x = torch.randn(2, 16 * 39 + 50)
        out = model(x)
        assert out.shape == (2, 39)
