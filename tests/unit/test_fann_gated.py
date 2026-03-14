"""Tests for src/models/fann/gated.py."""
from __future__ import annotations

import torch

from src.models.fann.gated import GatedFANN


class TestGatedFANN:
    def test_output_shape(self):
        model = GatedFANN(window_dim=32 * 39, aux_dim=117, wide_dim=64, deep_hidden=64, num_blocks=2)
        x = torch.randn(4, 32 * 39 + 117)
        out = model(x)
        assert out.shape == (4, 39)

    def test_output_shape_single(self):
        model = GatedFANN(window_dim=32 * 39, aux_dim=117, wide_dim=64, deep_hidden=64, num_blocks=2)
        x = torch.randn(1, 32 * 39 + 117)
        out = model(x)
        assert out.shape == (1, 39)

    def test_predict_logits(self):
        model = GatedFANN(window_dim=32 * 39, aux_dim=117, wide_dim=64, deep_hidden=64, num_blocks=2)
        x = torch.randn(4, 32 * 39 + 117)
        logits = model.predict_logits(x)
        assert logits.shape == (4, 39)

    def test_gating_effect(self):
        """Verify changing side features changes the output via the gate."""
        model = GatedFANN(window_dim=32 * 39, aux_dim=117, wide_dim=64, deep_hidden=64, num_blocks=2)
        model.eval()
        window = torch.randn(1, 32 * 39)
        aux1 = torch.zeros(1, 117)
        aux2 = torch.ones(1, 117)
        x1 = torch.cat([window, aux1], dim=1)
        x2 = torch.cat([window, aux2], dim=1)
        out1 = model(x1)
        out2 = model(x2)
        # Different side features should produce different outputs
        assert not torch.allclose(out1, out2)

    def test_separate_aux_input(self):
        """Test passing window and aux as separate arguments."""
        model = GatedFANN(window_dim=32 * 39, aux_dim=117, wide_dim=64, deep_hidden=64, num_blocks=2)
        model.eval()
        window = torch.randn(2, 32 * 39)
        aux = torch.randn(2, 117)
        out = model(window, aux=aux)
        assert out.shape == (2, 39)

    def test_state_dict_roundtrip(self):
        model = GatedFANN(window_dim=32 * 39, aux_dim=117, wide_dim=64, deep_hidden=64, num_blocks=2)
        model.eval()
        state = model.state_dict()
        model2 = GatedFANN(window_dim=32 * 39, aux_dim=117, wide_dim=64, deep_hidden=64, num_blocks=2)
        model2.load_state_dict(state)
        model2.eval()
        x = torch.randn(1, 32 * 39 + 117)
        assert torch.allclose(model(x), model2(x))
