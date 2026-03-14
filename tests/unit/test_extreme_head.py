"""Tests for src/models/calibration/extreme_head.py."""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.calibration.extreme_head import (
    BandClassificationHead,
    ExtremeCalibrationHead,
)


class _DummyUpstream(nn.Module):
    """Simple upstream model for testing."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(39, 39)

    def forward(self, x):
        return self.linear(x)


class TestBandClassificationHead:
    def test_output_shape(self):
        head = BandClassificationHead(input_dim=39, hidden_dim=32)
        x = torch.randn(4, 39)
        out = head(x)
        assert out.shape == (4, 3)

    def test_single_sample(self):
        head = BandClassificationHead(input_dim=39, hidden_dim=32)
        x = torch.randn(1, 39)
        out = head(x)
        assert out.shape == (1, 3)


class TestExtremeCalibrationHead:
    def test_output_shape(self):
        upstream = _DummyUpstream()
        model = ExtremeCalibrationHead(upstream_model=upstream, hidden_dim=32)
        x = torch.randn(4, 39)
        out = model(x)
        assert out.shape == (4, 39)

    def test_predict_logits_shape(self):
        upstream = _DummyUpstream()
        model = ExtremeCalibrationHead(upstream_model=upstream, hidden_dim=32)
        x = torch.randn(4, 39)
        logits = model.predict_logits(x)
        assert logits.shape == (4, 39)

    def test_upstream_frozen(self):
        upstream = _DummyUpstream()
        model = ExtremeCalibrationHead(upstream_model=upstream, hidden_dim=32)
        for param in model._upstream.parameters():
            assert not param.requires_grad

    def test_head_params_trainable(self):
        upstream = _DummyUpstream()
        model = ExtremeCalibrationHead(upstream_model=upstream, hidden_dim=32)
        trainable = [p for p in model.parameters() if p.requires_grad]
        # shared (linear + bias) + reranker (linear + bias) + band_head (linear + bias) = 6
        assert len(trainable) == 6

    def test_upstream_gradients_unaffected(self):
        """Verify upstream model does not receive gradients."""
        upstream = _DummyUpstream()
        model = ExtremeCalibrationHead(upstream_model=upstream, hidden_dim=32)
        x = torch.randn(4, 39)
        out = model(x)
        loss = out.sum()
        loss.backward()
        for param in model._upstream.parameters():
            assert param.grad is None

    def test_band_head_module(self):
        upstream = _DummyUpstream()
        model = ExtremeCalibrationHead(upstream_model=upstream, hidden_dim=32)
        band_module = model.get_band_head_module()
        x = torch.randn(2, 39)
        out = band_module(x)
        assert out.shape == (2, 3)

    def test_state_dict_roundtrip(self):
        upstream = _DummyUpstream()
        model = ExtremeCalibrationHead(upstream_model=upstream, hidden_dim=32)
        model.eval()
        state = model.state_dict()
        model2 = ExtremeCalibrationHead(upstream_model=_DummyUpstream(), hidden_dim=32)
        model2.load_state_dict(state)
        model2.eval()
        x = torch.randn(1, 39)
        assert torch.allclose(model(x), model2(x))
