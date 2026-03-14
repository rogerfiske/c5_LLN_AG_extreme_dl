"""Tests for src/models/sequence/transformer.py."""
from __future__ import annotations

import torch

from src.models.sequence.transformer import LearnedPositionalEncoding, TransformerPredictor


class TestLearnedPositionalEncoding:
    def test_output_shape(self):
        pe = LearnedPositionalEncoding(max_len=64, model_dim=32)
        x = torch.randn(4, 16, 32)
        out = pe(x)
        assert out.shape == (4, 16, 32)

    def test_adds_position_signal(self):
        pe = LearnedPositionalEncoding(max_len=64, model_dim=32)
        x = torch.zeros(1, 8, 32)
        out = pe(x)
        # Output should not be all zeros since encoding is added
        assert not torch.allclose(out, x)


class TestTransformerPredictor:
    def test_output_shape(self):
        model = TransformerPredictor(
            input_dim=39, model_dim=32, num_heads=4, num_layers=2, ff_dim=64,
        )
        x = torch.randn(4, 16, 39)  # [batch, seq_len, 39]
        out = model(x)
        assert out.shape == (4, 39)

    def test_output_shape_single(self):
        model = TransformerPredictor(
            input_dim=39, model_dim=32, num_heads=4, num_layers=2, ff_dim=64,
        )
        x = torch.randn(1, 32, 39)
        out = model(x)
        assert out.shape == (1, 39)

    def test_causal_mask_shape(self):
        model = TransformerPredictor(
            input_dim=39, model_dim=32, num_heads=4, num_layers=2, ff_dim=64,
        )
        mask = model._generate_causal_mask(16, torch.device("cpu"))
        assert mask.shape == (16, 16)
        # Upper triangle should be -inf
        assert mask[0, 1] == float("-inf")
        # Diagonal and below should be 0
        assert mask[0, 0] == 0.0
        assert mask[1, 0] == 0.0

    def test_predict_logits(self):
        model = TransformerPredictor(
            input_dim=39, model_dim=32, num_heads=4, num_layers=2, ff_dim=64,
        )
        x = torch.randn(4, 16, 39)
        logits = model.predict_logits(x)
        assert logits.shape == (4, 39)

    def test_state_dict_roundtrip(self):
        model = TransformerPredictor(
            input_dim=39, model_dim=32, num_heads=2, num_layers=1, ff_dim=64,
        )
        model.eval()
        state = model.state_dict()
        model2 = TransformerPredictor(
            input_dim=39, model_dim=32, num_heads=2, num_layers=1, ff_dim=64,
        )
        model2.load_state_dict(state)
        model2.eval()
        x = torch.randn(1, 8, 39)
        assert torch.allclose(model(x), model2(x))
