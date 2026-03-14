"""Tests for src/utils/reproducibility.py."""
from __future__ import annotations

import pytest
import torch

from src.utils.reproducibility import (
    LeakageError,
    LeakageGuard,
    set_global_seed,
)


class TestSetGlobalSeed:
    def test_deterministic_torch(self):
        set_global_seed(42)
        a = torch.randn(10)
        set_global_seed(42)
        b = torch.randn(10)
        assert torch.allclose(a, b)

    def test_different_seeds_differ(self):
        set_global_seed(42)
        a = torch.randn(10)
        set_global_seed(99)
        b = torch.randn(10)
        assert not torch.allclose(a, b)


class TestLeakageGuard:
    def test_valid_access(self):
        guard = LeakageGuard(max_index=10)
        guard.check(5)
        guard.check(10)

    def test_boundary_violation(self):
        guard = LeakageGuard(max_index=10)
        with pytest.raises(LeakageError, match="index 11"):
            guard.check(11)

    def test_context_manager(self):
        with LeakageGuard(max_index=5) as guard:
            guard.check(5)
            with pytest.raises(LeakageError):
                guard.check(6)

    def test_max_index_property(self):
        guard = LeakageGuard(max_index=42)
        assert guard.max_index == 42
