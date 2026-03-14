"""Evaluation metrics for Top-k hit rate, miss count, and extreme-band analysis."""
from __future__ import annotations

import torch


def compute_hit_rate(logits: torch.Tensor, target: torch.Tensor, k: int) -> float:
    """Compute Top-k hit rate for a single prediction.

    Args:
        logits: Shape [39] prediction logits.
        target: Shape [39] binary ground truth (exactly 5 ones).
        k: Number of top positions to consider.

    Returns:
        Fraction of actual positives found in the top-k predictions.
    """
    top_k_indices = torch.topk(logits, k).indices
    predicted_set = torch.zeros_like(target)
    predicted_set[top_k_indices] = 1.0
    hits = (predicted_set * target).sum().item()
    total_positives = target.sum().item()
    if total_positives == 0:
        return 0.0
    return hits / total_positives


def compute_miss_count(logits: torch.Tensor, target: torch.Tensor, k: int) -> int:
    """Compute miss count for a single Top-k prediction.

    Args:
        logits: Shape [39] prediction logits.
        target: Shape [39] binary ground truth (exactly 5 ones).
        k: Number of top positions to consider.

    Returns:
        Number of actual positives NOT found in the top-k (range 0-5).
    """
    top_k_indices = torch.topk(logits, k).indices
    predicted_set = torch.zeros_like(target)
    predicted_set[top_k_indices] = 1.0
    hits = (predicted_set * target).sum().item()
    return int(target.sum().item() - hits)


def compute_band_distribution(miss_counts: list[int]) -> dict[str, float]:
    """Compute extreme-band distribution from a list of miss counts.

    Args:
        miss_counts: List of per-event miss counts (each 0-5).

    Returns:
        Dict with keys band_0_1, band_2_3, band_4_5 (each a fraction in [0, 1]).
    """
    n = len(miss_counts)
    if n == 0:
        return {"band_0_1": 0.0, "band_2_3": 0.0, "band_4_5": 0.0}

    band_0_1 = sum(1 for m in miss_counts if m <= 1) / n
    band_2_3 = sum(1 for m in miss_counts if m in (2, 3)) / n
    band_4_5 = sum(1 for m in miss_counts if m >= 4) / n

    return {"band_0_1": band_0_1, "band_2_3": band_2_3, "band_4_5": band_4_5}


def compute_extreme_score(band_dist: dict[str, float]) -> float:
    """Compute composite extreme score.

    Args:
        band_dist: Dict with keys band_0_1, band_2_3, band_4_5.

    Returns:
        extreme_score = band_0_1 + band_4_5 - band_2_3. Higher is better.
    """
    return band_dist["band_0_1"] + band_dist["band_4_5"] - band_dist["band_2_3"]


def compute_all_metrics(
    logits_list: list[torch.Tensor],
    targets_list: list[torch.Tensor],
    k_values: list[int] | None = None,
) -> dict:
    """Compute all metrics across a list of predictions.

    Args:
        logits_list: List of shape-[39] logit tensors, one per event.
        targets_list: List of shape-[39] binary target tensors, one per event.
        k_values: Top-k values to evaluate. Default: [10, 15, 20].

    Returns:
        Dict containing all primary and derived metrics.
    """
    if k_values is None:
        k_values = [10, 15, 20]

    n = len(logits_list)
    if n == 0:
        return {}

    results: dict = {"num_events": n}

    for k in k_values:
        hit_rates = [compute_hit_rate(l, t, k) for l, t in zip(logits_list, targets_list)]
        miss_counts = [compute_miss_count(l, t, k) for l, t in zip(logits_list, targets_list)]
        band_dist = compute_band_distribution(miss_counts)
        extreme_score = compute_extreme_score(band_dist)

        prefix = f"top_{k}"
        results[f"{prefix}_hit_rate"] = sum(hit_rates) / n
        results[f"{prefix}_miss_counts"] = miss_counts
        results[f"{prefix}_band_0_1"] = band_dist["band_0_1"]
        results[f"{prefix}_band_2_3"] = band_dist["band_2_3"]
        results[f"{prefix}_band_4_5"] = band_dist["band_4_5"]
        results[f"{prefix}_extreme_score"] = extreme_score

    return results
