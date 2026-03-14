"""Loss functions for multi-label binary event prediction and ranking."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def weighted_bce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    pos_weight: float = 6.8,
) -> torch.Tensor:
    """Weighted binary cross-entropy loss for multi-label classification.

    Args:
        logits: Shape [batch, 39] raw logits.
        target: Shape [batch, 39] binary ground truth.
        pos_weight: Weight for positive class (default 34/5 = 6.8).

    Returns:
        Scalar loss tensor.
    """
    pw = torch.tensor([pos_weight], device=logits.device, dtype=logits.dtype)
    return F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw)


def pairwise_ranking_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    margin: float = 1.0,
) -> torch.Tensor:
    """Pairwise ranking loss encouraging correct ordering between positive and negative QVs.

    For each sample, computes mean hinge loss over all (positive, negative) pairs:
        loss = max(0, margin - (logit_pos - logit_neg))

    Args:
        logits: Shape [batch, 39] raw logits.
        target: Shape [batch, 39] binary ground truth.
        margin: Minimum desired gap between positive and negative logits.

    Returns:
        Scalar loss tensor.
    """
    batch_size = logits.shape[0]
    total_loss = torch.tensor(0.0, device=logits.device, dtype=logits.dtype)
    num_pairs = 0

    for i in range(batch_size):
        pos_mask = target[i] == 1.0
        neg_mask = target[i] == 0.0
        pos_logits = logits[i][pos_mask]  # [num_pos]
        neg_logits = logits[i][neg_mask]  # [num_neg]

        if pos_logits.numel() == 0 or neg_logits.numel() == 0:
            continue

        # Broadcast: [num_pos, 1] - [1, num_neg] -> [num_pos, num_neg]
        diff = pos_logits.unsqueeze(1) - neg_logits.unsqueeze(0)
        pair_loss = F.relu(margin - diff)
        total_loss = total_loss + pair_loss.sum()
        num_pairs += pair_loss.numel()

    if num_pairs == 0:
        return total_loss
    return total_loss / num_pairs


def extreme_band_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    band_head: nn.Module,
    k: int = 20,
) -> torch.Tensor:
    """Auxiliary loss penalizing predictions in the 2-3 wrong band.

    Computes the miss-count per sample, assigns a 3-class band label
    (0 = band 0-1, 1 = band 2-3, 2 = band 4-5), and returns cross-entropy
    loss from a classification head operating on the logits.

    The band labels are derived from hard top-k (non-differentiable) but
    the CE loss is differentiable through band_head(logits).

    Args:
        logits: Shape [batch, 39] raw logits.
        target: Shape [batch, 39] binary ground truth.
        band_head: nn.Module mapping [batch, 39] -> [batch, 3] band class logits.
        k: Number of top positions for miss-count computation.

    Returns:
        Scalar loss tensor.
    """
    batch_size = logits.shape[0]
    device = logits.device

    # Compute hard miss counts — used only for labels (detached)
    band_labels = torch.zeros(batch_size, dtype=torch.long, device=device)
    for i in range(batch_size):
        top_k_idx = torch.topk(logits[i].detach(), k).indices
        predicted = torch.zeros(39, device=device)
        predicted[top_k_idx] = 1.0
        hits = (predicted * target[i]).sum().item()
        miss = int(target[i].sum().item() - hits)
        if miss <= 1:
            band_labels[i] = 0  # band 0-1 (favorable)
        elif miss <= 3:
            band_labels[i] = 1  # band 2-3 (suppress)
        else:
            band_labels[i] = 2  # band 4-5 (monitor)

    # Classification head predicts band from logits (differentiable)
    band_logits = band_head(logits)

    # Weighted CE: heavier penalty for predicting band 1 (2-3 wrong)
    class_weights = torch.tensor([1.0, 2.0, 1.0], device=device)
    return F.cross_entropy(band_logits, band_labels, weight=class_weights)


def combined_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    loss_weights: dict[str, float],
    pos_weight: float = 6.8,
    ranking_margin: float = 1.0,
    band_head: nn.Module | None = None,
) -> torch.Tensor:
    """Weighted combination of all active losses.

    Args:
        logits: Shape [batch, 39] raw logits.
        target: Shape [batch, 39] binary ground truth.
        loss_weights: Dict with keys 'bce', 'ranking', 'extreme'.
            Weight of 0 disables a loss component.
        pos_weight: BCE positive class weight.
        ranking_margin: Pairwise ranking margin.
        band_head: Optional nn.Module for extreme-band loss. Required
            when loss_weights["extreme"] > 0.

    Returns:
        Scalar combined loss tensor.
    """
    total = torch.tensor(0.0, device=logits.device, dtype=logits.dtype)

    w_bce = loss_weights.get("bce", 1.0)
    if w_bce > 0:
        total = total + w_bce * weighted_bce_loss(logits, target, pos_weight)

    w_rank = loss_weights.get("ranking", 0.0)
    if w_rank > 0:
        total = total + w_rank * pairwise_ranking_loss(logits, target, ranking_margin)

    w_extreme = loss_weights.get("extreme", 0.0)
    if w_extreme > 0 and band_head is not None:
        total = total + w_extreme * extreme_band_loss(logits, target, band_head)

    return total
