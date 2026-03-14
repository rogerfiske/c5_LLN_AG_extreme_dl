"""Story 7.3: Stability and boundary calibration analysis."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.metrics import compute_hit_rate, compute_miss_count

ARTIFACTS_DIR = Path("artifacts")

EXPERIMENT_IDS = [
    "exp_a_fann_baseline",
    "exp_b_deep_fann",
    "exp_c_fann_side",
    "exp_d_fann_gated",
    "exp_e_tcn",
    "exp_f_transformer",
    "exp_g_fusion",
    "exp_h_extreme_head",
    "exp_a2_fann_extreme_loss",
    "exp_a_w16",
    "exp_a_w24",
    "exp_a_w26",
    "exp_a_w28",
    "exp_a_w30",
    "exp_a_w36",
    "exp_a_w64",
]

SEGMENT_SIZE = 50
K = 20


def load_predictions(eid: str) -> pd.DataFrame | None:
    path = ARTIFACTS_DIR / "reports" / eid / "predictions.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)


def extract_arrays(df: pd.DataFrame):
    logit_cols = [f"logit_QV_{j}" for j in range(1, 40)]
    target_cols = [f"target_QV_{j}" for j in range(1, 40)]
    return df[logit_cols].values, df[target_cols].values


def compute_segment_stability(logits_arr, targets_arr, k: int, segment_size: int):
    """Hit rate per contiguous segment + std."""
    n = len(logits_arr)
    segment_hrs = []
    segment_extremes = []

    for start in range(0, n - segment_size + 1, segment_size):
        end = start + segment_size
        hrs = []
        miss_counts = []
        for i in range(start, end):
            l = torch.tensor(logits_arr[i], dtype=torch.float32)
            t = torch.tensor(targets_arr[i], dtype=torch.float32)
            hrs.append(compute_hit_rate(l, t, k))
            miss_counts.append(compute_miss_count(l, t, k))

        segment_hrs.append(float(np.mean(hrs)))

        # Per-segment band distribution
        b01 = sum(1 for m in miss_counts if m <= 1) / len(miss_counts)
        b23 = sum(1 for m in miss_counts if m in (2, 3)) / len(miss_counts)
        b45 = sum(1 for m in miss_counts if m >= 4) / len(miss_counts)
        segment_extremes.append(b01 + b45 - b23)

    return {
        "segment_hit_rates": segment_hrs,
        "segment_extreme_scores": segment_extremes,
        "hr_mean": float(np.mean(segment_hrs)),
        "hr_std": float(np.std(segment_hrs, ddof=1)) if len(segment_hrs) > 1 else 0.0,
        "hr_min": float(np.min(segment_hrs)),
        "hr_max": float(np.max(segment_hrs)),
        "extreme_mean": float(np.mean(segment_extremes)),
        "extreme_std": float(np.std(segment_extremes, ddof=1)) if len(segment_extremes) > 1 else 0.0,
        "n_segments": len(segment_hrs),
    }


def compute_boundary_calibration(logits_arr, targets_arr, k: int = 20):
    """Rank distribution of actual positives at positions 15-25.

    For each event, compute the rank of each true positive among the 39 logits,
    and count how many true positives fall at positions 15-25 (the boundary region
    around the top-k cutoff).
    """
    n = len(logits_arr)
    # Count per-rank (1-indexed)
    rank_counts = np.zeros(39)
    boundary_counts = np.zeros(39)  # per-event count of positives at rank 15-25

    per_event_boundary_positives = []

    for i in range(n):
        l = torch.tensor(logits_arr[i], dtype=torch.float32)
        t = torch.tensor(targets_arr[i], dtype=torch.float32)

        # Rank: position when sorted descending (rank 1 = highest logit)
        ranks = torch.zeros(39, dtype=torch.long)
        sorted_indices = torch.argsort(l, descending=True)
        for rank_pos, idx in enumerate(sorted_indices):
            ranks[idx] = rank_pos + 1  # 1-indexed

        active_indices = torch.where(t == 1)[0]
        boundary_count = 0
        for idx in active_indices:
            r = ranks[idx].item()
            rank_counts[r - 1] += 1
            if 15 <= r <= 25:
                boundary_count += 1

        per_event_boundary_positives.append(boundary_count)

    # Normalize rank distribution
    total_positives = rank_counts.sum()
    rank_distribution = (rank_counts / total_positives).tolist() if total_positives > 0 else [0.0] * 39

    return {
        "rank_distribution": rank_distribution,
        "rank_distribution_labels": [f"rank_{i+1}" for i in range(39)],
        "boundary_15_25": {
            "total_positives_in_boundary": int(sum(rank_counts[14:25])),
            "fraction_in_boundary": float(sum(rank_counts[14:25]) / total_positives) if total_positives > 0 else 0.0,
            "per_event_mean": float(np.mean(per_event_boundary_positives)),
            "per_event_std": float(np.std(per_event_boundary_positives, ddof=1)) if n > 1 else 0.0,
        },
    }


def main():
    all_results = {}

    for eid in EXPERIMENT_IDS:
        df = load_predictions(eid)
        if df is None:
            print(f"  SKIP: {eid}")
            continue

        logits_arr, targets_arr = extract_arrays(df)
        print(f"  Processing: {eid} ({len(df)} events)")

        stability = compute_segment_stability(logits_arr, targets_arr, K, SEGMENT_SIZE)
        boundary = compute_boundary_calibration(logits_arr, targets_arr, K)

        all_results[eid] = {
            "stability": stability,
            "boundary_calibration": boundary,
        }

    if not all_results:
        print("No data found.")
        return 1

    # Save JSON
    json_path = ARTIFACTS_DIR / "reports" / "stability_analysis.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nJSON saved to: {json_path}")

    # Print text summary
    lines = []
    lines.append("=" * 110)
    lines.append("STABILITY AND BOUNDARY CALIBRATION ANALYSIS")
    lines.append("=" * 110)
    lines.append("")

    # Stability table
    lines.append(f"{'Experiment':<30s}  {'HR Mean':>8s}  {'HR Std':>8s}  {'HR Min':>8s}  {'HR Max':>8s}  {'Ext Mean':>9s}  {'Ext Std':>8s}  {'Segs':>4s}")
    lines.append("-" * 110)

    ranked = sorted(all_results.items(), key=lambda x: x[1]["stability"]["hr_std"])
    for eid, data in ranked:
        s = data["stability"]
        lines.append(
            f"{eid:<30s}  "
            f"{s['hr_mean']:>8.4f}  {s['hr_std']:>8.4f}  "
            f"{s['hr_min']:>8.4f}  {s['hr_max']:>8.4f}  "
            f"{s['extreme_mean']:>+9.4f}  {s['extreme_std']:>8.4f}  "
            f"{s['n_segments']:>4d}"
        )

    # Boundary calibration table
    lines.append("")
    lines.append("=" * 110)
    lines.append("BOUNDARY CALIBRATION: Fraction of true positives at ranks 15-25 (Top-20 boundary)")
    lines.append("=" * 110)
    lines.append(f"{'Experiment':<30s}  {'Boundary Frac':>14s}  {'Boundary Total':>14s}  {'Per-Event Mean':>14s}  {'Per-Event Std':>14s}")
    lines.append("-" * 110)

    for eid in EXPERIMENT_IDS:
        if eid not in all_results:
            continue
        bc = all_results[eid]["boundary_calibration"]["boundary_15_25"]
        lines.append(
            f"{eid:<30s}  "
            f"{bc['fraction_in_boundary']:>14.4f}  "
            f"{bc['total_positives_in_boundary']:>14d}  "
            f"{bc['per_event_mean']:>14.4f}  "
            f"{bc['per_event_std']:>14.4f}"
        )

    # Most/least stable
    most_stable = ranked[0]
    least_stable = ranked[-1]
    lines.append("")
    lines.append(f"Most stable:  {most_stable[0]} (hr_std={most_stable[1]['stability']['hr_std']:.4f})")
    lines.append(f"Least stable: {least_stable[0]} (hr_std={least_stable[1]['stability']['hr_std']:.4f})")
    lines.append("")

    text = "\n".join(lines)
    txt_path = ARTIFACTS_DIR / "reports" / "stability_analysis.txt"
    with open(txt_path, "w") as f:
        f.write(text)
    print(f"Text saved to: {txt_path}")
    print("\n" + text)

    return 0


if __name__ == "__main__":
    sys.exit(main())
