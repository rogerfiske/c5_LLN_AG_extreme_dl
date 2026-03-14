"""Story 7.1: Generate comprehensive final holdout evaluation report."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.metrics import (
    compute_band_distribution,
    compute_extreme_score,
    compute_hit_rate,
    compute_miss_count,
)

# All experiments in evaluation order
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

K_VALUES = [10, 15, 20]
SEGMENT_SIZE = 50


def get_family(eid: str) -> str:
    if "fusion" in eid:
        return "Fusion"
    if "fann" in eid or eid.startswith("exp_a") or eid.startswith("exp_b"):
        return "FANN"
    if "extreme" in eid:
        return "Calibration"
    return "Sequence"


def load_predictions(artifacts_dir: Path, eid: str) -> pd.DataFrame | None:
    path = artifacts_dir / "reports" / eid / "predictions.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)


def load_metrics(artifacts_dir: Path, eid: str) -> dict | None:
    path = artifacts_dir / "reports" / eid / "metrics.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def compute_segment_stability(
    df: pd.DataFrame, k: int, segment_size: int = SEGMENT_SIZE
) -> dict:
    """Compute hit rate statistics across contiguous segments."""
    n = len(df)
    logit_cols = [f"logit_QV_{j}" for j in range(1, 40)]
    target_cols = [f"target_QV_{j}" for j in range(1, 40)]

    logits_arr = df[logit_cols].values
    targets_arr = df[target_cols].values

    segment_hit_rates = []
    for start in range(0, n - segment_size + 1, segment_size):
        end = start + segment_size
        seg_hrs = []
        for i in range(start, end):
            import torch

            l = torch.tensor(logits_arr[i], dtype=torch.float32)
            t = torch.tensor(targets_arr[i], dtype=torch.float32)
            seg_hrs.append(compute_hit_rate(l, t, k))
        segment_hit_rates.append(float(np.mean(seg_hrs)))

    if len(segment_hit_rates) < 2:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "n_segments": 0}

    return {
        "mean": float(np.mean(segment_hit_rates)),
        "std": float(np.std(segment_hit_rates, ddof=1)),
        "min": float(np.min(segment_hit_rates)),
        "max": float(np.max(segment_hit_rates)),
        "n_segments": len(segment_hit_rates),
    }


def compute_hardest_qv_capture(df: pd.DataFrame, k: int = 20) -> dict:
    """Compute per-QV capture rate in Top-k and identify hardest QVs."""
    import torch

    logit_cols = [f"logit_QV_{j}" for j in range(1, 40)]
    target_cols = [f"target_QV_{j}" for j in range(1, 40)]

    logits_arr = df[logit_cols].values
    targets_arr = df[target_cols].values

    # Per-QV: count how many times this QV was active AND captured in top-k
    qv_active_count = np.zeros(39)
    qv_captured_count = np.zeros(39)

    for i in range(len(df)):
        l = torch.tensor(logits_arr[i], dtype=torch.float32)
        t = torch.tensor(targets_arr[i], dtype=torch.float32)
        top_k_idx = torch.topk(l, k).indices.numpy()
        active_indices = np.where(targets_arr[i] == 1)[0]
        for qv in active_indices:
            qv_active_count[qv] += 1
            if qv in top_k_idx:
                qv_captured_count[qv] += 1

    # Compute capture rate per QV
    qv_capture_rates = {}
    for j in range(39):
        if qv_active_count[j] > 0:
            qv_capture_rates[f"QV_{j+1}"] = {
                "active_count": int(qv_active_count[j]),
                "captured_count": int(qv_captured_count[j]),
                "capture_rate": float(qv_captured_count[j] / qv_active_count[j]),
            }

    # Identify hardest 5 QVs (lowest capture rate with sufficient activity)
    eligible = [
        (qv, info)
        for qv, info in qv_capture_rates.items()
        if info["active_count"] >= 5
    ]
    sorted_by_rate = sorted(eligible, key=lambda x: x[1]["capture_rate"])
    hardest_5 = [qv for qv, _ in sorted_by_rate[:5]]

    return {
        "per_qv": qv_capture_rates,
        "hardest_5": hardest_5,
    }


def compute_random_baseline(n_events: int = 500, k: int = 20, n_qv: int = 39, n_active: int = 5) -> dict:
    """Compute theoretical random baseline for Top-k hit rate."""
    from math import comb

    # Expected hit rate: k * n_active / (n_qv * n_active) = k / n_qv ... no
    # Actually: P(hit) = 1 - comb(n_qv - n_active, k) / comb(n_qv, k) for at least 1
    # Expected hits in top-k = n_active * k / n_qv
    expected_hits = n_active * k / n_qv
    expected_hr = expected_hits / n_active  # = k / n_qv

    return {
        "expected_hit_rate": expected_hr,
        "expected_hits": expected_hits,
    }


def build_experiment_report(
    artifacts_dir: Path, eid: str
) -> dict | None:
    """Build comprehensive report for a single experiment."""
    metrics = load_metrics(artifacts_dir, eid)
    if metrics is None:
        return None

    df = load_predictions(artifacts_dir, eid)
    if df is None:
        return None

    report = {
        "experiment_id": eid,
        "family": get_family(eid),
        "num_events": metrics["num_events"],
    }

    # Standard metrics per k
    for k in K_VALUES:
        prefix = f"top_{k}"
        report[prefix] = {
            "hit_rate": metrics.get(f"{prefix}_hit_rate", 0),
            "band_0_1": metrics.get(f"{prefix}_band_0_1", 0),
            "band_2_3": metrics.get(f"{prefix}_band_2_3", 0),
            "band_4_5": metrics.get(f"{prefix}_band_4_5", 0),
            "extreme_score": metrics.get(f"{prefix}_extreme_score", 0),
        }

    # Stability analysis (50-event segments)
    report["stability"] = {}
    for k in K_VALUES:
        report["stability"][f"top_{k}"] = compute_segment_stability(df, k)

    # Hardest-QV capture (Top-20)
    hardest = compute_hardest_qv_capture(df, k=20)
    report["hardest_qv_capture"] = {
        "hardest_5": hardest["hardest_5"],
        "hardest_5_rates": {
            qv: hardest["per_qv"][qv]["capture_rate"]
            for qv in hardest["hardest_5"]
        },
    }

    return report


def format_text_report(reports: list[dict], random_baselines: dict) -> str:
    """Format all experiment reports as human-readable text."""
    lines = []
    lines.append("=" * 100)
    lines.append("FINAL HOLDOUT EVALUATION REPORT")
    lines.append("=" * 100)
    lines.append("")

    # Random baseline reference
    lines.append("RANDOM BASELINE REFERENCE:")
    for k in K_VALUES:
        rb = random_baselines[k]
        lines.append(f"  Top-{k}: expected_hit_rate={rb['expected_hit_rate']:.4f}")
    lines.append("")

    # Per-experiment detail
    for r in reports:
        lines.append("-" * 100)
        lines.append(f"Experiment: {r['experiment_id']}  (Family: {r['family']})")
        lines.append(f"Events: {r['num_events']}")
        lines.append("")

        for k in K_VALUES:
            prefix = f"top_{k}"
            m = r[prefix]
            stab = r["stability"][prefix]
            lines.append(f"  Top-{k}:")
            lines.append(
                f"    Hit rate:     {m['hit_rate']:.4f}    "
                f"Band 0-1: {m['band_0_1']:.4f}    "
                f"Band 2-3: {m['band_2_3']:.4f}    "
                f"Band 4-5: {m['band_4_5']:.4f}    "
                f"Extreme: {m['extreme_score']:+.4f}"
            )
            lines.append(
                f"    Stability (50-event segments): "
                f"mean={stab['mean']:.4f}  std={stab['std']:.4f}  "
                f"min={stab['min']:.4f}  max={stab['max']:.4f}  "
                f"({stab['n_segments']} segments)"
            )

        hqv = r["hardest_qv_capture"]
        lines.append(f"  Hardest QVs (Top-20): {', '.join(hqv['hardest_5'])}")
        rates = [f"{qv}={rate:.2f}" for qv, rate in hqv["hardest_5_rates"].items()]
        lines.append(f"    Capture rates: {', '.join(rates)}")
        lines.append("")

    # Ranking table
    lines.append("=" * 100)
    lines.append("RANKING BY TOP-20 EXTREME SCORE (higher is better)")
    lines.append("=" * 100)
    ranked = sorted(reports, key=lambda r: r["top_20"]["extreme_score"], reverse=True)
    for rank, r in enumerate(ranked, 1):
        es = r["top_20"]["extreme_score"]
        hr = r["top_20"]["hit_rate"]
        stab_std = r["stability"]["top_20"]["std"]
        lines.append(
            f"  #{rank:>2d}  {r['experiment_id']:<30s}  "
            f"family={r['family']:<12s}  "
            f"extreme={es:+.4f}  hr={hr:.4f}  "
            f"stability_std={stab_std:.4f}"
        )

    lines.append("")
    lines.append("=" * 100)
    return "\n".join(lines)


def main():
    artifacts_dir = Path("artifacts")

    # Build per-experiment reports
    reports = []
    for eid in EXPERIMENT_IDS:
        r = build_experiment_report(artifacts_dir, eid)
        if r is not None:
            reports.append(r)
            print(f"  Processed: {eid}")
        else:
            print(f"  SKIPPED (no data): {eid}")

    if not reports:
        print("No experiment results found.")
        return 1

    # Random baselines
    random_baselines = {k: compute_random_baseline(k=k) for k in K_VALUES}

    # Save JSON
    output = {
        "random_baselines": {str(k): random_baselines[k] for k in K_VALUES},
        "experiments": reports,
    }
    json_path = artifacts_dir / "reports" / "final_evaluation.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nJSON report saved to: {json_path}")

    # Save text
    txt_path = artifacts_dir / "reports" / "final_evaluation.txt"
    text = format_text_report(reports, random_baselines)
    with open(txt_path, "w") as f:
        f.write(text)
    print(f"Text report saved to: {txt_path}")

    # Print summary
    print("\n" + text)

    return 0


if __name__ == "__main__":
    sys.exit(main())
