"""Story 7.2: Cross-family comparison report with confidence intervals."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.metrics import (
    compute_band_distribution,
    compute_extreme_score,
    compute_hit_rate,
    compute_miss_count,
)

ARTIFACTS_DIR = Path("artifacts")

# Best representative per family
FAMILY_BEST = {
    "FANN": "exp_a_fann_baseline",
    "Sequence": "exp_f_transformer",
    "Fusion": "exp_g_fusion",
}

K_VALUES = [10, 15, 20]
N_BOOTSTRAP = 1000
RNG_SEED = 42


def load_predictions(eid: str) -> pd.DataFrame | None:
    path = ARTIFACTS_DIR / "reports" / eid / "predictions.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)


def extract_logits_targets(df: pd.DataFrame):
    """Extract logits and targets as lists of tensors from a predictions DataFrame."""
    logit_cols = [f"logit_QV_{j}" for j in range(1, 40)]
    target_cols = [f"target_QV_{j}" for j in range(1, 40)]
    logits = [torch.tensor(row, dtype=torch.float32) for row in df[logit_cols].values]
    targets = [torch.tensor(row, dtype=torch.float32) for row in df[target_cols].values]
    return logits, targets


def bootstrap_metric(
    logits: list[torch.Tensor],
    targets: list[torch.Tensor],
    k: int,
    metric_fn: str,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = RNG_SEED,
) -> dict:
    """Bootstrap confidence interval for a metric.

    metric_fn: "hit_rate" or "extreme_score"
    """
    rng = np.random.RandomState(seed)
    n = len(logits)
    boot_values = []

    for _ in range(n_bootstrap):
        idx = rng.choice(n, n, replace=True)
        if metric_fn == "hit_rate":
            vals = [compute_hit_rate(logits[i], targets[i], k) for i in idx]
            boot_values.append(float(np.mean(vals)))
        elif metric_fn == "extreme_score":
            miss_counts = [compute_miss_count(logits[i], targets[i], k) for i in idx]
            bd = compute_band_distribution(miss_counts)
            boot_values.append(compute_extreme_score(bd))

    boot_values.sort()
    ci_lo = boot_values[int(0.025 * n_bootstrap)]
    ci_hi = boot_values[int(0.975 * n_bootstrap)]
    return {
        "mean": float(np.mean(boot_values)),
        "std": float(np.std(boot_values)),
        "ci_95_lo": ci_lo,
        "ci_95_hi": ci_hi,
    }


def compute_random_baseline_bootstrap(
    targets: list[torch.Tensor],
    k: int,
    metric_fn: str,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = RNG_SEED,
) -> dict:
    """Bootstrap a random-prediction baseline using actual targets."""
    rng = np.random.RandomState(seed)
    n = len(targets)
    boot_values = []

    for _ in range(n_bootstrap):
        idx = rng.choice(n, n, replace=True)
        vals = []
        miss_counts = []
        for i in idx:
            random_logits = torch.randn(39)
            if metric_fn == "hit_rate":
                vals.append(compute_hit_rate(random_logits, targets[i], k))
            else:
                miss_counts.append(compute_miss_count(random_logits, targets[i], k))
        if metric_fn == "hit_rate":
            boot_values.append(float(np.mean(vals)))
        else:
            bd = compute_band_distribution(miss_counts)
            boot_values.append(compute_extreme_score(bd))

    boot_values.sort()
    ci_lo = boot_values[int(0.025 * n_bootstrap)]
    ci_hi = boot_values[int(0.975 * n_bootstrap)]
    return {
        "mean": float(np.mean(boot_values)),
        "std": float(np.std(boot_values)),
        "ci_95_lo": ci_lo,
        "ci_95_hi": ci_hi,
    }


def main():
    # Load predictions for each family representative
    family_data = {}
    for family, eid in FAMILY_BEST.items():
        df = load_predictions(eid)
        if df is None:
            print(f"SKIP: {eid} not found")
            continue
        logits, targets = extract_logits_targets(df)
        family_data[family] = {
            "experiment_id": eid,
            "logits": logits,
            "targets": targets,
        }
        print(f"Loaded {family}: {eid} ({len(logits)} events)")

    if not family_data:
        print("No data found.")
        return 1

    # Use first available targets for random baseline
    ref_targets = next(iter(family_data.values()))["targets"]

    # Compute bootstrap CIs for all families + random baseline
    results = {}
    for k in K_VALUES:
        k_results = {}

        # Random baseline
        print(f"\n  Computing random baseline (Top-{k})...")
        rb_hr = compute_random_baseline_bootstrap(ref_targets, k, "hit_rate")
        rb_es = compute_random_baseline_bootstrap(ref_targets, k, "extreme_score")
        k_results["random_baseline"] = {
            "hit_rate": rb_hr,
            "extreme_score": rb_es,
        }

        # Each family
        for family, data in family_data.items():
            print(f"  Computing {family} (Top-{k})...")
            hr = bootstrap_metric(data["logits"], data["targets"], k, "hit_rate")
            es = bootstrap_metric(data["logits"], data["targets"], k, "extreme_score")
            k_results[family] = {
                "experiment_id": data["experiment_id"],
                "hit_rate": hr,
                "extreme_score": es,
            }

        results[f"top_{k}"] = k_results

    # Build comparison summary
    comparison = {
        "question": "Do FANNs help more as standalone models or as fusion combiners?",
        "results": results,
        "comparisons": {},
    }

    # Pairwise comparisons (Top-20)
    k20 = results["top_20"]
    pairs = [
        ("Best FANN vs Best Sequence", "FANN", "Sequence"),
        ("Best FANN vs Fusion FANN", "FANN", "Fusion"),
        ("Best Sequence vs Fusion", "Sequence", "Fusion"),
    ]
    for label, a, b in pairs:
        if a in k20 and b in k20:
            a_es = k20[a]["extreme_score"]["mean"]
            b_es = k20[b]["extreme_score"]["mean"]
            delta = a_es - b_es
            a_hr = k20[a]["hit_rate"]["mean"]
            b_hr = k20[b]["hit_rate"]["mean"]
            comparison["comparisons"][label] = {
                "a": a,
                "b": b,
                "a_extreme": a_es,
                "b_extreme": b_es,
                "delta_extreme": delta,
                "a_hit_rate": a_hr,
                "b_hit_rate": b_hr,
                "winner_extreme": a if delta > 0 else b,
            }

    # All vs random
    for family in family_data:
        if family in k20 and "random_baseline" in k20:
            fam_es = k20[family]["extreme_score"]["mean"]
            rand_es = k20["random_baseline"]["extreme_score"]["mean"]
            comparison["comparisons"][f"{family} vs Random"] = {
                "family_extreme": fam_es,
                "random_extreme": rand_es,
                "delta": fam_es - rand_es,
                "family_better": fam_es > rand_es,
            }

    # Save JSON
    json_path = ARTIFACTS_DIR / "reports" / "cross_family_comparison_ci.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"\nJSON saved to: {json_path}")

    # Save text report
    txt_path = ARTIFACTS_DIR / "reports" / "cross_family_comparison.txt"
    lines = []
    lines.append("=" * 100)
    lines.append("CROSS-FAMILY COMPARISON REPORT (with 95% Bootstrap Confidence Intervals)")
    lines.append("=" * 100)
    lines.append("")
    lines.append(f"Core question: {comparison['question']}")
    lines.append(f"Bootstrap iterations: {N_BOOTSTRAP}")
    lines.append("")

    for k in K_VALUES:
        k_key = f"top_{k}"
        kr = results[k_key]
        lines.append(f"--- Top-{k} ---")
        lines.append(f"{'Family':<20s}  {'Experiment':<30s}  {'Hit Rate':>14s}  {'95% CI HR':>20s}  {'Extreme':>14s}  {'95% CI Extreme':>20s}")

        # Random first
        rb = kr["random_baseline"]
        lines.append(
            f"{'Random':<20s}  {'(theoretical)':<30s}  "
            f"{rb['hit_rate']['mean']:>14.4f}  "
            f"[{rb['hit_rate']['ci_95_lo']:.4f}, {rb['hit_rate']['ci_95_hi']:.4f}]  "
            f"{rb['extreme_score']['mean']:>+14.4f}  "
            f"[{rb['extreme_score']['ci_95_lo']:+.4f}, {rb['extreme_score']['ci_95_hi']:+.4f}]"
        )

        for family in ["FANN", "Sequence", "Fusion"]:
            if family in kr:
                fr = kr[family]
                lines.append(
                    f"{family:<20s}  {fr['experiment_id']:<30s}  "
                    f"{fr['hit_rate']['mean']:>14.4f}  "
                    f"[{fr['hit_rate']['ci_95_lo']:.4f}, {fr['hit_rate']['ci_95_hi']:.4f}]  "
                    f"{fr['extreme_score']['mean']:>+14.4f}  "
                    f"[{fr['extreme_score']['ci_95_lo']:+.4f}, {fr['extreme_score']['ci_95_hi']:+.4f}]"
                )
        lines.append("")

    lines.append("=" * 100)
    lines.append("PAIRWISE COMPARISONS (Top-20 Extreme Score)")
    lines.append("=" * 100)
    for label, comp in comparison["comparisons"].items():
        lines.append(f"\n  {label}:")
        if "winner_extreme" in comp:
            lines.append(f"    {comp['a']}: extreme={comp['a_extreme']:+.4f}  hr={comp['a_hit_rate']:.4f}")
            lines.append(f"    {comp['b']}: extreme={comp['b_extreme']:+.4f}  hr={comp['b_hit_rate']:.4f}")
            lines.append(f"    Delta: {comp['delta_extreme']:+.4f}  Winner: {comp['winner_extreme']}")
        else:
            lines.append(f"    Family: extreme={comp['family_extreme']:+.4f}")
            lines.append(f"    Random: extreme={comp['random_extreme']:+.4f}")
            lines.append(f"    Delta: {comp['delta']:+.4f}  Better than random: {comp['family_better']}")

    lines.append("")
    lines.append("=" * 100)
    lines.append("CONCLUSION:")
    lines.append("=" * 100)

    # Auto-generate conclusion
    if "Best FANN vs Fusion FANN" in comparison["comparisons"]:
        c = comparison["comparisons"]["Best FANN vs Fusion FANN"]
        if c["winner_extreme"] == "FANN":
            lines.append("  FANNs perform BETTER as STANDALONE models than as fusion combiners.")
        else:
            lines.append("  FANNs perform BETTER as FUSION COMBINERS than as standalone models.")
        lines.append(f"  (Standalone extreme: {c['a_extreme']:+.4f} vs Fusion extreme: {c['b_extreme']:+.4f})")

    if "Best FANN vs Best Sequence" in comparison["comparisons"]:
        c = comparison["comparisons"]["Best FANN vs Best Sequence"]
        if c["winner_extreme"] == "FANN":
            lines.append(f"  Best FANN beats best sequence model by {abs(c['delta_extreme']):.4f} extreme score.")
        else:
            lines.append(f"  Best sequence model beats best FANN by {abs(c['delta_extreme']):.4f} extreme score.")

    lines.append("")

    text = "\n".join(lines)
    with open(txt_path, "w") as f:
        f.write(text)
    print(f"Text saved to: {txt_path}")
    print("\n" + text)

    return 0


if __name__ == "__main__":
    sys.exit(main())
