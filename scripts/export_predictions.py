"""Story 7.4: Export predictions in a format compatible with downstream use.

Usage:
    python scripts/export_predictions.py --experiment_id exp_f_transformer --output_path exports/
    python scripts/export_predictions.py --experiment_id exp_a_fann_baseline --output_path exports/ --format csv
    python scripts/export_predictions.py --experiment_id exp_a_fann_baseline --output_path exports/ --format both
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.metrics import compute_miss_count

ARTIFACTS_DIR = Path("artifacts")


def get_band_label(miss_count: int) -> str:
    if miss_count <= 1:
        return "band_0_1"
    elif miss_count <= 3:
        return "band_2_3"
    else:
        return "band_4_5"


def export_predictions(experiment_id: str, output_path: Path, fmt: str = "both") -> None:
    pred_path = ARTIFACTS_DIR / "reports" / experiment_id / "predictions.parquet"
    if not pred_path.exists():
        print(f"ERROR: Predictions not found at {pred_path}")
        sys.exit(1)

    df = pd.read_parquet(pred_path)
    print(f"Loaded {len(df)} predictions for {experiment_id}")

    logit_cols = [f"logit_QV_{j}" for j in range(1, 40)]
    target_cols = [f"target_QV_{j}" for j in range(1, 40)]

    # Build export DataFrame
    rows = []
    for _, row in df.iterrows():
        logits = torch.tensor([row[c] for c in logit_cols], dtype=torch.float32)
        targets = torch.tensor([row[c] for c in target_cols], dtype=torch.float32)

        # Top-20 QV list (1-indexed)
        top_20_indices = torch.topk(logits, 20).indices.numpy()
        top_20_qvs = [int(idx) + 1 for idx in top_20_indices]

        # Miss count and band label
        miss_count = compute_miss_count(logits, targets, 20)
        band_label = get_band_label(miss_count)

        export_row = {
            "event_index": int(row["event_index"]),
            "date": row["date"],
            "top_20_qvs": str(top_20_qvs),
            "miss_count": miss_count,
            "band_label": band_label,
        }
        # All 39 logits
        for j in range(1, 40):
            export_row[f"logit_QV_{j}"] = float(row[f"logit_QV_{j}"])

        rows.append(export_row)

    export_df = pd.DataFrame(rows)

    # Save outputs
    output_path.mkdir(parents=True, exist_ok=True)

    if fmt in ("csv", "both"):
        csv_path = output_path / f"{experiment_id}_predictions.csv"
        export_df.to_csv(csv_path, index=False)
        print(f"CSV saved to: {csv_path}")

    if fmt in ("parquet", "both"):
        parquet_path = output_path / f"{experiment_id}_predictions.parquet"
        export_df.to_parquet(parquet_path, index=False)
        print(f"Parquet saved to: {parquet_path}")

    # Print summary
    band_counts = export_df["band_label"].value_counts()
    print(f"\nExport summary for {experiment_id}:")
    print(f"  Events: {len(export_df)}")
    print(f"  Band distribution:")
    for band in ["band_0_1", "band_2_3", "band_4_5"]:
        count = band_counts.get(band, 0)
        print(f"    {band}: {count} ({count/len(export_df):.4f})")
    print(f"  Mean miss count: {export_df['miss_count'].mean():.2f}")


def main():
    parser = argparse.ArgumentParser(description="Export experiment predictions")
    parser.add_argument("--experiment_id", required=True, help="Experiment ID")
    parser.add_argument("--output_path", required=True, help="Output directory")
    parser.add_argument(
        "--format",
        choices=["csv", "parquet", "both"],
        default="both",
        help="Output format (default: both)",
    )
    args = parser.parse_args()

    export_predictions(args.experiment_id, Path(args.output_path), args.format)
    return 0


if __name__ == "__main__":
    sys.exit(main())
