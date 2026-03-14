"""Structured evaluation report generation and run manifest management."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


class ExperimentReporter:
    """Saves structured evaluation outputs to the artifacts directory.

    Args:
        artifacts_dir: Root artifacts directory (typically 'artifacts/').
    """

    def __init__(self, artifacts_dir: str | Path) -> None:
        self._artifacts_dir = Path(artifacts_dir)

    def _report_dir(self, experiment_id: str) -> Path:
        d = self._artifacts_dir / "reports" / experiment_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save_metrics(self, experiment_id: str, metrics: dict) -> Path:
        """Save metrics dict as JSON."""
        path = self._report_dir(experiment_id) / "metrics.json"
        # Remove non-serializable miss_counts lists for the summary
        serializable = {
            k: v for k, v in metrics.items()
            if not k.endswith("_miss_counts")
        }
        with open(path, "w") as f:
            json.dump(serializable, f, indent=2)
        return path

    def save_predictions(
        self,
        experiment_id: str,
        logits: list,
        targets: list,
        dates: list,
    ) -> Path:
        """Save per-event predictions as Parquet."""
        path = self._report_dir(experiment_id) / "predictions.parquet"
        records = []
        for i, (l, t, d) in enumerate(zip(logits, targets, dates)):
            row = {"event_index": i, "date": str(d)}
            for j in range(len(l)):
                row[f"logit_QV_{j+1}"] = float(l[j])
                row[f"target_QV_{j+1}"] = int(t[j])
            records.append(row)
        df = pd.DataFrame(records)
        df.to_parquet(path, index=False)
        return path

    def save_band_distribution(
        self, experiment_id: str, band_dist: dict
    ) -> Path:
        """Save band distribution as JSON."""
        path = self._report_dir(experiment_id) / "band_distribution.json"
        with open(path, "w") as f:
            json.dump(band_dist, f, indent=2)
        return path

    def save_summary(self, experiment_id: str, metrics: dict) -> Path:
        """Save human-readable summary as text."""
        path = self._report_dir(experiment_id) / "summary.txt"
        lines = [
            f"Experiment: {experiment_id}",
            f"Events evaluated: {metrics.get('num_events', 'N/A')}",
            "",
        ]
        for k in [10, 15, 20]:
            prefix = f"top_{k}"
            hr = metrics.get(f"{prefix}_hit_rate", "N/A")
            b01 = metrics.get(f"{prefix}_band_0_1", "N/A")
            b23 = metrics.get(f"{prefix}_band_2_3", "N/A")
            b45 = metrics.get(f"{prefix}_band_4_5", "N/A")
            es = metrics.get(f"{prefix}_extreme_score", "N/A")
            lines.append(f"Top-{k}:")
            lines.append(f"  Hit rate:       {hr:.4f}" if isinstance(hr, float) else f"  Hit rate: {hr}")
            lines.append(f"  Band 0-1:       {b01:.4f}" if isinstance(b01, float) else f"  Band 0-1: {b01}")
            lines.append(f"  Band 2-3:       {b23:.4f}" if isinstance(b23, float) else f"  Band 2-3: {b23}")
            lines.append(f"  Band 4-5:       {b45:.4f}" if isinstance(b45, float) else f"  Band 4-5: {b45}")
            lines.append(f"  Extreme score:  {es:.4f}" if isinstance(es, float) else f"  Extreme score: {es}")
            lines.append("")

        with open(path, "w") as f:
            f.write("\n".join(lines))
        return path

    def append_run_manifest(
        self,
        experiment_id: str,
        config_snapshot: dict,
        seed: int,
        git_sha: str | None,
        status: str,
    ) -> Path:
        """Append an entry to the run manifest."""
        manifest_path = self._artifacts_dir / "run_manifest.json"
        entries = []
        if manifest_path.exists():
            with open(manifest_path) as f:
                entries = json.load(f)

        entries.append({
            "experiment_id": experiment_id,
            "run_timestamp": datetime.now(timezone.utc).isoformat(),
            "config_snapshot": config_snapshot,
            "seed": seed,
            "git_sha": git_sha,
            "metrics_path": f"artifacts/reports/{experiment_id}/metrics.json",
            "status": status,
        })

        with open(manifest_path, "w") as f:
            json.dump(entries, f, indent=2)
        return manifest_path
