from __future__ import annotations

from pathlib import Path

import pandas as pd
from utils.png import save_line_png


def plot_round_metrics(metrics_csv: str | Path, output_dir: str | Path) -> dict[str, str]:
    metrics_csv = Path(metrics_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not metrics_csv.exists():
        return {}
    df = pd.read_csv(metrics_csv)
    saved = {}
    for metric in ["loss", "accuracy", "f1", "f1_micro", "weighted_f1"]:
        if metric not in df.columns:
            continue
        out = output_dir / f"curve_{metric}.png"
        save_line_png(df[metric].to_numpy(), out)
        saved[metric] = str(out)
    return saved
