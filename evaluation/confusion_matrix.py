from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from utils.png import save_heatmap_png


def save_confusion_matrix_artifacts(matrix: np.ndarray, base_path: str | Path) -> dict[str, str]:
    base = Path(base_path)
    base.parent.mkdir(parents=True, exist_ok=True)
    npy = base.with_suffix(".npy")
    csv = base.with_suffix(".csv")
    png = base.with_suffix(".png")
    np.save(npy, matrix)
    flat = matrix.reshape(matrix.shape[0], -1) if matrix.ndim == 3 else matrix
    pd.DataFrame(flat).to_csv(csv, index=False)

    view = matrix.sum(axis=0) if matrix.ndim == 3 else matrix
    save_heatmap_png(view, png)
    return {"npy": str(npy), "csv": str(csv), "png": str(png)}
