from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from .schema import TaskInfo


def _find_col(candidates: Sequence[str], columns: Sequence[str]) -> str:
    cols = set(columns)
    for c in candidates:
        if c in cols:
            return c
    lower = {c.lower(): c for c in columns}
    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]
    raise KeyError(f"Cannot find any of {candidates}")


def build_feature_matrix(
    df: pd.DataFrame,
    *,
    timestamp_candidates: Sequence[str] = ("timestamp", "time", "ts"),
    id_candidates: Sequence[str] = ("ID", "id", "can_id"),
) -> np.ndarray:
    ts_col = _find_col(timestamp_candidates, df.columns)
    id_col = _find_col(id_candidates, df.columns)
    data_cols = [c for c in [f"DATA{i}" for i in range(8)] if c in df.columns]
    if len(data_cols) != 8:
        numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in {ts_col, id_col}]
        data_cols = numeric_cols[:8]
    if not data_cols:
        raise ValueError("No CAN payload feature columns found.")

    local = df[[ts_col, id_col] + data_cols].copy().reset_index(drop=True)
    ts = local[ts_col].astype(np.float32).to_numpy()
    delta = np.diff(ts, prepend=ts[0]).astype(np.float32)
    if len(delta) > 1:
        delta[0] = np.median(delta[1:])

    return np.column_stack(
        [
            local[id_col].astype(np.float32).to_numpy(),
            local[data_cols].astype(np.float32).to_numpy(),
            delta,
        ]
    ).astype(np.float32)


def build_targets(df: pd.DataFrame, task_info: TaskInfo) -> np.ndarray:
    if task_info.task_type == "multi-label":
        return df[task_info.label_columns].fillna(0).astype(np.float32).to_numpy()
    col = task_info.label_columns[0]
    if task_info.label_encoder is None:
        raise ValueError("Label encoder missing for single-label task.")
    return task_info.label_encoder.transform(df[col].astype(str)).astype(np.int64)
