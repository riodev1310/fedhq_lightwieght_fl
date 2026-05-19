from __future__ import annotations

import numpy as np
import pandas as pd


def label_coverage(indices: np.ndarray, y: np.ndarray, task_type: str) -> list[int]:
    idx = np.asarray(indices, dtype=np.int64)
    if len(idx) == 0:
        return []
    if task_type == "multi-label":
        return np.where(y[idx].sum(axis=0) > 0)[0].astype(int).tolist()
    return sorted(np.unique(y[idx]).astype(int).tolist())


def partition_stats(partition: list[np.ndarray], labels: np.ndarray) -> pd.DataFrame:
    global_labels = set(np.unique(labels).tolist())
    rows = []
    for cid, arr in enumerate(partition):
        local = set(labels[arr].tolist()) if len(arr) else set()
        missing = sorted(global_labels - local)
        rows.append(
            {
                "client_id": cid,
                "num_samples": int(len(arr)),
                "num_labels_present": int(len(local)),
                "missing_labels": ",".join(map(str, missing)),
            }
        )
    return pd.DataFrame(rows)
