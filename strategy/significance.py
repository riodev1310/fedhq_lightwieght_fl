from __future__ import annotations

import math

import numpy as np
import pandas as pd


def client_speed_significance(
    num_samples: int,
    memory_gb: float,
    compute_score: float,
    batch_size: int,
    local_epochs: int,
    model_param_count: int,
    alpha_memory: float = 0.7,
    beta_compute: float = 0.8,
) -> float:
    effective_memory = max(alpha_memory * memory_gb, 1e-6)
    effective_compute = max(beta_compute * compute_score, 1e-6)
    hardware = effective_memory * effective_compute
    batches = max(math.ceil(num_samples / max(batch_size, 1)), 1)
    return float((batches * local_epochs * max(model_param_count, 1)) / hardware)


def client_accuracy_significance(client_indices: np.ndarray, labels: np.ndarray, global_distribution: np.ndarray, alpha: float = 0.5) -> float:
    idx = np.asarray(client_indices, dtype=np.int64)
    local = labels[idx]
    if len(local) == 0:
        return 0.0
    counts = np.bincount(local, minlength=len(global_distribution)).astype(np.float64)
    dist = counts / max(counts.sum(), 1.0)
    divergence = np.abs(dist - global_distribution).sum()
    return float((len(local) ** (-alpha)) * divergence)


def normalize_significance_scores(speed_scores: dict[int, float], acc_scores: dict[int, float]) -> pd.DataFrame:
    ids = sorted(speed_scores)
    speed = np.array([speed_scores[i] for i in ids], dtype=np.float64)
    acc = np.array([acc_scores[i] for i in ids], dtype=np.float64)

    def norm(x: np.ndarray) -> np.ndarray:
        lo, hi = float(x.min()), float(x.max())
        if math.isclose(lo, hi):
            return np.full_like(x, 0.5)
        return (x - lo) / (hi - lo)

    return pd.DataFrame(
        {
            "client_id": ids,
            "speed_sig": speed,
            "acc_sig": acc,
            "norm_speed": norm(speed),
            "norm_acc": norm(acc),
        }
    )
