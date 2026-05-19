from __future__ import annotations

import numpy as np
import pandas as pd


class LinearSurrogate:
    def __init__(self) -> None:
        self.weights: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        x1 = np.column_stack([np.ones(len(x)), x])
        self.weights = np.linalg.pinv(x1) @ y

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("Surrogate model is not fitted.")
        x1 = np.column_stack([np.ones(len(x)), x])
        return x1 @ self.weights


def refine_strategy_with_adjustment_module(
    score_df: pd.DataFrame,
    initial_strategy: dict[int, str],
    volume_by_client: dict[int, int],
    *,
    boundary_margin: float = 0.08,
    max_adjust_clients: int = 8,
    random_state: int = 42,
) -> tuple[dict[int, str], pd.DataFrame]:
    rng = np.random.default_rng(random_state)
    final = dict(initial_strategy)
    work = score_df.copy()
    work["volume"] = work["client_id"].map(volume_by_client).fillna(0).astype(float)
    vmax = max(float(work["volume"].max()), 1.0)
    work["volume_norm"] = work["volume"] / vmax
    work["boundary_gap"] = (work["norm_acc"] - work["norm_speed"]).abs()

    x_train = []
    y_train = []
    for _, row in work.iterrows():
        ns = float(row["norm_speed"])
        na = float(row["norm_acc"])
        vn = float(row["volume_norm"])
        for strategy_flag, name in [(1.0, "PTQ"), (0.0, "QAT")]:
            time_cost = (1.2 - 0.7 * ns) * (0.75 if name == "PTQ" else 1.0)
            accuracy_proxy = (0.4 + 0.6 * na) + (0.05 if name == "QAT" else -0.02)
            utility = accuracy_proxy - 0.35 * time_cost + 0.05 * vn + rng.normal(0.0, 0.005)
            x_train.append([ns, na, vn, strategy_flag])
            y_train.append(utility)

    surrogate = LinearSurrogate()
    surrogate.fit(np.array(x_train, dtype=np.float64), np.array(y_train, dtype=np.float64))

    candidates = work.sort_values("boundary_gap", ascending=True)
    candidates = candidates[candidates["boundary_gap"] <= boundary_margin].head(max_adjust_clients)
    logs = []
    for _, row in candidates.iterrows():
        cid = int(row["client_id"])
        x_ptq = np.array([[float(row["norm_speed"]), float(row["norm_acc"]), float(row["volume_norm"]), 1.0]], dtype=np.float64)
        x_qat = np.array([[float(row["norm_speed"]), float(row["norm_acc"]), float(row["volume_norm"]), 0.0]], dtype=np.float64)
        utility_ptq = float(surrogate.predict(x_ptq)[0])
        utility_qat = float(surrogate.predict(x_qat)[0])
        before = final[cid]
        after = "PTQ" if utility_ptq >= utility_qat else "QAT"
        final[cid] = after
        logs.append(
            {
                "client_id": cid,
                "before": before,
                "after": after,
                "utility_ptq": utility_ptq,
                "utility_qat": utility_qat,
                "boundary_gap": float(row["boundary_gap"]),
            }
        )
    return final, pd.DataFrame(logs)
