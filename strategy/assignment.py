from __future__ import annotations

from typing import Any

import pandas as pd


def assign_initial_quantization_strategy(score_df: pd.DataFrame, xi: float = 0.2, area_threshold: float = 0.0625) -> tuple[dict[int, str], pd.DataFrame]:
    strategy: dict[int, str] = {}
    rows: list[dict[str, Any]] = []
    for _, row in score_df.iterrows():
        cid = int(row["client_id"])
        ns = float(row["norm_speed"])
        na = float(row["norm_acc"])
        area = 0.5 * ns * na
        if area < area_threshold:
            selected = "PTQ"
            reason = "unimportant_area"
        else:
            selected = "PTQ" if (na - ns + xi) >= 0 else "QAT"
            reason = "tradeoff_boundary"
        strategy[cid] = selected
        rows.append(
            {
                "client_id": cid,
                "norm_speed": ns,
                "norm_acc": na,
                "area": area,
                "strategy": selected,
                "reason": reason,
                "xi": xi,
            }
        )
    return strategy, pd.DataFrame(rows)
