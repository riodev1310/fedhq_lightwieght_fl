from __future__ import annotations

import torch

from evaluation import evaluate_state_dict
from models import build_lcsmc_net

from .aggregation import FedAvgAggregator


class FedHQServer:
    def __init__(self, *, cfg, input_dim: int, num_outputs: int, task_type: str, device: torch.device) -> None:
        self.cfg = cfg
        self.input_dim = input_dim
        self.num_outputs = num_outputs
        self.task_type = task_type
        self.device = device
        self.aggregator = FedAvgAggregator()
        model = build_lcsmc_net(input_dim, num_outputs, cfg).cpu()
        self.global_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        self.last_aggregation: dict[str, object] = {}

    def aggregate(self, updates: list[dict], round_idx: int) -> dict[str, object]:
        self.global_state = self.aggregator.aggregate(self.global_state, updates)
        self.last_aggregation = {
            "round_idx": int(round_idx),
            "active_clients": len(updates),
            "aggregated_samples": int(sum(u["num_samples"] for u in updates)),
        }
        return self.last_aggregation

    def evaluate(self, x_eval, y_eval):
        return evaluate_state_dict(
            self.global_state,
            x_eval,
            y_eval,
            cfg=self.cfg,
            input_dim=self.input_dim,
            num_outputs=self.num_outputs,
            task_type=self.task_type,
            device=self.device,
        )
