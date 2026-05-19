from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from data import FedHQTabularDataset
from models import build_lcsmc_net
from partition import label_coverage
from quantization import prepare_model_for_strategy, quantize_state_dict

from .trainer import build_loss, build_optimizer, make_loader, run_local_epochs


@dataclass
class FedHQClient:
    client_id: int
    indices: np.ndarray
    strategy: str
    dataset: FedHQTabularDataset
    cfg: Any
    input_dim: int
    num_outputs: int
    task_type: str
    device: torch.device

    def train_one_round(self, global_state: dict[str, torch.Tensor], round_idx: int) -> dict[str, Any]:
        model = build_lcsmc_net(self.input_dim, self.num_outputs, self.cfg).to(self.device)
        model.load_state_dict(global_state, strict=True)
        prepare_model_for_strategy(model, self.strategy)
        loader = make_loader(self.dataset, self.indices, self.cfg, shuffle=True)
        optimizer = build_optimizer(model, self.cfg)
        loss = run_local_epochs(model, loader, build_loss(self.task_type), optimizer, task_type=self.task_type, cfg=self.cfg, device=self.device)
        fp32_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        return {
            "client_id": self.client_id,
            "round_idx": round_idx,
            "strategy": self.strategy,
            "num_samples": int(len(self.indices)),
            "train_loss": float(loss),
            "comm_payload": quantize_state_dict(fp32_state, bits=self.cfg.quantization.bits),
            "label_coverage": label_coverage(self.indices, self.dataset.y, self.task_type),
        }
