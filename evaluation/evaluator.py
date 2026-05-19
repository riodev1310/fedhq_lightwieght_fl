from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from models import build_lcsmc_net

from .metrics import EvaluationResult, compute_metrics


def _build_loss(task_type: str) -> nn.Module:
    return nn.BCEWithLogitsLoss() if task_type == "multi-label" else nn.CrossEntropyLoss()


@torch.no_grad()
def evaluate_state_dict(
    state_dict: dict[str, torch.Tensor],
    x_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    cfg,
    input_dim: int,
    num_outputs: int,
    task_type: str,
    device: torch.device,
) -> EvaluationResult:
    model = build_lcsmc_net(input_dim, num_outputs, cfg).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    logits_chunks = []
    for start in range(0, len(x_eval), cfg.training.batch_size):
        end = min(start + cfg.training.batch_size, len(x_eval))
        xb = torch.from_numpy(x_eval[start:end]).to(device)
        logits_chunks.append(model(xb).detach().cpu())
    logits = torch.cat(logits_chunks, dim=0)
    criterion = _build_loss(task_type)
    if task_type == "multi-label":
        yy = torch.from_numpy(y_eval.astype(np.float32))
        loss = float(criterion(logits, yy).item())
        pred = (torch.sigmoid(logits).numpy() >= cfg.evaluation.threshold).astype(int)
        true = y_eval
    else:
        yy = torch.from_numpy(y_eval.astype(np.int64))
        loss = float(criterion(logits, yy).item())
        pred = logits.argmax(dim=1).numpy()
        true = y_eval
    return compute_metrics(true, pred, loss=loss, task_type=task_type)
