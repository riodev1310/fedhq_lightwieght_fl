from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from data import FedHQTabularDataset


def build_optimizer(model: nn.Module, cfg) -> torch.optim.Optimizer:
    name = cfg.training.optimizer.lower()
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=cfg.training.learning_rate, momentum=0.9, weight_decay=cfg.training.weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=cfg.training.learning_rate, weight_decay=cfg.training.weight_decay)
    return torch.optim.Adam(model.parameters(), lr=cfg.training.learning_rate, weight_decay=cfg.training.weight_decay)


def build_loss(task_type: str) -> nn.Module:
    return nn.BCEWithLogitsLoss() if task_type == "multi-label" else nn.CrossEntropyLoss()


def make_loader(dataset: FedHQTabularDataset, indices, cfg, shuffle: bool) -> DataLoader:
    sub = Subset(dataset, [int(x) for x in indices])
    return DataLoader(
        sub,
        batch_size=cfg.training.batch_size,
        shuffle=shuffle,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory and torch.cuda.is_available(),
    )


def run_local_epochs(model: nn.Module, loader: DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer, *, task_type: str, cfg, device: torch.device) -> float:
    model.train()
    total_loss = 0.0
    total_n = 0
    for _ in range(cfg.training.local_epochs):
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb.float() if task_type == "multi-label" else yb.long())
            loss.backward()
            optimizer.step()
            bs = xb.size(0)
            total_loss += float(loss.item()) * bs
            total_n += bs
    return total_loss / max(total_n, 1)
