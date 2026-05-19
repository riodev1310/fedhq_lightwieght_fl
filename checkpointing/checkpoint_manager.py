from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch

from utils.serialization import to_jsonable


class CheckpointManager:
    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)

    def server_checkpoint_path(self, strategy_mode: str, num_clients: int, round_idx: int) -> Path:
        return self.output_dir / "checkpoints" / strategy_mode / f"clients_{num_clients}" / f"round_{round_idx:03d}_server.pt"

    def client_metadata_path(self, strategy_mode: str, num_clients: int, round_idx: int, client_id: int) -> Path:
        return self.output_dir / "checkpoints" / strategy_mode / f"clients_{num_clients}" / f"round_{round_idx:03d}" / f"client_{client_id:03d}.pt"

    def save_server_checkpoint(self, *, round_idx: int, server: Any, metrics: Any, config: Any, strategy_map: dict[int, str]) -> Path:
        path = self.server_checkpoint_path(config.experiment.strategy_mode, config.experiment.num_clients, round_idx)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "round_idx": int(round_idx),
            "num_clients": int(config.experiment.num_clients),
            "strategy_mode": config.experiment.strategy_mode,
            "model_state_dict": server.global_state,
            "strategy_map": to_jsonable(strategy_map),
            "data_protocol": "global_train_test_before_partition_v1",
            "metrics": metrics.scalar_dict() if hasattr(metrics, "scalar_dict") else to_jsonable(metrics),
            "config_snapshot": to_jsonable(config),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "random_seed": int(config.experiment.seed),
        }
        torch.save(payload, path)
        return path

    def load_server_checkpoint(
        self,
        strategy_mode: str,
        num_clients: int,
        round_idx: int,
        *,
        map_location: str = "cpu",
    ) -> dict[str, Any]:
        path = self.server_checkpoint_path(strategy_mode, num_clients, round_idx)
        if not path.exists():
            raise FileNotFoundError(path)
        try:
            return torch.load(path, map_location=map_location, weights_only=False)
        except TypeError:
            return torch.load(path, map_location=map_location)

    def save_client_metadata(self, *, round_idx: int, update: dict[str, Any], config: Any) -> Path:
        path = self.client_metadata_path(config.experiment.strategy_mode, config.experiment.num_clients, round_idx, int(update["client_id"]))
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "round_idx": int(round_idx),
            "client_id": int(update["client_id"]),
            "strategy": update["strategy"],
            "num_samples": int(update["num_samples"]),
            "train_loss": float(update["train_loss"]),
            "label_coverage": to_jsonable(update["label_coverage"]),
            "config_snapshot": to_jsonable(config),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        torch.save(payload, path)
        return path
