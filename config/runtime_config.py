from __future__ import annotations

import argparse
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

from .default_config import FedHQConfig
from .paths import resolve_project_path


def str_to_bool(value: str | bool | None) -> bool | None:
    if value is None or isinstance(value, bool):
        return value
    lowered = value.strip().lower()
    if lowered in {"1", "true", "yes", "y", "on"}:
        return True
    if lowered in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Cannot parse boolean value: {value}")


def _merge_dataclass(instance: Any, updates: dict[str, Any]) -> Any:
    for f in fields(instance):
        if f.name not in updates:
            continue
        current = getattr(instance, f.name)
        value = updates[f.name]
        if is_dataclass(current) and isinstance(value, dict):
            _merge_dataclass(current, value)
        else:
            setattr(instance, f.name, value)
    return instance


def load_config(config_path: str | Path | None = None) -> FedHQConfig:
    path = Path(config_path) if config_path else Path("configs") / "fed_hq_default.yaml"
    path = resolve_project_path(path)
    cfg = FedHQConfig()
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        _merge_dataclass(cfg, raw)
    cfg.validate()
    return cfg


def build_config_from_args(args: argparse.Namespace) -> FedHQConfig:
    cfg = load_config(args.config)
    if getattr(args, "strategy_mode", None) is not None:
        cfg.experiment.strategy_mode = str(args.strategy_mode)
    if getattr(args, "num_clients", None) is not None:
        cfg.experiment.num_clients = int(args.num_clients)
    if getattr(args, "rounds", None) is not None:
        cfg.experiment.rounds = int(args.rounds)
    if getattr(args, "resume_from_round", None) is not None:
        cfg.experiment.resume_from_round = int(args.resume_from_round)
    if getattr(args, "seed", None) is not None:
        cfg.experiment.seed = int(args.seed)
    if getattr(args, "device", None) is not None:
        cfg.experiment.device = str(args.device)
    if getattr(args, "data_path", None) is not None:
        cfg.data.data_path = str(args.data_path)
    if getattr(args, "test_ratio", None) is not None:
        cfg.data.test_ratio = float(args.test_ratio)
    if getattr(args, "distribution_dir", None) is not None:
        cfg.data.distribution_dir = str(args.distribution_dir)
    if getattr(args, "output_dir", None) is not None:
        cfg.outputs.output_dir = str(args.output_dir)
    if getattr(args, "max_samples", None) is not None:
        cfg.data.max_samples = int(args.max_samples)
    if getattr(args, "num_workers", None) is not None:
        cfg.data.num_workers = int(args.num_workers)
    if getattr(args, "local_epochs", None) is not None:
        cfg.training.local_epochs = int(args.local_epochs)
    if getattr(args, "batch_size", None) is not None:
        cfg.training.batch_size = int(args.batch_size)
    if getattr(args, "client_fraction", None) is not None:
        cfg.training.client_fraction = float(args.client_fraction)
    if getattr(args, "eval_every_round", None) is not None:
        cfg.evaluation.eval_every_round = bool(args.eval_every_round)
    if getattr(args, "save_every_round", None) is not None:
        cfg.evaluation.checkpoint_every_round = bool(args.save_every_round)
    if getattr(args, "min_client_samples", None) is not None:
        cfg.partition.min_client_samples = int(args.min_client_samples)
    cfg.validate()
    return cfg
