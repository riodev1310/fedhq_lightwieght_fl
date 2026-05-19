from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from checkpointing import CheckpointManager
from config.default_config import FedHQConfig
from config.paths import resolve_project_path
from data import FedHQTabularDataset, prepare_data
from federated.client import FedHQClient
from federated.server import FedHQServer
from models import build_lcsmc_net
from partition import build_partition_with_retry, compute_partition_integrity, partition_stats
from reporting import MetricsRecorder, save_results_summary
from strategy import (
    assign_initial_quantization_strategy,
    client_accuracy_significance,
    client_speed_significance,
    normalize_significance_scores,
    refine_strategy_with_adjustment_module,
)
from utils import configure_logging, resolve_device, set_seed


class FedHQOrchestrator:
    def __init__(self, config: FedHQConfig) -> None:
        self.config = config
        self.output_dir = Path(config.outputs.output_dir)
        self.device = resolve_device(config.experiment.device)
        self.logger = configure_logging(self.output_dir / "logs")
        self.checkpoints = CheckpointManager(self.output_dir)
        self.metrics = MetricsRecorder(
            self.output_dir,
            strategy_mode=config.experiment.strategy_mode,
            num_clients=config.experiment.num_clients,
            overwrite=config.outputs.overwrite_metrics and config.experiment.resume_from_round is None,
        )
        self.data_bundle = None
        self.partition_pack: dict[str, Any] | None = None
        self.clients: list[FedHQClient] = []
        self.server: FedHQServer | None = None
        self.strategy_map: dict[int, str] = {}
        self.round_rows: list[dict[str, Any]] = []
        self.resume_checkpoint: dict[str, Any] | None = None

    def setup(self) -> None:
        cfg = self.config
        set_seed(cfg.experiment.seed)
        if cfg.experiment.resume_from_round is not None:
            self.resume_checkpoint = self._load_resume_checkpoint()
            self.metrics.prune_after_round(cfg.experiment.resume_from_round)
        self.logger.info("Preparing FedHQ data from %s", cfg.data.data_path)
        self.data_bundle = prepare_data(cfg)
        self.logger.info(
            "Dataset prepared: train=%d test=%d split_source=%s task=%s outputs=%d",
            len(self.data_bundle.train_x),
            len(self.data_bundle.test_x),
            self.data_bundle.split_source,
            self.data_bundle.task_type,
            self.data_bundle.num_outputs,
        )

        self.partition_pack = self._load_partition_from_distribution_dir()
        if self.partition_pack is None:
            self.partition_pack = build_partition_with_retry(
                self.data_bundle.train_partition_labels,
                cfg.experiment.num_clients,
                cfg,
                cfg.experiment.seed,
            )
        partition = self.partition_pack["partition"]
        self._save_partition_artifacts(partition)

        score_df, coarse_df, fine_df = self._assign_strategies(partition)
        if self.resume_checkpoint is not None:
            self._restore_strategy_map_from_checkpoint(self.resume_checkpoint)
        self._save_strategy_artifacts(score_df, coarse_df, fine_df)

        train_ds = FedHQTabularDataset(self.data_bundle.train_x, self.data_bundle.train_y, self.data_bundle.task_type)
        self.clients = [
            FedHQClient(
                client_id=cid,
                indices=indices,
                strategy=self.strategy_map[cid],
                dataset=train_ds,
                cfg=cfg,
                input_dim=self.data_bundle.num_features,
                num_outputs=self.data_bundle.num_outputs,
                task_type=self.data_bundle.task_type,
                device=self.device,
            )
            for cid, indices in enumerate(partition)
        ]
        self.server = FedHQServer(
            cfg=cfg,
            input_dim=self.data_bundle.num_features,
            num_outputs=self.data_bundle.num_outputs,
            task_type=self.data_bundle.task_type,
            device=self.device,
        )
        if self.resume_checkpoint is not None:
            self._restore_server_from_checkpoint(self.resume_checkpoint)

    def run(self) -> dict[str, Any]:
        if self.server is None:
            self.setup()
        assert self.server is not None
        assert self.data_bundle is not None
        start = time.time()
        rng = np.random.default_rng(self.config.experiment.seed + self.config.experiment.num_clients)

        start_round = (self.config.experiment.resume_from_round or 0) + 1
        for round_idx in range(start_round, self.config.experiment.rounds + 1):
            self.logger.info("Starting round %03d/%03d", round_idx, self.config.experiment.rounds)
            round_start = time.time()
            active_clients = self._select_active_clients(rng)
            updates = [client.train_one_round(self.server.global_state, round_idx) for client in active_clients]
            aggregation = self.server.aggregate(updates, round_idx)

            if self.config.evaluation.eval_every_round:
                metrics = self.server.evaluate(self.data_bundle.test_x, self.data_bundle.test_y)
                extra = {
                    **self._round_extra(updates, aggregation, round_start),
                    "eval_scope": "global_test",
                    "eval_samples": int(len(self.data_bundle.test_x)),
                }
                self.metrics.log_round_metrics(round_idx, metrics, extra=extra)
                if self.config.evaluation.save_classification_report:
                    self.metrics.save_classification_report(round_idx, metrics)
                if self.config.evaluation.save_confusion_matrix:
                    self.metrics.save_confusion_matrix(round_idx, metrics)
                if self._should_checkpoint():
                    self.checkpoints.save_server_checkpoint(
                        round_idx=round_idx,
                        server=self.server,
                        metrics=metrics,
                        config=self.config,
                        strategy_map=self.strategy_map,
                    )
                    for update in updates:
                        self.checkpoints.save_client_metadata(round_idx=round_idx, update=update, config=self.config)
                row = {"round_idx": round_idx, **metrics.scalar_dict(), **extra}
                self.round_rows.append(row)
                self.logger.info("Finished round %03d | test_loss=%.6f | f1=%.6f", round_idx, metrics.loss, metrics.f1)
            else:
                self.logger.info("Finished round %03d | evaluation skipped", round_idx)

        test_metrics = self.server.evaluate(self.data_bundle.test_x, self.data_bundle.test_y)
        summary = {
            "experiment": self.config.experiment.name,
            "strategy_mode": self.config.experiment.strategy_mode,
            "num_clients": self.config.experiment.num_clients,
            "rounds": self.config.experiment.rounds,
            "evaluation_records": self._count_evaluation_records(),
            "device": str(self.device),
            "elapsed_sec": time.time() - start,
            "output_dir": str(self.output_dir),
            "resumed_from_round": self.config.experiment.resume_from_round,
            "test_metrics": test_metrics.scalar_dict(),
            "ptq_clients": sum(1 for v in self.strategy_map.values() if v == "PTQ"),
            "qat_clients": sum(1 for v in self.strategy_map.values() if v == "QAT"),
        }
        if self.round_rows:
            summary.update(self.round_rows[-1])
        save_results_summary(summary, self.output_dir)
        if self.config.outputs.save_plots:
            from reporting.plots import plot_round_metrics

            plot_round_metrics(
                self.metrics.round_csv,
                self.output_dir / "plots" / self.config.experiment.strategy_mode / f"clients_{self.config.experiment.num_clients}",
            )
        return summary

    def _load_resume_checkpoint(self) -> dict[str, Any]:
        resume_round = self.config.experiment.resume_from_round
        assert resume_round is not None
        checkpoint = self.checkpoints.load_server_checkpoint(
            self.config.experiment.strategy_mode,
            self.config.experiment.num_clients,
            resume_round,
            map_location="cpu",
        )
        self._validate_resume_checkpoint(checkpoint)
        self.logger.info(
            "Loaded FedHQ server checkpoint from round %03d; metrics after this round will be pruned before append.",
            resume_round,
        )
        return checkpoint

    def _validate_resume_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        resume_round = self.config.experiment.resume_from_round
        if int(checkpoint.get("round_idx", -1)) != int(resume_round):
            raise ValueError(f"Checkpoint round mismatch: {checkpoint.get('round_idx')} != {resume_round}")
        if int(checkpoint.get("num_clients", -1)) != int(self.config.experiment.num_clients):
            raise ValueError("Checkpoint num_clients does not match current config.")
        if str(checkpoint.get("strategy_mode", "")) != str(self.config.experiment.strategy_mode):
            raise ValueError("Checkpoint strategy_mode does not match current config.")
        if int(checkpoint.get("random_seed", -1)) != int(self.config.experiment.seed):
            raise ValueError("Checkpoint random_seed does not match current config.")
        if checkpoint.get("data_protocol") != "global_train_test_before_partition_v1":
            raise ValueError(
                "Checkpoint was not created with the current global train/test-before-partition protocol. "
                "Start a new FedHQ run instead of resuming this checkpoint."
            )

        snapshot = checkpoint.get("config_snapshot", {})
        self._require_snapshot_value(snapshot, ("training", "batch_size"), self.config.training.batch_size)
        self._require_snapshot_value(snapshot, ("training", "local_epochs"), self.config.training.local_epochs)
        self._require_snapshot_value(snapshot, ("training", "client_fraction"), self.config.training.client_fraction)
        self._require_snapshot_value(snapshot, ("model", "base_channels"), self.config.model.base_channels)
        self._require_snapshot_value(snapshot, ("model", "num_blocks"), self.config.model.num_blocks)
        self._require_snapshot_value(snapshot, ("quantization", "bits"), self.config.quantization.bits)
        self._require_snapshot_value(snapshot, ("data", "test_ratio"), self.config.data.test_ratio)
        self._require_snapshot_value(snapshot, ("data", "max_samples"), self.config.data.max_samples)
        self._require_snapshot_value(snapshot, ("partition", "dirichlet_alpha"), self.config.partition.dirichlet_alpha)
        self._require_snapshot_value(snapshot, ("partition", "min_client_samples"), self.config.partition.min_client_samples)

    def _require_snapshot_value(self, snapshot: dict[str, Any], path: tuple[str, ...], expected: Any) -> None:
        current: Any = snapshot
        for key in path:
            if not isinstance(current, dict) or key not in current:
                return
            current = current[key]
        if current != expected:
            dotted = ".".join(path)
            raise ValueError(f"Checkpoint config mismatch for {dotted}: {current!r} != {expected!r}")

    def _restore_strategy_map_from_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        raw_map = checkpoint.get("strategy_map") or {}
        restored = {int(k): str(v) for k, v in raw_map.items()}
        expected_ids = set(range(self.config.experiment.num_clients))
        if set(restored) != expected_ids:
            raise ValueError("Checkpoint strategy_map does not cover all clients.")
        if self.strategy_map and restored != self.strategy_map:
            self.logger.warning("Generated strategy map differs from checkpoint; using checkpoint strategy map for resume.")
        self.strategy_map = restored

    def _restore_server_from_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        assert self.server is not None
        state = checkpoint.get("model_state_dict")
        if not isinstance(state, dict) or not state:
            raise ValueError("Checkpoint does not contain a valid model_state_dict.")
        self.server.global_state = {
            str(k): v.detach().cpu().clone() if torch.is_tensor(v) else torch.as_tensor(v).detach().cpu().clone()
            for k, v in state.items()
        }
        self.server.last_aggregation = {
            "round_idx": int(checkpoint["round_idx"]),
            "active_clients": self.config.experiment.num_clients,
            "restored_from_server_checkpoint": True,
        }
        self.logger.info("Restored FedHQ server global state from round %03d.", int(checkpoint["round_idx"]))

    def _assign_strategies(self, partition: list[np.ndarray]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        assert self.data_bundle is not None
        cfg = self.config
        if cfg.experiment.strategy_mode == "all_ptq":
            self.strategy_map = {cid: "PTQ" for cid in range(len(partition))}
            return pd.DataFrame(), pd.DataFrame({"client_id": list(self.strategy_map), "strategy": "PTQ"}), pd.DataFrame()
        if cfg.experiment.strategy_mode == "all_qat":
            self.strategy_map = {cid: "QAT" for cid in range(len(partition))}
            return pd.DataFrame(), pd.DataFrame({"client_id": list(self.strategy_map), "strategy": "QAT"}), pd.DataFrame()

        rng = np.random.default_rng(cfg.experiment.seed + cfg.experiment.num_clients)
        memory_gb = rng.uniform(1.0, 8.0, size=len(partition))
        compute_score = rng.uniform(0.6, 2.0, size=len(partition))
        tmp_model = build_lcsmc_net(self.data_bundle.num_features, self.data_bundle.num_outputs, cfg)
        param_count = sum(p.numel() for p in tmp_model.parameters())

        labels = self.data_bundle.train_partition_labels
        n_partition_labels = int(labels.max()) + 1 if len(labels) else self.data_bundle.num_outputs
        global_dist = np.bincount(labels, minlength=n_partition_labels).astype(np.float64)
        global_dist = global_dist / max(global_dist.sum(), 1.0)
        speed_scores: dict[int, float] = {}
        acc_scores: dict[int, float] = {}
        volumes: dict[int, int] = {}
        for cid, idx in enumerate(partition):
            volumes[cid] = int(len(idx))
            speed_scores[cid] = client_speed_significance(
                len(idx),
                float(memory_gb[cid]),
                float(compute_score[cid]),
                cfg.training.batch_size,
                cfg.training.local_epochs,
                param_count,
            )
            acc_scores[cid] = client_accuracy_significance(idx, labels, global_dist)

        score_df = normalize_significance_scores(speed_scores, acc_scores)
        coarse_map, coarse_df = assign_initial_quantization_strategy(
            score_df,
            xi=cfg.quantization.xi,
            area_threshold=cfg.quantization.area_threshold,
        )
        if cfg.experiment.strategy_mode == "fedhq_fine" and cfg.quantization.enable_fine_adjustment:
            self.strategy_map, fine_df = refine_strategy_with_adjustment_module(
                score_df,
                coarse_map,
                volumes,
                boundary_margin=cfg.quantization.fine_adjust_boundary_margin,
                max_adjust_clients=cfg.quantization.fine_adjust_max_clients,
                random_state=cfg.experiment.seed,
            )
        else:
            self.strategy_map = coarse_map
            fine_df = pd.DataFrame()
        return score_df, coarse_df, fine_df

    def _save_strategy_artifacts(self, score_df: pd.DataFrame, coarse_df: pd.DataFrame, fine_df: pd.DataFrame) -> None:
        root = self.output_dir / "metrics" / self.config.experiment.strategy_mode / f"clients_{self.config.experiment.num_clients}"
        root.mkdir(parents=True, exist_ok=True)
        if not score_df.empty:
            score_df.to_csv(root / "significance_scores.csv", index=False)
        coarse_df.to_csv(root / "strategy_assignment_coarse.csv", index=False)
        fine_df.to_csv(root / "strategy_assignment_fine_adjustment.csv", index=False)
        pd.DataFrame([{"client_id": k, "strategy": v} for k, v in sorted(self.strategy_map.items())]).to_csv(root / "strategy_assignment_final.csv", index=False)

    def _distribution_dir(self) -> Path:
        if self.config.data.distribution_dir:
            return resolve_project_path(self.config.data.distribution_dir)
        return (
            self.output_dir
            / "distribution"
            / f"seed_{self.config.experiment.seed}"
            / f"test_ratio_{self.config.data.test_ratio:.2f}"
            / f"dirichlet_alpha_{self.config.partition.dirichlet_alpha}"
            / f"clients_{self.config.experiment.num_clients}"
        )

    def _load_partition_from_distribution_dir(self) -> dict[str, Any] | None:
        if not self.config.data.distribution_dir:
            return None
        assert self.data_bundle is not None
        root = self._distribution_dir()
        partition_path = root / "client_train_indices.npz"
        if not partition_path.exists():
            return None

        loaded = np.load(partition_path)
        partition = [
            loaded[f"client_{cid:03d}"].astype(np.int64)
            for cid in range(self.config.experiment.num_clients)
            if f"client_{cid:03d}" in loaded.files
        ]
        if len(partition) != self.config.experiment.num_clients:
            raise ValueError(
                f"Distribution partition at {partition_path} has {len(partition)} clients; "
                f"expected {self.config.experiment.num_clients}."
            )
        flat = np.concatenate(partition) if partition else np.array([], dtype=np.int64)
        if len(flat) == 0 or flat.min() < 0 or flat.max() >= len(self.data_bundle.train_x):
            raise ValueError(
                f"Distribution partition at {partition_path} has indices outside the train dataset size "
                f"{len(self.data_bundle.train_x)}."
            )
        integrity = compute_partition_integrity(partition, len(self.data_bundle.train_x))
        if not integrity["covers_all"] or integrity["duplicate_count"] != 0:
            raise ValueError(f"Distribution partition at {partition_path} is invalid: {integrity}")

        self.logger.info("Loaded train partition from shared distribution artifact: %s", partition_path)
        return {
            "partition": partition,
            "integrity": integrity,
            "repaired_clients": [],
            "seed": self.config.experiment.seed,
            "attempt": -1,
            "source": "loaded_distribution",
        }

    def _save_partition_artifacts(self, partition: list[np.ndarray]) -> None:
        assert self.data_bundle is not None
        assert self.partition_pack is not None
        root = self.output_dir / "metrics" / self.config.experiment.strategy_mode / f"clients_{self.config.experiment.num_clients}"
        root.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([self.partition_pack["integrity"]]).to_csv(root / "partition_integrity.csv", index=False)
        partition_stats(partition, self.data_bundle.train_partition_labels).to_csv(root / "client_split_summary.csv", index=False)
        pd.DataFrame(
            [
                {
                    "split": "train",
                    "num_samples": int(len(self.data_bundle.train_x)),
                    "source": self.data_bundle.split_source,
                    "test_ratio": float(self.config.data.test_ratio),
                    "seed": int(self.config.experiment.seed),
                },
                {
                    "split": "test",
                    "num_samples": int(len(self.data_bundle.test_x)),
                    "source": self.data_bundle.split_source,
                    "test_ratio": float(self.config.data.test_ratio),
                    "seed": int(self.config.experiment.seed),
                },
            ]
        ).to_csv(root / "global_train_test_split_summary.csv", index=False)

        distribution_dir = self._distribution_dir()
        distribution_dir.mkdir(parents=True, exist_ok=True)
        np.save(distribution_dir / "global_train_indices.npy", self.data_bundle.train_indices)
        np.save(distribution_dir / "global_test_indices.npy", self.data_bundle.test_indices)
        np.savez_compressed(
            distribution_dir / "client_train_indices.npz",
            **{f"client_{cid:03d}": idx for cid, idx in enumerate(partition)},
        )
        partition_stats(partition, self.data_bundle.train_partition_labels).to_csv(distribution_dir / "client_train_split_summary.csv", index=False)
        pd.DataFrame([self.partition_pack["integrity"]]).to_csv(distribution_dir / "partition_integrity.csv", index=False)
        pd.DataFrame(
            [
                {
                    "data_path": self.config.data.data_path,
                    "num_clients": int(self.config.experiment.num_clients),
                    "train_samples": int(len(self.data_bundle.train_x)),
                    "test_samples": int(len(self.data_bundle.test_x)),
                    "test_ratio": float(self.config.data.test_ratio),
                    "seed": int(self.config.experiment.seed),
                    "partition_seed": int(self.partition_pack.get("seed", self.config.experiment.seed)),
                    "partition_attempt": int(self.partition_pack.get("attempt", 0)),
                    "dirichlet_alpha": float(self.config.partition.dirichlet_alpha),
                    "split_source": self.data_bundle.split_source,
                }
            ]
        ).to_csv(distribution_dir / "metadata.csv", index=False)

    def _select_active_clients(self, rng: np.random.Generator) -> list[FedHQClient]:
        if self.config.training.client_fraction >= 1.0:
            return self.clients
        count = max(1, int(len(self.clients) * self.config.training.client_fraction))
        selected = set(rng.choice([c.client_id for c in self.clients], size=count, replace=False).tolist())
        return [c for c in self.clients if c.client_id in selected]

    def _round_extra(self, updates: list[dict[str, Any]], aggregation: dict[str, object], round_start: float) -> dict[str, Any]:
        n_ptq = sum(1 for u in updates if u["strategy"] == "PTQ")
        n_qat = sum(1 for u in updates if u["strategy"] == "QAT")
        return {
            **aggregation,
            "mean_train_loss": float(np.mean([u["train_loss"] for u in updates])) if updates else 0.0,
            "round_time_actual_seconds": time.time() - round_start,
            "num_clients_ptq": int(n_ptq),
            "num_clients_qat": int(n_qat),
            "label_coverage_union": ",".join(map(str, sorted(set().union(*[set(u["label_coverage"]) for u in updates]) if updates else set()))),
        }

    def _should_checkpoint(self) -> bool:
        return bool(self.config.outputs.save_checkpoints and self.config.evaluation.checkpoint_every_round)

    def _count_evaluation_records(self) -> int:
        if self.metrics.round_csv.exists():
            return int(len(pd.read_csv(self.metrics.round_csv)))
        return len(self.round_rows)


class FedHQExperiment:
    def __init__(self, config: FedHQConfig) -> None:
        self.config = config

    def run(self) -> dict[str, Any]:
        return FedHQOrchestrator(self.config).run()
