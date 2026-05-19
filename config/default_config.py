from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ExperimentConfig:
    name: str = "fed_hq_lcsmc_federated"
    strategy_mode: str = "fedhq_fine"
    num_clients: int = 10
    rounds: int = 50
    seed: int = 42
    device: str = "auto"
    resume_from_round: int | None = None


@dataclass
class DataConfig:
    data_path: str = "./datasets/road_multi_label.csv"
    test_ratio: float = 0.2
    val_ratio_of_train: float = 0.1
    distribution_dir: str | None = None
    num_workers: int = 4
    pin_memory: bool = True
    max_samples: int | None = None


@dataclass
class PartitionConfig:
    strategy: str = "dirichlet"
    dirichlet_alpha: float = 0.5
    min_client_samples: int = 20
    rebalance_tolerance_ratio: float = 0.15
    partition_retry_attempts: int = 20


@dataclass
class ModelConfig:
    classifier: str = "LCSMCNet"
    base_channels: int = 32
    num_blocks: int = 3
    attention_reduction: int = 4
    temporal_prune_threshold: float = 0.05


@dataclass
class TrainingConfig:
    batch_size: int = 128
    local_epochs: int = 5
    learning_rate: float = 0.001
    optimizer: str = "adam"
    weight_decay: float = 0.0
    client_fraction: float = 1.0


@dataclass
class QuantizationConfig:
    bits: int = 8
    xi: float = 0.2
    area_threshold: float = 0.0625
    fine_adjust_boundary_margin: float = 0.08
    fine_adjust_max_clients: int = 8
    enable_fine_adjustment: bool = True


@dataclass
class EvaluationConfig:
    threshold: float = 0.5
    eval_every_round: bool = True
    checkpoint_every_round: bool = True
    save_confusion_matrix: bool = True
    save_classification_report: bool = True


@dataclass
class OutputsConfig:
    output_dir: str = "./outputs/fed_hq"
    save_checkpoints: bool = True
    save_metrics: bool = True
    save_plots: bool = True
    overwrite_metrics: bool = True


@dataclass
class FedHQConfig:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    data: DataConfig = field(default_factory=DataConfig)
    partition: PartitionConfig = field(default_factory=PartitionConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    outputs: OutputsConfig = field(default_factory=OutputsConfig)

    def validate(self) -> None:
        mode = self.experiment.strategy_mode.lower()
        allowed = {"fedhq_fine", "fedhq_coarse", "all_ptq", "all_qat"}
        if mode not in allowed:
            raise ValueError(f"strategy_mode must be one of {sorted(allowed)}")
        self.experiment.strategy_mode = mode
        if self.experiment.num_clients not in {10, 20, 50}:
            raise ValueError("num_clients must be one of {10, 20, 50}")
        if self.experiment.rounds < 1:
            raise ValueError("rounds must be >= 1")
        if self.experiment.resume_from_round is not None:
            if self.experiment.resume_from_round < 1:
                raise ValueError("experiment.resume_from_round must be >= 1")
            if self.experiment.resume_from_round >= self.experiment.rounds:
                raise ValueError("experiment.resume_from_round must be smaller than experiment.rounds")
        if not (0.0 < float(self.data.test_ratio) < 1.0):
            raise ValueError("data.test_ratio must be in (0, 1)")
        if self.training.local_epochs < 1:
            raise ValueError("local_epochs must be >= 1")
        if self.training.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if not (0 < self.training.client_fraction <= 1):
            raise ValueError("client_fraction must be in (0, 1]")
        if self.quantization.bits != 8:
            raise ValueError("This implementation currently supports INT8 communication quantization.")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def output_root(self) -> Path:
        return Path(self.outputs.output_dir)
