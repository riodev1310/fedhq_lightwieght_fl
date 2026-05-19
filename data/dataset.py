from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from config.paths import resolve_project_path

from .preprocessing import build_feature_matrix, build_targets
from .schema import DatasetSchemaReport, TaskInfo, build_task_info, inspect_dataset_schema


@dataclass
class FedHQDataBundle:
    train_x: np.ndarray
    val_x: np.ndarray
    test_x: np.ndarray
    train_y: np.ndarray
    val_y: np.ndarray
    test_y: np.ndarray
    train_partition_labels: np.ndarray
    test_partition_labels: np.ndarray
    train_indices: np.ndarray
    test_indices: np.ndarray
    split_source: str
    task_info: TaskInfo
    schema: DatasetSchemaReport
    scaler: StandardScaler

    @property
    def num_features(self) -> int:
        return int(self.train_x.shape[1])

    @property
    def num_outputs(self) -> int:
        return int(self.task_info.num_outputs)

    @property
    def task_type(self) -> str:
        return self.task_info.task_type


class FedHQTabularDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, task_type: str) -> None:
        self.x = x.astype(np.float32)
        self.y = y
        self.task_type = task_type

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        x = torch.from_numpy(self.x[idx])
        if self.task_type == "multi-label":
            y = torch.from_numpy(self.y[idx].astype(np.float32))
        else:
            y = torch.tensor(int(self.y[idx]), dtype=torch.long)
        return x, y


def _load_dataframe(data_path: str, max_samples: int | None) -> pd.DataFrame:
    path = resolve_project_path(Path(data_path))
    if not path.exists():
        raise FileNotFoundError(path)
    dtype_map = {
        "timestamp": "float32",
        "ID": "int32",
        **{f"DATA{i}": "int16" for i in range(8)},
        "label": "int16",
    }
    kwargs = {"nrows": max_samples} if max_samples else {}
    header = pd.read_csv(path, nrows=0)
    df = pd.read_csv(path, dtype={k: v for k, v in dtype_map.items() if k in header.columns}, **kwargs)
    return df.dropna().reset_index(drop=True)


def _split_without_leakage(
    df: pd.DataFrame,
    partition_key: pd.Series,
    seed: int,
    test_ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    idx = np.arange(len(df))
    counts = partition_key.value_counts()
    n_classes = int(len(counts))
    n_test = int(np.ceil(len(idx) * float(test_ratio)))
    n_train = int(len(idx) - n_test)
    can_stratify = len(counts) > 0 and counts.min() >= 2 and n_test >= n_classes and n_train >= n_classes
    strat_main = partition_key if can_stratify else None
    train_idx, test_idx = train_test_split(idx, test_size=test_ratio, random_state=seed, shuffle=True, stratify=strat_main)
    if set(train_idx) & set(test_idx):
        raise RuntimeError("Leakage detected in split indices.")
    return np.sort(train_idx.astype(np.int64)), np.sort(test_idx.astype(np.int64))


def _load_split_indices(split_dir: str | Path | None, n_samples: int) -> tuple[np.ndarray, np.ndarray] | None:
    if split_dir is None:
        return None
    root = resolve_project_path(split_dir)
    train_path = root / "global_train_indices.npy"
    test_path = root / "global_test_indices.npy"
    if not train_path.exists() or not test_path.exists():
        return None
    train_idx = np.load(train_path).astype(np.int64)
    test_idx = np.load(test_path).astype(np.int64)
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError(f"Distribution split at {root} has empty train/test indices.")
    if train_idx.min() < 0 or test_idx.min() < 0 or train_idx.max() >= n_samples or test_idx.max() >= n_samples:
        raise ValueError(f"Distribution split at {root} does not match the loaded dataset size {n_samples}.")
    train_set = set(train_idx.tolist())
    test_set = set(test_idx.tolist())
    if train_set & test_set:
        raise ValueError(f"Distribution split at {root} has train/test overlap.")
    if len(train_set) + len(test_set) != n_samples:
        raise ValueError(f"Distribution split at {root} does not cover the loaded dataset exactly once.")
    return np.sort(train_idx), np.sort(test_idx)


def prepare_data(cfg) -> FedHQDataBundle:
    path = resolve_project_path(cfg.data.data_path)
    schema = inspect_dataset_schema(path, max_samples=cfg.data.max_samples)
    df = _load_dataframe(str(path), cfg.data.max_samples)
    partition_key, task_info = build_task_info(df, schema)
    df[task_info.partition_label_key_name] = partition_key
    loaded_split = _load_split_indices(cfg.data.distribution_dir, len(df))
    if loaded_split is None:
        train_idx, test_idx = _split_without_leakage(df, df[task_info.partition_label_key_name], cfg.experiment.seed, cfg.data.test_ratio)
        split_source = "generated"
    else:
        train_idx, test_idx = loaded_split
        split_source = "loaded_distribution"

    splits = {
        "train": df.iloc[train_idx].reset_index(drop=True),
        "test": df.iloc[test_idx].reset_index(drop=True),
    }

    train_raw = build_feature_matrix(splits["train"])
    test_raw = build_feature_matrix(splits["test"])
    scaler = StandardScaler()
    train_x = scaler.fit_transform(train_raw).astype(np.float32)
    test_x = scaler.transform(test_raw).astype(np.float32)
    train_y = build_targets(splits["train"], task_info)
    test_y = build_targets(splits["test"], task_info)

    return FedHQDataBundle(
        train_x=train_x,
        val_x=test_x,
        test_x=test_x,
        train_y=train_y,
        val_y=test_y,
        test_y=test_y,
        train_partition_labels=splits["train"][task_info.partition_label_key_name].to_numpy(dtype=np.int64),
        test_partition_labels=splits["test"][task_info.partition_label_key_name].to_numpy(dtype=np.int64),
        train_indices=train_idx,
        test_indices=test_idx,
        split_source=split_source,
        task_info=task_info,
        schema=schema,
        scaler=scaler,
    )
