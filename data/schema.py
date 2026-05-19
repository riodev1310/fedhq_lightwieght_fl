from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pandas as pd
from sklearn.preprocessing import LabelEncoder


@dataclass
class DatasetSchemaReport:
    dataset_path: str
    total_samples: int
    total_labels: int
    columns: list[str]
    dtypes: dict[str, str]
    label_columns: list[str]
    inferred_task_type: str
    label_distribution: dict[str, int]


@dataclass
class TaskInfo:
    task_type: str
    label_columns: list[str]
    label_encoder: LabelEncoder | None
    num_outputs: int
    partition_label_key_name: str = "partition_label_key"


def inspect_dataset_schema(
    dataset_path: Path,
    *,
    max_samples: int | None = None,
    label_column_candidates: Sequence[str] = ("label", "target", "y"),
) -> DatasetSchemaReport:
    if not dataset_path.exists():
        raise FileNotFoundError(dataset_path)

    header = pd.read_csv(dataset_path, nrows=0)
    columns = header.columns.tolist()
    lower_map = {c.lower(): c for c in columns}
    label_columns = [lower_map[c.lower()] for c in label_column_candidates if c.lower() in lower_map]

    read_kwargs = {"nrows": max_samples} if max_samples else {}
    df = pd.read_csv(dataset_path, **read_kwargs)
    dtypes = {k: str(v) for k, v in df.dtypes.items()}
    label_counter: Counter[str] = Counter()
    list_like_label = False

    if len(label_columns) == 1:
        s = df[label_columns[0]]
        if s.dtype == object:
            list_like_label = s.astype(str).str.contains(r"[,;| ]", regex=True, na=False).any()
        label_counter.update(s.astype(str).tolist())
    elif len(label_columns) > 1:
        active = (df[label_columns].fillna(0) > 0).sum(axis=1)
        label_counter.update(active.astype(str).tolist())

    if len(label_columns) > 1:
        task_type = "multi-label"
        total_labels = len(label_columns)
    elif len(label_columns) == 1:
        total_labels = len(label_counter)
        task_type = "multi-label" if list_like_label else ("binary" if total_labels == 2 else "multiclass")
    else:
        task_type = "unknown"
        total_labels = 0

    return DatasetSchemaReport(
        dataset_path=str(dataset_path),
        total_samples=int(len(df)),
        total_labels=int(total_labels),
        columns=columns,
        dtypes=dtypes,
        label_columns=label_columns,
        inferred_task_type=task_type,
        label_distribution={k: int(v) for k, v in label_counter.items()},
    )


def build_task_info(df: pd.DataFrame, schema: DatasetSchemaReport) -> tuple[pd.Series, TaskInfo]:
    label_cols = schema.label_columns
    if schema.inferred_task_type in {"binary", "multiclass"} and len(label_cols) == 1:
        le = LabelEncoder()
        encoded = le.fit_transform(df[label_cols[0]].astype(str))
        return pd.Series(encoded, index=df.index, name="partition_label_key"), TaskInfo(
            task_type=schema.inferred_task_type,
            label_columns=[label_cols[0]],
            label_encoder=le,
            num_outputs=len(le.classes_),
        )
    if schema.inferred_task_type == "multi-label" and len(label_cols) > 1:
        sig = (df[label_cols].fillna(0) > 0).astype(int).astype(str).agg("|".join, axis=1)
        key = sig.astype("category").cat.codes.rename("partition_label_key")
        return key, TaskInfo("multi-label", label_cols, None, len(label_cols))
    if "label" in df.columns:
        le = LabelEncoder()
        encoded = le.fit_transform(df["label"].astype(str))
        return pd.Series(encoded, index=df.index, name="partition_label_key"), TaskInfo(
            task_type="binary" if len(le.classes_) == 2 else "multiclass",
            label_columns=["label"],
            label_encoder=le,
            num_outputs=len(le.classes_),
        )
    raise ValueError("Cannot infer task labels from dataset")
