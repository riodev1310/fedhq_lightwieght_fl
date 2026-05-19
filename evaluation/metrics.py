from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support


@dataclass
class EvaluationResult:
    loss: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    precision_micro: float
    recall_micro: float
    f1_micro: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    weighted_f1: float
    classification_report: dict[str, Any]
    confusion_matrix: np.ndarray

    def scalar_dict(self) -> dict[str, float]:
        return {
            "loss": self.loss,
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "precision_micro": self.precision_micro,
            "recall_micro": self.recall_micro,
            "f1_micro": self.f1_micro,
            "precision_macro": self.precision_macro,
            "recall_macro": self.recall_macro,
            "f1_macro": self.f1_macro,
            "weighted_f1": self.weighted_f1,
        }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, *, loss: float, task_type: str) -> EvaluationResult:
    if task_type == "multi-label":
        accuracy = float((y_true == y_pred).all(axis=1).mean())
        cm = np.stack([confusion_matrix(y_true[:, i], y_pred[:, i], labels=[0, 1]) for i in range(y_true.shape[1])])
        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    else:
        accuracy = float(accuracy_score(y_true, y_pred))
        cm = confusion_matrix(y_true, y_pred)
        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    p_micro, r_micro, f_micro, _ = precision_recall_fscore_support(y_true, y_pred, average="micro", zero_division=0)
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    _, _, f_weighted, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    return EvaluationResult(
        loss=float(loss),
        accuracy=accuracy,
        precision=float(p_macro),
        recall=float(r_macro),
        f1=float(f_macro),
        precision_micro=float(p_micro),
        recall_micro=float(r_micro),
        f1_micro=float(f_micro),
        precision_macro=float(p_macro),
        recall_macro=float(r_macro),
        f1_macro=float(f_macro),
        weighted_f1=float(f_weighted),
        classification_report=report,
        confusion_matrix=cm,
    )
