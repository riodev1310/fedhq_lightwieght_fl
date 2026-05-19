from __future__ import annotations

from enum import StrEnum

import torch.nn as nn


class QuantizationStrategy(StrEnum):
    PTQ = "PTQ"
    QAT = "QAT"


def prepare_model_for_strategy(model: nn.Module, strategy: str) -> dict[str, object]:
    upper = strategy.upper()
    if hasattr(model, "set_qat"):
        model.set_qat(upper == QuantizationStrategy.QAT)
    return {
        "strategy": upper,
        "train_fake_quant": upper == QuantizationStrategy.QAT,
    }
