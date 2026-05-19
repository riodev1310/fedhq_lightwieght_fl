from __future__ import annotations

from typing import Any

import torch

QuantizedState = dict[str, dict[str, Any]]


def quantize_tensor(tensor: torch.Tensor, bits: int = 8, eps: float = 1e-8) -> dict[str, Any]:
    if not torch.is_floating_point(tensor):
        return {"raw": tensor.detach().cpu().clone(), "quantized": False, "bits": bits}
    qmax = 2 ** (bits - 1) - 1
    scale = float(max(float(tensor.detach().abs().max().item()) / max(qmax, 1), eps))
    q = torch.clamp((tensor.detach().cpu() / scale).round(), -qmax, qmax).to(torch.int8)
    return {"q": q, "scale": scale, "bits": bits, "quantized": True, "dtype": str(tensor.dtype)}


def dequantize_tensor(payload: dict[str, Any]) -> torch.Tensor:
    if not payload.get("quantized", True):
        return payload["raw"].clone()
    return payload["q"].float() * float(payload["scale"])


def quantize_state_dict(state_dict: dict[str, torch.Tensor], bits: int = 8) -> QuantizedState:
    return {k: quantize_tensor(v, bits=bits) for k, v in state_dict.items()}


def dequantize_state_dict(q_state: QuantizedState) -> dict[str, torch.Tensor]:
    return {k: dequantize_tensor(v) for k, v in q_state.items()}
