from __future__ import annotations

import torch

from quantization import dequantize_state_dict


class FedAvgAggregator:
    def aggregate(self, global_state: dict[str, torch.Tensor], client_updates: list[dict]) -> dict[str, torch.Tensor]:
        if not client_updates:
            return global_state
        total = float(sum(update["num_samples"] for update in client_updates))
        if total <= 0:
            return global_state

        first_local = dequantize_state_dict(client_updates[0]["comm_payload"])
        agg: dict[str, torch.Tensor] = {}
        for key, current in global_state.items():
            if torch.is_floating_point(current):
                agg[key] = torch.zeros_like(current, dtype=torch.float32)
            else:
                agg[key] = first_local[key].to(dtype=current.dtype).clone()

        for update in client_updates:
            weight = float(update["num_samples"]) / total
            local = dequantize_state_dict(update["comm_payload"])
            for key, current in global_state.items():
                if torch.is_floating_point(current):
                    agg[key] += local[key].float() * weight
        return agg
