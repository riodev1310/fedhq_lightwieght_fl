from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FakeQuantSTE(nn.Module):
    def __init__(self, bits: int = 8, eps: float = 1e-8) -> None:
        super().__init__()
        self.bits = bits
        self.eps = eps
        self.qmax = 2 ** (bits - 1) - 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.detach().abs().max() / max(self.qmax, 1)
        scale = torch.clamp(scale, min=self.eps)
        q = torch.clamp((x / scale).round(), -self.qmax, self.qmax)
        xq = q * scale
        return x + (xq - x).detach()


class SeparableConv1d(nn.Module):
    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.dw = nn.Conv1d(channels, channels, kernel_size, padding=pad, groups=channels, bias=False)
        self.pw = nn.Conv1d(channels, channels, 1, bias=False)
        self.bn = nn.BatchNorm1d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.bn(self.pw(self.dw(x))))


class LCTAAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 4, temporal_prune_threshold: float = 0.05) -> None:
        super().__init__()
        hidden = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)
        self.tconv = nn.Conv1d(channels, 1, kernel_size=3, padding=1)
        self.temporal_prune_threshold = temporal_prune_threshold

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ch = torch.sigmoid(self.fc2(F.silu(self.fc1(x.mean(dim=-1))))).unsqueeze(-1)
        tm = torch.sigmoid(self.tconv(x))
        tm = torch.where(tm >= self.temporal_prune_threshold, tm, torch.zeros_like(tm))
        return x * ch * tm


class SMCLCTABlock(nn.Module):
    def __init__(self, channels: int, fake_quant: FakeQuantSTE, reduction: int, temporal_prune_threshold: float) -> None:
        super().__init__()
        self.k3 = SeparableConv1d(channels, 3)
        self.k5 = SeparableConv1d(channels, 5)
        self.attn = LCTAAttention(channels, reduction=reduction, temporal_prune_threshold=temporal_prune_threshold)
        self.fake_quant = fake_quant

    def forward(self, x: torch.Tensor, qat_enabled: bool = False) -> torch.Tensor:
        y = 0.5 * (self.k3(x) + self.k5(x))
        if qat_enabled:
            y = self.fake_quant(y)
        y = self.attn(y)
        if qat_enabled:
            y = self.fake_quant(y)
        return y + x


class LCSMCNet(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_outputs: int,
        base_channels: int = 32,
        num_blocks: int = 3,
        quant_bits: int = 8,
        attention_reduction: int = 4,
        temporal_prune_threshold: float = 0.05,
    ) -> None:
        super().__init__()
        self.qat_enabled = False
        self.fake_quant = FakeQuantSTE(bits=quant_bits)
        self.input_proj = nn.Sequential(
            nn.Conv1d(1, base_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [
                SMCLCTABlock(base_channels, self.fake_quant, attention_reduction, temporal_prune_threshold)
                for _ in range(num_blocks)
            ]
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(base_channels, base_channels),
            nn.SiLU(),
            nn.Linear(base_channels, num_outputs),
        )

    def set_qat(self, enabled: bool) -> None:
        self.qat_enabled = bool(enabled)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        x = self.input_proj(x)
        if self.qat_enabled:
            x = self.fake_quant(x)
        for block in self.blocks:
            x = block(x, qat_enabled=self.qat_enabled)
        if self.qat_enabled:
            x = self.fake_quant(x)
        return self.head(x)


def build_lcsmc_net(input_dim: int, num_outputs: int, cfg) -> LCSMCNet:
    return LCSMCNet(
        input_dim=input_dim,
        num_outputs=num_outputs,
        base_channels=cfg.model.base_channels,
        num_blocks=cfg.model.num_blocks,
        quant_bits=cfg.quantization.bits,
        attention_reduction=cfg.model.attention_reduction,
        temporal_prune_threshold=cfg.model.temporal_prune_threshold,
    )
