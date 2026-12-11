"""Loop 8: Tiny 1-Step Consistency Flow Mel Refiner (< 0.19M params) for Anti-Oversmoothing.

Eliminates L1/L2 regression oversmoothing in a single forward pass (t=0 -> x1)
using AdaLN ConvNeXt-1D + 2D local harmonic conv + EMA self-consistency loss.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaLNConvNeXt1DBlock(nn.Module):
    def __init__(self, dim: int = 96, time_dim: int = 32, kernel_size: int = 7, dilation: int = 1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=pad, dilation=dilation, groups=dim)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.ada_ln = nn.Linear(time_dim, dim * 3)
        self.pw1 = nn.Linear(dim, dim * 2)
        self.pw2 = nn.Linear(dim * 2, dim)
        nn.init.zeros_(self.ada_ln.weight)
        nn.init.zeros_(self.ada_ln.bias)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.dwconv(x).transpose(1, 2)
        shift, scale, gate = self.ada_ln(t_emb).unsqueeze(1).chunk(3, dim=-1)
        h = self.norm(h) * (1.0 + scale) + shift
        h = self.pw2(F.gelu(self.pw1(h))) * gate
        return residual + h.transpose(1, 2)


class TinyConsistencyFlowRefiner(nn.Module):
    """0.18M parameter 1-step Residual Consistency Flow Mel Refiner."""

    def __init__(self, mel_dim: int = 80, hidden_dim: int = 96, time_dim: int = 32):
        super().__init__()
        self.time_dim = time_dim
        self.in_proj = nn.Conv1d(mel_dim * 2, hidden_dim, kernel_size=1)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.blocks = nn.ModuleList([
            AdaLNConvNeXt1DBlock(hidden_dim, time_dim, kernel_size=7, dilation=1),
            AdaLNConvNeXt1DBlock(hidden_dim, time_dim, kernel_size=7, dilation=2),
            AdaLNConvNeXt1DBlock(hidden_dim, time_dim, kernel_size=7, dilation=4),
        ])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Conv1d(hidden_dim, mel_dim, kernel_size=1)
        self.harmonic_2d = nn.Sequential(
            nn.Conv2d(2, 8, kernel_size=(5, 3), padding=(2, 1)),
            nn.GELU(),
            nn.Conv2d(8, 1, kernel_size=(3, 3), padding=(1, 1)),
        )
        nn.init.zeros_(self.harmonic_2d[-1].weight)
        nn.init.zeros_(self.harmonic_2d[-1].bias)

    def _sinusoidal_t(self, t: torch.Tensor) -> torch.Tensor:
        half = self.time_dim // 2
        freqs = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = t.unsqueeze(-1) * freqs.unsqueeze(0) * 100.0
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    def forward_velocity(self, x_t: torch.Tensor, t: torch.Tensor, mel_base: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(self._sinusoidal_t(t))
        h = self.in_proj(torch.cat([x_t, mel_base], dim=1))
        for blk in self.blocks:
            h = blk(h, t_emb)
        h = self.out_norm(h.transpose(1, 2)).transpose(1, 2)
        v_1d = self.out_proj(h)
        v_2d = self.harmonic_2d(torch.stack([x_t, v_1d], dim=1)).squeeze(1)
        return v_1d + v_2d

    def predict_x1(self, x_t: torch.Tensor, t: torch.Tensor, mel_base: torch.Tensor) -> torch.Tensor:
        return x_t + (1.0 - t.view(-1, 1, 1)) * self.forward_velocity(x_t, t, mel_base)

    def forward(self, mel_base: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """ONNX-friendly 1-step inference (t=0): returns refined mel."""
        x_0 = mel_base + 0.10 * noise
        t_zero = torch.zeros(mel_base.size(0), device=mel_base.device, dtype=mel_base.dtype)
        return self.predict_x1(x_0, t_zero, mel_base)
