"""Loop 4-8 Breakthrough Modules:
1. NeuralUTAUPrototypeBank: Learnable time-normalized phoneme prototype bank + coarticulation gate.
2. IBFrameBidirectionalWarpHead: Bidirectional 1D frequency motion compensation + occlusion-aware blend.
3. TinyConsistencyFlowRefiner: 1-step Rectified Flow / Consistency PostNet (< 0.19M params).
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class NeuralUTAUPrototypeBank(nn.Module):
    """Learnable time-normalized phoneme prototype bank with ONNX-native linear interpolation."""

    def __init__(
        self,
        vocab_size: int = 53,
        num_protos: int = 4,
        t_proto: int = 8,
        mel_dim: int = 80,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_protos = num_protos
        self.t_proto = t_proto
        self.mel_dim = mel_dim

        self.bank = nn.Parameter(torch.zeros(vocab_size * t_proto, num_protos, mel_dim))
        self.proto_selector = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim // 4, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden_dim // 4, num_protos, kernel_size=1),
        )
        self.boundary_gate = nn.Sequential(
            nn.Conv1d(hidden_dim + 1, mel_dim, kernel_size=5, padding=2),
            nn.Sigmoid(),
        )

    def forward(
        self,
        phoneme_ids: torch.Tensor,   # [B, T]
        rel_pos: torch.Tensor,       # [B, T] in [0, 1]
        boundary_prox: torch.Tensor, # [B, 1, T]
        h_enc_exp: torch.Tensor,     # [B, C_h, T]
        tau: float = 1.0,
    ):
        logits = self.proto_selector(h_enc_exp)  # [B, K, T]
        weights = F.softmax(logits / tau, dim=1)
        w_t = weights.transpose(1, 2).unsqueeze(-1)  # [B, T, K, 1]

        pos = rel_pos.clamp(0.0, 1.0) * (self.t_proto - 1)
        idx0 = pos.floor().long().clamp(0, self.t_proto - 1)
        idx1 = (idx0 + 1).clamp(0, self.t_proto - 1)
        alpha = (pos - idx0.float()).unsqueeze(-1).unsqueeze(-1)

        flat_idx0 = phoneme_ids * self.t_proto + idx0
        flat_idx1 = phoneme_ids * self.t_proto + idx1
        p0 = self.bank[flat_idx0]
        p1 = self.bank[flat_idx1]
        proto_k = (1.0 - alpha) * p0 + alpha * p1

        mel_proto_raw = (proto_k * w_t).sum(dim=2).transpose(1, 2)  # [B, F, T]
        gate = self.boundary_gate(torch.cat([h_enc_exp, boundary_prox], dim=1))
        mel_proto = mel_proto_raw * gate
        return mel_proto, weights


class IBFrameBidirectionalWarpHead(nn.Module):
    """Bidirectional I/B-Frame 1D frequency warp + occlusion-aware linear blend."""

    def __init__(
        self,
        hidden_dim: int = 96,
        mel_dim: int = 80,
        stride: int = 4,
        flow_rank: int = 8,
        max_bin_shift: float = 4.0,
    ):
        super().__init__()
        self.mel_dim = mel_dim
        self.stride = stride
        self.max_bin_shift = max_bin_shift

        self.i_res_head = nn.Conv1d(hidden_dim, mel_dim, kernel_size=1)
        self.flow_coeff_head = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim),
            nn.Conv1d(hidden_dim, 32, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(32, 2 * flow_rank, kernel_size=1),
        )
        nn.init.zeros_(self.flow_coeff_head[-1].weight)
        nn.init.zeros_(self.flow_coeff_head[-1].bias)

        self.blend_bias_head = nn.Sequential(
            nn.Conv1d(hidden_dim, 16, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(16, mel_dim, kernel_size=1),
        )
        nn.init.zeros_(self.blend_bias_head[-1].weight)
        nn.init.zeros_(self.blend_bias_head[-1].bias)

        self.b_res_head = nn.Conv1d(hidden_dim, mel_dim, kernel_size=1)
        nn.init.zeros_(self.b_res_head.weight)
        nn.init.zeros_(self.b_res_head.bias)

        f_idx = torch.arange(mel_dim, dtype=torch.float32)
        r_idx = torch.arange(flow_rank, dtype=torch.float32).unsqueeze(1)
        dct_basis = torch.cos(math.pi / mel_dim * (f_idx + 0.5) * r_idx) / math.sqrt(mel_dim / 2.0)
        self.register_buffer("dct_basis", dct_basis)

    def _warp_1d_freq(self, mel_ref: torch.Tensor, delta_f: torch.Tensor) -> torch.Tensor:
        B, F_dim, T = mel_ref.shape
        device = mel_ref.device
        grid_t = torch.linspace(-1.0, 1.0, T, device=device).view(1, 1, T).expand(B, F_dim, T)
        grid_f = torch.linspace(-1.0, 1.0, F_dim, device=device).view(1, F_dim, 1).expand(B, F_dim, T)
        shift_norm = delta_f * (2.0 / (F_dim - 1))
        grid_f_warped = (grid_f - shift_norm).clamp(-1.0, 1.0)
        grid = torch.stack([grid_t, grid_f_warped], dim=-1)
        return F.grid_sample(mel_ref.unsqueeze(1), grid, mode="bilinear", padding_mode="border", align_corners=True).squeeze(1)

    def forward(self, h_dec: torch.Tensor, mel_proto: torch.Tensor):
        B, F_dim, T = mel_proto.shape
        device = mel_proto.device
        S = self.stride

        mel_i = mel_proto[:, :, ::S] + self.i_res_head(h_dec[:, :, ::S])
        mel_prev_i = mel_i.repeat_interleave(S, dim=-1)[:, :, :T]
        mel_i_shifted = torch.cat([mel_i[:, :, 1:], mel_i[:, :, -1:]], dim=-1)
        mel_next_i = mel_i_shifted.repeat_interleave(S, dim=-1)[:, :, :T]

        coeffs = self.flow_coeff_head(h_dec)
        c_fwd, c_bwd = coeffs.chunk(2, dim=1)
        delta_f_fwd = self.max_bin_shift * torch.tanh(torch.einsum("brt,rf->bft", c_fwd, self.dct_basis))
        delta_f_bwd = self.max_bin_shift * torch.tanh(torch.einsum("brt,rf->bft", c_bwd, self.dct_basis))

        mel_fwd = self._warp_1d_freq(mel_prev_i, delta_f_fwd)
        mel_bwd = self._warp_1d_freq(mel_next_i, delta_f_bwd)

        t_idx = torch.arange(T, device=device)
        alpha = ((t_idx % S).float() / S).clamp(0.05, 0.95).view(1, 1, T)
        logit_prior = torch.log((1.0 - alpha) / alpha)
        w_fwd = torch.sigmoid(logit_prior + self.blend_bias_head(h_dec))
        mel_blend = w_fwd * mel_fwd + (1.0 - w_fwd) * mel_bwd

        delta_r = self.b_res_head(h_dec)
        mel_b = mel_blend + delta_r
        is_i_mask = (t_idx % S == 0).float().view(1, 1, T)
        mel_out = is_i_mask * mel_prev_i + (1.0 - is_i_mask) * mel_b
        return {"mel_out": mel_out, "mel_i": mel_i, "delta_f": delta_f_fwd, "delta_r": delta_r, "is_i_mask": is_i_mask}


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
    """1-step Rectified Flow / Consistency PostNet (~0.187M params)."""

    def __init__(self, mel_dim: int = 80, cond_dim: int = 96, hidden_dim: int = 96, time_dim: int = 32):
        super().__init__()
        self.time_dim = time_dim
        self.in_proj = nn.Conv1d(mel_dim * 2, hidden_dim, kernel_size=1)
        self.cond_proj = nn.Conv1d(cond_dim, hidden_dim, kernel_size=1)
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

    def forward_velocity(self, x_t: torch.Tensor, t: torch.Tensor, mel_base: torch.Tensor, h_cond: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(self._sinusoidal_t(t))
        h = self.in_proj(torch.cat([x_t, mel_base], dim=1)) + self.cond_proj(h_cond)
        for blk in self.blocks:
            h = blk(h, t_emb)
        h = self.out_norm(h.transpose(1, 2)).transpose(1, 2)
        v_1d = self.out_proj(h)
        v_2d = self.harmonic_2d(torch.stack([x_t, v_1d], dim=1)).squeeze(1)
        return v_1d + v_2d

    def predict_x1(self, x_t: torch.Tensor, t: torch.Tensor, mel_base: torch.Tensor, h_cond: torch.Tensor) -> torch.Tensor:
        v = self.forward_velocity(x_t, t, mel_base, h_cond)
        return x_t + (1.0 - t.view(-1, 1, 1)) * v

    @torch.no_grad()
    def sample_1step(self, mel_base: torch.Tensor, h_cond: torch.Tensor, sigma_infer: float = 0.08) -> torch.Tensor:
        x_0 = mel_base + sigma_infer * torch.randn_like(mel_base) if sigma_infer > 0 else mel_base
        t_zero = torch.zeros(mel_base.size(0), device=mel_base.device, dtype=mel_base.dtype)
        return self.predict_x1(x_0, t_zero, mel_base, h_cond)
