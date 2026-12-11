"""Loop 5-7 Compressed Vocoder: LiteSF-FreeV-Ultra (~0.47M params).

Applies:
  1. Low-Rank Spectral Projection (513 <-> C via rank-48 / rank-32 / shared rank-64 bottlenecks)
  2. RepConv1D (multi-branch k={11,7,3,1,id} during training -> single fused k=11 DWConv1d at inference)
  3. Structured slimming (amp_dim=32, phase_dim=128 with mid=320) -> ~0.47M total params!
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .vocoder import ChannelLayerNorm, HarmonicNoiseSTFTPrior


class RepDWConv1d(nn.Module):
    """Multi-branch Depthwise Conv1d (k={11,7,3,1,id}) reparameterizable to a single k=11 DWConv1d."""

    def __init__(self, channels: int, kernel_sizes=(11, 7, 3, 1)):
        super().__init__()
        self.channels = channels
        self.kernel_sizes = sorted(kernel_sizes, reverse=True)
        self.k_max = self.kernel_sizes[0]
        self.deployed = False
        self.fused_conv: nn.Conv1d | None = None

        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(channels, channels, k, padding=k // 2, groups=channels, bias=False),
                nn.BatchNorm1d(channels),
            )
            for k in self.kernel_sizes
        ])
        self.id_bn = nn.BatchNorm1d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deployed and self.fused_conv is not None:
            return self.fused_conv(x)
        out = self.id_bn(x)
        for br in self.branches:
            out = out + br(x)
        return out

    @torch.no_grad()
    def reparameterize(self):
        if self.deployed:
            return
        w_eq = torch.zeros((self.channels, 1, self.k_max), device=self.id_bn.weight.device)
        b_eq = torch.zeros((self.channels,), device=self.id_bn.weight.device)

        def _fuse_bn(w: torch.Tensor, bn: nn.BatchNorm1d):
            std = torch.sqrt(bn.running_var + bn.eps)
            scale = bn.weight / std
            w_f = w * scale.view(-1, 1, 1)
            b_f = bn.bias - bn.running_mean * scale
            return w_f, b_f

        # Identity branch
        w_id = torch.zeros((self.channels, 1, self.k_max), device=w_eq.device)
        w_id[:, 0, self.k_max // 2] = 1.0
        wf, bf = _fuse_bn(w_id, self.id_bn)
        w_eq += wf
        b_eq += bf

        for k, br in zip(self.kernel_sizes, self.branches):
            conv, bn = br[0], br[1]
            wf, bf = _fuse_bn(conv.weight, bn)
            pad = (self.k_max - k) // 2
            if pad > 0:
                wf = F.pad(wf, (pad, pad))
            w_eq += wf
            b_eq += bf

        self.fused_conv = nn.Conv1d(
            self.channels, self.channels, self.k_max, padding=self.k_max // 2, groups=self.channels, bias=True
        ).to(w_eq.device)
        self.fused_conv.weight.copy_(w_eq)
        self.fused_conv.bias.copy_(b_eq)
        self.deployed = True


class RepConvNeXt1DBlock(nn.Module):
    def __init__(self, dim: int, intermediate_dim: int, layer_scale_init: float = 1e-2):
        super().__init__()
        self.dwconv = RepDWConv1d(dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.pwconv2 = nn.Linear(intermediate_dim, dim)
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        x = self.dwconv(x).transpose(1, 2)
        x = self.norm(x)
        x = self.gamma * self.pwconv2(F.gelu(self.pwconv1(x)))
        return res + x.transpose(1, 2)


class LowRankConv1dProj(nn.Module):
    """Factorized 1x1 Conv1d: in_ch -> rank -> out_ch."""

    def __init__(self, in_ch: int, out_ch: int, rank: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv1d(in_ch, rank, kernel_size=1, bias=False),
            nn.Conv1d(rank, out_ch, kernel_size=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class LiteSFFreeVUltra(nn.Module):
    """~0.47M parameter compressed Source-Filter FreeV vocoder with Low-Rank Heads & RepConv1D."""

    def __init__(
        self,
        mel_pinv: torch.Tensor,
        n_mels: int = 80,
        n_fft: int = 1024,
        hop_length: int = 240,
        sr: int = 24000,
        amp_dim: int = 32,
        phase_dim: int = 128,
        phase_mid: int = 288,
    ):
        super().__init__()
        self.n_bins = n_fft // 2 + 1
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("mel_pinv", mel_pinv.to(torch.float32))
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.hn_prior = HarmonicNoiseSTFTPrior(sr=sr, n_fft=n_fft, hop_length=hop_length)

        # Low-rank amplitude residual branch
        self.amp_in = LowRankConv1dProj(self.n_bins, amp_dim, rank=32)
        self.amp_in_norm = ChannelLayerNorm(amp_dim)
        self.amp_blocks = nn.ModuleList([RepConvNeXt1DBlock(amp_dim, amp_dim * 3) for _ in range(2)])
        self.amp_out_norm = ChannelLayerNorm(amp_dim)
        self.amp_out = LowRankConv1dProj(amp_dim, self.n_bins, rank=24)

        # Low-rank phase / vocal-tract filter branch (shared rank-64 bottleneck for Re/Im)
        self.mel_stem = nn.Conv1d(n_mels + 2, 64, kernel_size=3, padding=1)
        self.exc_re_stem = nn.Conv1d(self.n_bins, 32, kernel_size=1)
        self.exc_im_stem = nn.Conv1d(self.n_bins, 32, kernel_size=1)
        self.phase_in_norm = ChannelLayerNorm(phase_dim)
        self.phase_blocks = nn.ModuleList([RepConvNeXt1DBlock(phase_dim, phase_mid) for _ in range(4)])
        self.phase_out_norm = ChannelLayerNorm(phase_dim)
        self.phase_bottleneck = nn.Conv1d(phase_dim, 64, kernel_size=1, bias=False)
        self.phase_re_out = nn.Conv1d(64, self.n_bins, kernel_size=1)
        self.phase_im_out = nn.Conv1d(64, self.n_bins, kernel_size=1)

    def reparameterize(self):
        for blk in list(self.amp_blocks) + list(self.phase_blocks):
            blk.dwconv.reparameterize()

    def forward(
        self,
        log_mel: torch.Tensor,
        f0: torch.Tensor,
        vuv: torch.Tensor,
        noise_re: torch.Tensor,
        noise_im: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mel_lin = torch.exp(torch.clamp(log_mel, min=-12.0, max=6.0))
        amp_prior = torch.clamp(torch.abs(torch.matmul(self.mel_pinv, mel_lin)), min=1e-5)
        log_amp_prior = torch.log(amp_prior)

        e_re, e_im = self.hn_prior(f0, vuv, noise_re, noise_im)

        xa = self.amp_in_norm(self.amp_in(log_amp_prior))
        for blk in self.amp_blocks:
            xa = blk(xa)
        log_amp = torch.clamp(log_amp_prior + self.amp_out(self.amp_out_norm(xa)), min=-12.0, max=6.0)
        amp = torch.exp(log_amp)

        log_f0 = torch.log(torch.clamp(f0, min=0.0) + 1.0) * 0.1
        xp = self.phase_in_norm(torch.cat([
            self.mel_stem(torch.cat([log_mel, log_f0, vuv], dim=1)),
            self.exc_re_stem(e_re),
            self.exc_im_stem(e_im),
        ], dim=1))
        for blk in self.phase_blocks:
            xp = blk(xp)
        zp = self.phase_bottleneck(self.phase_out_norm(xp))
        h_re = self.phase_re_out(zp)
        h_im = self.phase_im_out(zp)

        p_re = h_re * e_re - h_im * e_im
        p_im = h_re * e_im + h_im * e_re
        norm = torch.sqrt(p_re * p_re + p_im * p_im + 1e-8)
        return amp * (p_re / norm), amp * (p_im / norm)

    def synthesize_torch(self, log_mel, f0, vuv, noise_re=None, noise_im=None):
        B, _, T = log_mel.shape
        if noise_re is None:
            noise_re = torch.randn((B, self.n_bins, T), device=log_mel.device, dtype=log_mel.dtype)
        if noise_im is None:
            noise_im = torch.randn((B, self.n_bins, T), device=log_mel.device, dtype=log_mel.dtype)
        spec_re, spec_im = self.forward(log_mel, f0, vuv, noise_re, noise_im)
        wav = torch.istft(
            torch.complex(spec_re.float(), spec_im.float()),
            n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.n_fft,
            window=self.window, center=True, length=T * self.hop_length,
        )
        return wav, spec_re, spec_im
