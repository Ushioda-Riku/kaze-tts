"""Loop 13: KazeVocoderMicro (~0.28M params, L2-Cache Resident, 500x+ Single-Thread CPU Vocoder).

Synthesizes SA-3 (FreeV M^+ prior + Frequency-domain H+N multiplication + low-rank output)
and SA-6 (RepConv1D multi-branch fusion + algebraic folding of LayerNorm/LayerScale into PWConv).
Drop-in compatible with LiteSFFreeVVocoder ONNX I/O:
  Inputs:  log_mel [B, 80, T], f0 [B, 1, T], vuv [B, 1, T], noise_re [B, 513, T], noise_im [B, 513, T]
  Outputs: spec_re [B, 513, T], spec_im [B, 513, T]
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .audio import HOP_LENGTH, LOG_EPS, N_FFT, N_MELS, SR, WIN_LENGTH
from .vocoder import ChannelLayerNorm, HarmonicNoiseSTFTPrior
from .vocoder_compressed import RepDWConv1d


class RepConvNeXtMicroBlock(nn.Module):
    """Micro ConvNeXt-1D block with RepDWConv1d (k=3,7,11 -> fused k=11) and foldable LayerScale."""

    def __init__(self, dim: int = 112, hidden_dim: int = 224, kernel_size: int = 11):
        super().__init__()
        self.dwconv = RepDWConv1d(dim)
        self.norm = ChannelLayerNorm(dim)
        self.pw1 = nn.Linear(dim, hidden_dim)
        self.pw2 = nn.Linear(hidden_dim, dim)
        self.gamma = nn.Parameter(torch.full((dim,), 0.1))
        self.folded = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = self.norm(x).transpose(1, 2)  # [B, T, C]
        x = F.gelu(self.pw1(x))
        x = self.pw2(x)
        if not self.folded:
            x = x * self.gamma
        return residual + x.transpose(1, 2)

    @torch.no_grad()
    def reparameterize(self):
        self.dwconv.reparameterize()
        if not self.folded:
            # Algebraically fold LayerScale gamma into pw2 weight & bias (exact equivalence)
            g = self.gamma.data
            self.pw2.weight.data.mul_(g[:, None])
            if self.pw2.bias is not None:
                self.pw2.bias.data.mul_(g)
            self.gamma.data.fill_(1.0)
            self.folded = True


class KazeVocoderMicro(nn.Module):
    """~0.28M parameter L2-cache-resident DSP+Neural Vocoder targeting >500x 1-thread CPU RTF."""

    def __init__(
        self,
        mel_pinv: torch.Tensor,
        dim: int = 112,
        n_layers: int = 4,
        amp_rank: int = 40,
        phase_rank: int = 48,
    ):
        super().__init__()
        self.n_freqs = N_FFT // 2 + 1  # 513
        self.register_buffer("mel_pinv", mel_pinv.float())  # [513, 80]
        self.hn_prior = HarmonicNoiseSTFTPrior(sr=SR, n_fft=N_FFT, hop_length=HOP_LENGTH)

        self.in_proj = nn.Conv1d(N_MELS + 2, dim, kernel_size=3, padding=1)
        self.in_norm = ChannelLayerNorm(dim)
        self.blocks = nn.ModuleList([
            RepConvNeXtMicroBlock(dim=dim, hidden_dim=dim * 2, kernel_size=11)
            for _ in range(n_layers)
        ])
        self.out_norm = ChannelLayerNorm(dim)

        # Low-rank amplitude residual head: dim -> amp_rank -> 513
        self.amp_head = nn.Sequential(
            nn.Conv1d(dim, amp_rank, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(amp_rank, self.n_freqs, kernel_size=1),
        )
        nn.init.zeros_(self.amp_head[-1].weight)
        nn.init.zeros_(self.amp_head[-1].bias)

        # Low-rank complex phase/aperiodicity head: dim -> phase_rank -> 513*2 (re_mod, im_mod)
        self.phase_head = nn.Sequential(
            nn.Conv1d(dim, phase_rank, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(phase_rank, self.n_freqs * 2, kernel_size=1),
        )
        # Low-rank harmonic/noise blend alpha in [0, 1]
        self.ap_head = nn.Sequential(
            nn.Conv1d(dim, 24, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(24, self.n_freqs, kernel_size=1),
        )

    def forward(
        self,
        log_mel: torch.Tensor,
        f0: torch.Tensor,
        vuv: torch.Tensor,
        noise_re: torch.Tensor,
        noise_im: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # 1. FreeV Moore-Penrose pseudo-inverse amplitude prior
        mel_lin = torch.exp(log_mel.clamp(min=-12.0, max=6.0))
        amp_prior = torch.matmul(self.mel_pinv, mel_lin).clamp(min=LOG_EPS)
        log_amp_prior = torch.log(amp_prior)

        # 2. Frequency-domain Harmonic + Noise excitation prior
        h_re, h_im = self.hn_prior(f0, vuv, noise_re, noise_im)

        # 3. Shared L2-cache-resident Micro ConvNeXt backbone
        log_f0_norm = torch.log(f0.clamp(min=1.0)) * vuv / 6.0
        x = self.in_norm(self.in_proj(torch.cat([log_mel, log_f0_norm, vuv], dim=1)))
        for blk in self.blocks:
            x = blk(x)
        x = self.out_norm(x)

        # 4. Amplitude residual + Frequency-domain H+N complex multiplication
        delta_log_amp = self.amp_head(x).clamp(min=-4.0, max=4.0)
        amp = torch.exp((log_amp_prior + delta_log_amp).clamp(min=-12.0, max=6.0))

        ph_raw = self.phase_head(x)
        p_re, p_im = ph_raw.chunk(2, dim=1)
        # Normalize complex phase modulator to unit circle (ONNX-native, zero atan2)
        p_norm = torch.sqrt(p_re * p_re + p_im * p_im + 1e-6)
        u_re = p_re / p_norm
        u_im = p_im / p_norm

        # Complex multiply harmonic prior by unit phase modulator: (h_re + j h_im)(u_re + j u_im)
        rot_re = h_re * u_re - h_im * u_im
        rot_im = h_re * u_im + h_im * u_re

        # Frequency-dependent aperiodicity blend between modulated harmonic & noise
        alpha = torch.sigmoid(self.ap_head(x))
        mix_re = (1.0 - alpha) * rot_re + alpha * noise_re
        mix_im = (1.0 - alpha) * rot_im + alpha * noise_im
        m_norm = torch.sqrt(mix_re * mix_re + mix_im * mix_im + 1e-6)

        spec_re = amp * (mix_re / m_norm)
        spec_im = amp * (mix_im / m_norm)
        return spec_re, spec_im

    @torch.no_grad()
    def reparameterize(self):
        for blk in self.blocks:
            blk.reparameterize()

    def synthesize_torch(
        self,
        log_mel: torch.Tensor,
        f0: torch.Tensor,
        vuv: torch.Tensor,
        noise_re: torch.Tensor | None = None,
        noise_im: torch.Tensor | None = None,
    ):
        B, _, T = log_mel.shape
        device = log_mel.device
        if noise_re is None:
            noise_re = torch.randn((B, self.n_freqs, T), device=device, dtype=log_mel.dtype)
        if noise_im is None:
            noise_im = torch.randn((B, self.n_freqs, T), device=device, dtype=log_mel.dtype)
        spec_re, spec_im = self.forward(log_mel, f0, vuv, noise_re, noise_im)
        spec = torch.complex(spec_re.float(), spec_im.float())
        win = torch.hann_window(WIN_LENGTH, device=device)
        wav = torch.istft(spec, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH, window=win, center=True, length=T * HOP_LENGTH)
        return wav, spec_re, spec_im
