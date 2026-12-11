"""KazeVocoderMicroV4: Anti-Electronic Natural-Voice Micro Vocoder (~0.36M params, ~1.50 MB).

Solves the 3 verified root causes of subtle electronic/buzzy vocoder artifacts:
  1. Glottal High-Frequency Periodicity Roll-off: attenuates sawtooth harmonic excitation
     above ~4.2 kHz via sigmoid((f_c - f) / w_f) so high frequencies transition naturally
     to glottal aspiration/breath rather than synthetic comb buzz.
  2. Voiced Harmonic Comb Amplitude Sharpener (0.15-4.2 kHz): carves dark inter-harmonic
     valleys into the smooth mel_pinv amplitude prior so random-phase noise in the valleys
     is attenuated instead of amplified by unit-circle normalization.
  3. Unit-Normalized Noise Blending: prevents ||noise|| >> ||rot|| phase blowup in valleys.

100% drop-in ONNX I/O compatible with KazeVocoderMicro and warm-startable from v3 weights.
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .audio import HOP_LENGTH, LOG_EPS, N_FFT, N_MELS, SR, WIN_LENGTH
from .vocoder import ChannelLayerNorm
from .vocoder_micro import RepConvNeXtMicroBlock


class GlottalHarmonicNoiseSTFTPrior(nn.Module):
    """Physically grounded Zero-FFT H+N excitation prior with glottal high-frequency roll-off."""

    def __init__(
        self,
        sr: int = SR,
        n_fft: int = N_FFT,
        hop_length: int = HOP_LENGTH,
        cutoff_hz: float = 4200.0,
        rolloff_hz: float = 750.0,
        noise_std: float = 0.08,
    ):
        super().__init__()
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_bins = n_fft // 2 + 1
        self.df = sr / float(n_fft)
        self.phase_scale = 2.0 * math.pi * hop_length / float(sr)
        self.noise_std = noise_std

        bins = torch.arange(self.n_bins, dtype=torch.float32).view(1, self.n_bins, 1)
        bin_freqs = bins * self.df
        self.register_buffer("bin_indices", bins)
        self.register_buffer("bin_freqs", bin_freqs)
        # Smooth glottal periodicity envelope: ~1.0 below 3kHz, 0.5 at 4.2kHz, ~0.0 above 6.5kHz
        glottal_env = torch.sigmoid((cutoff_hz - bin_freqs) / rolloff_hz)
        # Comb mask active in 120 Hz .. 4500 Hz where Mel smears harmonics
        comb_band = torch.sigmoid((bin_freqs - 120.0) / 40.0) * torch.sigmoid((4500.0 - bin_freqs) / 600.0)
        self.register_buffer("glottal_env", glottal_env)
        self.register_buffer("comb_band", comb_band)

    def forward(
        self,
        f0: torch.Tensor,        # [B, 1, T]
        vuv: torch.Tensor,       # [B, 1, T]
        noise_re: torch.Tensor,  # [B, 513, T]
        noise_im: torch.Tensor,  # [B, 513, T]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        theta_1 = torch.cumsum(f0 * self.phase_scale, dim=-1)
        f0_safe = torch.clamp(f0, min=40.0)
        h_idx = torch.clamp(torch.round(self.bin_freqs / f0_safe), min=1.0)

        delta = self.bin_indices - (h_idx * f0 / self.df)
        voiced_mask = (f0 > 0.0).to(f0.dtype)
        # Gaussian harmonic peak shape attenuated by glottal roll-off above 4.2 kHz
        g_raw = torch.exp(-1.8 * delta * delta) * voiced_mask
        g_roll = g_raw * self.glottal_env

        harm_phase = h_idx * theta_1
        e_harm_re = vuv * g_roll * torch.cos(harm_phase)
        e_harm_im = vuv * g_roll * torch.sin(harm_phase)

        # Unit-normalize noise so ||noise|| == 1.0 (prevents valley blow-up)
        n_norm = torch.sqrt(noise_re * noise_re + noise_im * noise_im + 1e-6)
        un_re = noise_re / n_norm
        un_im = noise_im / n_norm

        # Above 4.2 kHz or on unvoiced frames, smoothly transition to natural aspiration noise
        noise_w = self.noise_std * (1.0 - 0.85 * vuv * self.glottal_env)
        e_re = e_harm_re + noise_w * un_re
        e_im = e_harm_im + noise_w * un_im
        return e_re, e_im, g_raw


class KazeVocoderMicroV4(nn.Module):
    """~0.36M parameter Anti-Electronic L2-Cache-Resident Vocoder (warm-startable from KazeVocoderMicro)."""

    def __init__(
        self,
        mel_pinv: torch.Tensor,
        dim: int = 112,
        n_layers: int = 4,
        amp_rank: int = 40,
        phase_rank: int = 48,
        comb_rank: int = 16,
    ):
        super().__init__()
        self.n_freqs = N_FFT // 2 + 1  # 513
        self.register_buffer("mel_pinv", mel_pinv.float())  # [513, 80]
        self.hn_prior = GlottalHarmonicNoiseSTFTPrior(sr=SR, n_fft=N_FFT, hop_length=HOP_LENGTH)

        self.in_proj = nn.Conv1d(N_MELS + 2, dim, kernel_size=3, padding=1)
        self.in_norm = ChannelLayerNorm(dim)
        self.blocks = nn.ModuleList([
            RepConvNeXtMicroBlock(dim=dim, hidden_dim=dim * 2, kernel_size=11)
            for _ in range(n_layers)
        ])
        self.out_norm = ChannelLayerNorm(dim)

        self.amp_head = nn.Sequential(
            nn.Conv1d(dim, amp_rank, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(amp_rank, self.n_freqs, kernel_size=1),
        )
        nn.init.zeros_(self.amp_head[-1].weight)
        nn.init.zeros_(self.amp_head[-1].bias)

        # New in v4: zero-initialized harmonic-comb amplitude sharpener (carves inter-harmonic valleys)
        self.comb_head = nn.Sequential(
            nn.Conv1d(dim, comb_rank, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(comb_rank, self.n_freqs, kernel_size=1),
        )
        nn.init.zeros_(self.comb_head[-1].weight)
        nn.init.zeros_(self.comb_head[-1].bias)

        self.phase_head = nn.Sequential(
            nn.Conv1d(dim, phase_rank, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(phase_rank, self.n_freqs * 2, kernel_size=1),
        )
        self.ap_head = nn.Sequential(
            nn.Conv1d(dim, 24, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(24, self.n_freqs, kernel_size=1),
        )

    def load_from_micro_v3(self, ckpt_path: str, map_location="cpu"):
        sd = torch.load(ckpt_path, map_location=map_location, weights_only=True)
        # Remap reparameterized RepDWConv1d weights if needed, or load directly after reparameterize()
        return self.load_state_dict(sd, strict=False)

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

        # 2. Glottal-rolled H+N excitation prior + harmonic peak map g_raw
        h_re, h_im, g_raw = self.hn_prior(f0, vuv, noise_re, noise_im)

        # 3. Shared Micro ConvNeXt backbone
        log_f0_norm = torch.log(f0.clamp(min=1.0)) * vuv / 6.0
        x = self.in_norm(self.in_proj(torch.cat([log_mel, log_f0_norm, vuv], dim=1)))
        for blk in self.blocks:
            x = blk(x)
        x = self.out_norm(x)

        # 4. Amplitude residual + voiced harmonic-comb valley carving (0.12-4.5 kHz)
        comb_depth = 0.85 * torch.tanh(self.comb_head(x))
        comb_delta = comb_depth * (2.0 * g_raw - 1.0) * vuv * self.hn_prior.comb_band
        delta_log_amp = (self.amp_head(x) + comb_delta).clamp(min=-4.5, max=4.5)
        amp = torch.exp((log_amp_prior + delta_log_amp).clamp(min=-12.0, max=6.0))

        # 5. Unit phase modulation + unit-normalized aperiodicity blend
        ph_raw = self.phase_head(x)
        p_re, p_im = ph_raw.chunk(2, dim=1)
        p_norm = torch.sqrt(p_re * p_re + p_im * p_im + 1e-6)
        u_re = p_re / p_norm
        u_im = p_im / p_norm

        rot_re = h_re * u_re - h_im * u_im
        rot_im = h_re * u_im + h_im * u_re

        n_norm = torch.sqrt(noise_re * noise_re + noise_im * noise_im + 1e-6)
        un_re = noise_re / n_norm
        un_im = noise_im / n_norm

        # Enforce higher aperiodicity above glottal cutoff naturally
        ap_logit = self.ap_head(x) + 1.5 * (1.0 - self.hn_prior.glottal_env)
        alpha = torch.sigmoid(ap_logit)
        mix_re = (1.0 - alpha) * rot_re + alpha * un_re
        mix_im = (1.0 - alpha) * rot_im + alpha * un_im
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
