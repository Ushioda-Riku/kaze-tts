"""LiteSF-FreeV: Ultra-Lightweight (0.662M) 24kHz Source-Filter FreeV Spectral Vocoder.

Combines:
  1. FreeV Moore-Penrose Mel pseudo-inverse amplitude prior (0 params, ~0.1ms CPU)
  2. Analytical Zero-FFT Harmonic-Plus-Noise (H+N) complex STFT excitation prior (ONNX opset 17 native)
  3. Lightweight 1D ConvNeXt (DWConv + LayerNorm + Pointwise Linear + LayerScale)
     - Amplitude Residual Branch: 2 layers, 48ch (79K params)
     - Complex Vocal-Tract Filter Branch: 4 layers, 128ch (582K params)
  4. Complex source-filter product P = H * E + unit-circle normalization (no atan2, no FFT in ONNX)
  5. External SIMD iSTFT (outside ONNX graph) for RTF < 0.008 on single CPU thread.
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm


class ChannelLayerNorm(nn.Module):
    """Channel-wise LayerNorm for [B, C, T] tensors (maps to native ONNX LayerNormalization)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = F.layer_norm(x, (self.dim,), self.weight, self.bias, self.eps)
        return x.transpose(1, 2)


class ConvNeXt1DBlock(nn.Module):
    """Lightweight ConvNeXt-1D block using Linear for pointwise projections (optimal for INT8 MatMulNBits)."""

    def __init__(
        self,
        dim: int,
        intermediate_dim: int,
        kernel_size: int = 7,
        dilation: int = 1,
        layer_scale_init: float = 1e-2,
    ):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.dwconv = nn.Conv1d(
            dim, dim, kernel_size=kernel_size, padding=pad, dilation=dilation, groups=dim
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.pwconv2 = nn.Linear(intermediate_dim, dim)
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = x.transpose(1, 2)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = F.gelu(x)
        x = self.pwconv2(x)
        x = self.gamma * x
        x = x.transpose(1, 2)
        return residual + x


class HarmonicNoiseSTFTPrior(nn.Module):
    """Analytical Zero-FFT H+N complex STFT excitation prior (100% ONNX opset 17 compatible)."""

    def __init__(
        self,
        sr: int = 24000,
        n_fft: int = 1024,
        hop_length: int = 240,
        noise_std: float = 0.1,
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
        self.register_buffer("bin_indices", bins)
        self.register_buffer("bin_freqs", bins * self.df)

    def forward(
        self,
        f0: torch.Tensor,        # [B, 1, T]
        vuv: torch.Tensor,       # [B, 1, T]
        noise_re: torch.Tensor,  # [B, 513, T]
        noise_im: torch.Tensor,  # [B, 513, T]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        theta_1 = torch.cumsum(f0 * self.phase_scale, dim=-1)
        f0_safe = torch.clamp(f0, min=40.0)
        h_idx = torch.clamp(torch.round(self.bin_freqs / f0_safe), min=1.0)

        delta = self.bin_indices - (h_idx * f0 / self.df)
        voiced_mask = (f0 > 0.0).to(f0.dtype)
        g = torch.exp(-1.5 * delta * delta) * voiced_mask

        harm_phase = h_idx * theta_1
        e_harm_re = vuv * g * torch.cos(harm_phase)
        e_harm_im = vuv * g * torch.sin(harm_phase)

        noise_weight = self.noise_std * (1.0 - 0.85 * vuv)
        e_re = e_harm_re + noise_weight * noise_re
        e_im = e_harm_im + noise_weight * noise_im
        return e_re, e_im


class LiteSFFreeVVocoder(nn.Module):
    """0.662M parameter 24kHz Source-Filter FreeV spectral vocoder (ONNX-native)."""

    def __init__(
        self,
        mel_pinv: torch.Tensor,  # [513, 80]
        n_mels: int = 80,
        n_fft: int = 1024,
        hop_length: int = 240,
        sr: int = 24000,
        amp_dim: int = 48,
        amp_layers: int = 2,
        phase_dim: int = 128,
        phase_layers: int = 4,
    ):
        super().__init__()
        self.n_bins = n_fft // 2 + 1
        self.n_fft = n_fft
        self.hop_length = hop_length
        assert mel_pinv.shape == (self.n_bins, n_mels)
        self.register_buffer("mel_pinv", mel_pinv.to(torch.float32))
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

        self.hn_prior = HarmonicNoiseSTFTPrior(sr=sr, n_fft=n_fft, hop_length=hop_length)

        # Amplitude residual branch
        self.amp_in = nn.Conv1d(self.n_bins, amp_dim, kernel_size=1)
        self.amp_in_norm = ChannelLayerNorm(amp_dim)
        self.amp_blocks = nn.ModuleList([
            ConvNeXt1DBlock(dim=amp_dim, intermediate_dim=amp_dim * 3, kernel_size=7)
            for _ in range(amp_layers)
        ])
        self.amp_out_norm = ChannelLayerNorm(amp_dim)
        self.amp_out = nn.Conv1d(amp_dim, self.n_bins, kernel_size=1)

        # Phase / complex vocal-tract filter branch
        mel_stem_dim = phase_dim // 2
        exc_stem_dim = phase_dim // 4
        self.mel_stem = nn.Conv1d(n_mels + 2, mel_stem_dim, kernel_size=3, padding=1)
        self.exc_re_stem = nn.Conv1d(self.n_bins, exc_stem_dim, kernel_size=1)
        self.exc_im_stem = nn.Conv1d(self.n_bins, exc_stem_dim, kernel_size=1)
        self.phase_in_norm = ChannelLayerNorm(phase_dim)
        self.phase_blocks = nn.ModuleList([
            ConvNeXt1DBlock(dim=phase_dim, intermediate_dim=phase_dim * 3, kernel_size=7)
            for _ in range(phase_layers)
        ])
        self.phase_out_norm = ChannelLayerNorm(phase_dim)
        self.phase_out = nn.Conv1d(phase_dim, self.n_bins * 2, kernel_size=1)

    def forward(
        self,
        log_mel: torch.Tensor,   # [B, 80, T]
        f0: torch.Tensor,        # [B, 1, T]
        vuv: torch.Tensor,       # [B, 1, T]
        noise_re: torch.Tensor,  # [B, 513, T]
        noise_im: torch.Tensor,  # [B, 513, T]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # 1. FreeV pseudo-inverse amplitude prior
        mel_lin = torch.exp(torch.clamp(log_mel, min=-12.0, max=6.0))
        amp_prior = torch.matmul(self.mel_pinv, mel_lin)
        amp_prior = torch.clamp(torch.abs(amp_prior), min=1e-5)
        log_amp_prior = torch.log(amp_prior)

        # 2. Analytical H+N complex STFT excitation prior
        e_re, e_im = self.hn_prior(f0, vuv, noise_re, noise_im)

        # 3. Amplitude residual refinement
        xa = self.amp_in_norm(self.amp_in(log_amp_prior))
        for blk in self.amp_blocks:
            xa = blk(xa)
        delta_log_amp = self.amp_out(self.amp_out_norm(xa))
        log_amp = torch.clamp(log_amp_prior + delta_log_amp, min=-12.0, max=6.0)
        amp = torch.exp(log_amp)

        # 4. Complex vocal-tract filter estimation
        log_f0 = torch.log(torch.clamp(f0, min=0.0) + 1.0) * 0.1
        xp_mel = self.mel_stem(torch.cat([log_mel, log_f0, vuv], dim=1))
        xp_re = self.exc_re_stem(e_re)
        xp_im = self.exc_im_stem(e_im)
        xp = self.phase_in_norm(torch.cat([xp_mel, xp_re, xp_im], dim=1))
        for blk in self.phase_blocks:
            xp = blk(xp)
        h_complex = self.phase_out(self.phase_out_norm(xp))
        h_re, h_im = torch.split(h_complex, self.n_bins, dim=1)

        # 5. Complex source-filter product P = H * E + unit-circle normalization
        p_re = h_re * e_re - h_im * e_im
        p_im = h_re * e_im + h_im * e_re
        norm = torch.sqrt(p_re * p_re + p_im * p_im + 1e-8)
        cos_phi = p_re / norm
        sin_phi = p_im / norm

        spec_re = amp * cos_phi
        spec_im = amp * sin_phi
        return spec_re, spec_im

    def synthesize_torch(
        self,
        log_mel: torch.Tensor,
        f0: torch.Tensor,
        vuv: torch.Tensor,
        noise_re: torch.Tensor | None = None,
        noise_im: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Training-time helper returning (wav, spec_re, spec_im) via PyTorch iSTFT."""
        B, _, T = log_mel.shape
        if noise_re is None:
            noise_re = torch.randn((B, self.n_bins, T), device=log_mel.device, dtype=log_mel.dtype)
        if noise_im is None:
            noise_im = torch.randn((B, self.n_bins, T), device=log_mel.device, dtype=log_mel.dtype)
        spec_re, spec_im = self.forward(log_mel, f0, vuv, noise_re, noise_im)
        spec = torch.complex(spec_re.float(), spec_im.float())
        wav = torch.istft(
            spec,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            length=T * self.hop_length,
        )
        return wav, spec_re, spec_im


# --- Slim Discriminators (0.5x channels + Spectral Norm) tuned for 424-utterance ITA corpus ---

class SlimPeriodDiscriminator(nn.Module):
    def __init__(self, period: int):
        super().__init__()
        self.period = period
        chs = [1, 16, 64, 128, 256, 256]
        self.convs = nn.ModuleList([
            spectral_norm(nn.Conv2d(chs[i], chs[i + 1], (5, 1), (3, 1), padding=(2, 0)))
            for i in range(len(chs) - 1)
        ])
        self.conv_post = spectral_norm(nn.Conv2d(chs[-1], 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x: torch.Tensor):
        fmap = []
        b, c, t = x.shape
        if t % self.period != 0:
            n_pad = self.period - (t % self.period)
            x = F.pad(x, (0, n_pad), "reflect")
            t = t + n_pad
        x = x.view(b, c, t // self.period, self.period)
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class SlimMultiPeriodDiscriminator(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7, 11)):
        super().__init__()
        self.discriminators = nn.ModuleList([SlimPeriodDiscriminator(p) for p in periods])

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor):
        y_d_rs, y_d_gs, fmap_rs, fmap_gs = [], [], [], []
        for d in self.discriminators:
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
            y_d_rs.append(y_d_r)
            y_d_gs.append(y_d_g)
            fmap_rs.append(fmap_r)
            fmap_gs.append(fmap_g)
        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


class SlimResolutionDiscriminator(nn.Module):
    def __init__(self, n_fft: int, hop_length: int, win_length: int, ch: int = 16):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)
        self.convs = nn.ModuleList([
            spectral_norm(nn.Conv2d(1, ch, (3, 9), padding=(1, 4))),
            spectral_norm(nn.Conv2d(ch, ch, (3, 9), stride=(1, 2), padding=(1, 4))),
            spectral_norm(nn.Conv2d(ch, ch, (3, 9), stride=(1, 2), padding=(1, 4))),
            spectral_norm(nn.Conv2d(ch, ch, (3, 9), stride=(1, 2), padding=(1, 4))),
            spectral_norm(nn.Conv2d(ch, ch, (3, 3), padding=(1, 1))),
        ])
        self.conv_post = spectral_norm(nn.Conv2d(ch, 1, (3, 3), padding=(1, 1)))

    def _spec(self, x: torch.Tensor) -> torch.Tensor:
        x = x.squeeze(1)
        stft = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=True,
            return_complex=True,
        )
        return torch.abs(stft).unsqueeze(1)  # [B, 1, F, T]

    def forward(self, x: torch.Tensor):
        fmap = []
        x = self._spec(x)
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class SlimMultiResolutionDiscriminator(nn.Module):
    def __init__(self, resolutions=((512, 120, 512), (1024, 240, 1024), (2048, 480, 2048))):
        super().__init__()
        self.discriminators = nn.ModuleList([
            SlimResolutionDiscriminator(n_fft, hop, win, ch=16) for n_fft, hop, win in resolutions
        ])

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor):
        y_d_rs, y_d_gs, fmap_rs, fmap_gs = [], [], [], []
        for d in self.discriminators:
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
            y_d_rs.append(y_d_r)
            y_d_gs.append(y_d_g)
            fmap_rs.append(fmap_r)
            fmap_gs.append(fmap_g)
        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


def anti_wrapping_phase_loss(
    spec_re_gt: torch.Tensor,
    spec_im_gt: torch.Tensor,
    spec_re_hat: torch.Tensor,
    spec_im_hat: torch.Tensor,
    amp_weighted: bool = True,
) -> torch.Tensor:
    """Amplitude-weighted Anti-Wrapping Phase Loss (IP + GD + IAF)."""
    phi_gt = torch.atan2(spec_im_gt, spec_re_gt + 1e-8)
    phi_hat = torch.atan2(spec_im_hat, spec_re_hat + 1e-8)

    def aw(diff: torch.Tensor) -> torch.Tensor:
        return torch.abs(diff - 2.0 * math.pi * torch.round(diff / (2.0 * math.pi)))

    if amp_weighted:
        amp_gt = torch.sqrt(spec_re_gt * spec_re_gt + spec_im_gt * spec_im_gt + 1e-8)
        w = amp_gt / (amp_gt.amax(dim=(1, 2), keepdim=True) + 1e-6)
        w = w.clamp(min=0.05)
        l_ip = (aw(phi_gt - phi_hat) * w).mean()
        l_gd = (aw((phi_gt[:, 1:, :] - phi_gt[:, :-1, :]) - (phi_hat[:, 1:, :] - phi_hat[:, :-1, :])) * w[:, 1:, :]).mean()
        l_iaf = (aw((phi_gt[:, :, 1:] - phi_gt[:, :, :-1]) - (phi_hat[:, :, 1:] - phi_hat[:, :, :-1])) * w[:, :, 1:]).mean()
    else:
        l_ip = aw(phi_gt - phi_hat).mean()
        l_gd = aw((phi_gt[:, 1:, :] - phi_gt[:, :-1, :]) - (phi_hat[:, 1:, :] - phi_hat[:, :-1, :])).mean()
        l_iaf = aw((phi_gt[:, :, 1:] - phi_gt[:, :, :-1]) - (phi_hat[:, :, 1:] - phi_hat[:, :, :-1])).mean()

    return l_ip + l_gd + l_iaf
