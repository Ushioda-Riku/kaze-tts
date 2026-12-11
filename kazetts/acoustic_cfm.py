"""Loop 19: NanoConv-CFM-1M (Style-Conditioned OT-CFM Acoustic Model with Utterance-Level Duration Loss).

Fixes E2E over-smoothing (UTMOS 1.35 bottleneck) by replacing L1 mel regression with:
  1. Optimal-Transport Conditional Flow Matching (OT-CFM) around prior mu_mel (Grad-TTS / Matcha-TTS style)
  2. FiLM time-conditioned 1-4-1 ConvNeXt-1D U-Net velocity estimator (~1.05M total params)
  3. Explicit Style Embedding (0=recitation, 1=emotion) + Utterance-level total duration consistency
  4. Strict zero-duration masking for prosody symbols (^, $, ?, #, [, ])
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .acoustic import DSConv1dBlock, LengthRegulator
from .vocoder import ChannelLayerNorm, ConvNeXt1DBlock

PROSODY_IDS = (0, 2, 3, 4, 6, 7, 8)


class FiLMConvNeXt1DBlock(nn.Module):
    """ConvNeXt-1D block with FiLM time-step conditioning (scale, shift, gate)."""

    def __init__(self, dim: int, intermediate_dim: int, time_dim: int = 64, kernel_size: int = 7, dilation: int = 1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=pad, dilation=dilation, groups=dim)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.film = nn.Linear(time_dim, dim * 3)
        self.pw1 = nn.Linear(dim, intermediate_dim)
        self.pw2 = nn.Linear(intermediate_dim, dim)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        res = x
        h = self.dwconv(x).transpose(1, 2)  # [B, T, C]
        shift, scale, gate = self.film(t_emb).unsqueeze(1).chunk(3, dim=-1)
        h = self.norm(h) * (1.0 + scale) + shift
        h = self.pw2(F.gelu(self.pw1(h))) * (1.0 + gate)
        return res + h.transpose(1, 2)


class NanoConvCFMModel(nn.Module):
    """~1.05M parameter Style-Conditioned OT-CFM Japanese Acoustic Model."""

    def __init__(
        self,
        vocab_size: int = 53,
        n_styles: int = 4,
        enc_dim: int = 128,
        dec_dim: int = 96,
        bot_dim: int = 144,
        n_mels: int = 80,
        time_dim: int = 64,
        dropout: float = 0.20,
    ):
        super().__init__()
        self.enc_dim = enc_dim
        self.n_mels = n_mels
        self.time_dim = time_dim

        # 1. Phoneme + Style Encoder
        self.emb = nn.Embedding(vocab_size, enc_dim, padding_idx=0)
        self.style_emb = nn.Embedding(n_styles, enc_dim)
        self.emb_norm = ChannelLayerNorm(enc_dim)
        self.encoder = nn.ModuleList([
            ConvNeXt1DBlock(enc_dim, int(enc_dim * 2.5), kernel_size=7, dilation=d)
            for d in (1, 1, 2, 2, 1)
        ])
        self.enc_out_norm = ChannelLayerNorm(enc_dim)

        # 2. Variance Adaptor
        self.dur_pred = nn.Sequential(
            DSConv1dBlock(enc_dim, enc_dim, kernel_size=3, dropout=0.30),
            DSConv1dBlock(enc_dim, enc_dim, kernel_size=3, dropout=0.30),
            nn.Conv1d(enc_dim, 1, kernel_size=1),
        )
        self.length_regulator = LengthRegulator()
        self.pos_proj = nn.Conv1d(2, enc_dim, kernel_size=1)

        self.f0_pred = nn.Sequential(
            DSConv1dBlock(enc_dim, 64, kernel_size=5, dropout=dropout),
            DSConv1dBlock(64, 64, kernel_size=5, dropout=dropout),
            nn.Conv1d(64, 2, kernel_size=1),
        )
        self.energy_pred = nn.Sequential(
            DSConv1dBlock(enc_dim, 48, kernel_size=5, dropout=dropout),
            DSConv1dBlock(48, 48, kernel_size=5, dropout=dropout),
            nn.Conv1d(48, 1, kernel_size=1),
        )
        self.f0_cond_proj = nn.Conv1d(2, enc_dim, kernel_size=3, padding=1)
        self.energy_cond_proj = nn.Conv1d(1, enc_dim, kernel_size=3, padding=1)

        # Prior mean Mel predictor (provides clean Grad-TTS / Matcha-TTS prior mu_mel)
        self.prior_mel_head = nn.Sequential(
            DSConv1dBlock(enc_dim, 96, kernel_size=5, dropout=dropout),
            nn.Conv1d(96, n_mels, kernel_size=1),
        )

        # 3. OT-CFM 1-4-1 U-Net Velocity Estimator
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.cfm_in = nn.Conv1d(n_mels * 2 + enc_dim, dec_dim, kernel_size=1)  # [x_t, mu_mel, h_cond]
        self.dec_stem = FiLMConvNeXt1DBlock(dec_dim, dec_dim * 2, time_dim=time_dim, kernel_size=7, dilation=1)
        self.down_dw = nn.Conv1d(dec_dim, dec_dim, kernel_size=4, stride=2, padding=1, groups=dec_dim)
        self.down_pw = nn.Conv1d(dec_dim, bot_dim, kernel_size=1)
        self.down_norm = ChannelLayerNorm(bot_dim)
        self.bottleneck = nn.ModuleList([
            FiLMConvNeXt1DBlock(bot_dim, bot_dim * 2, time_dim=time_dim, kernel_size=7, dilation=d)
            for d in (1, 2, 4, 1)
        ])
        self.up_pw = nn.Conv1d(bot_dim, dec_dim * 2, kernel_size=1)
        self.dec_refine = FiLMConvNeXt1DBlock(dec_dim, dec_dim * 2, time_dim=time_dim, kernel_size=7, dilation=1)
        self.dec_out_norm = ChannelLayerNorm(dec_dim)
        self.vel_head = nn.Conv1d(dec_dim, n_mels, kernel_size=1)

    def _sinusoidal_t(self, t: torch.Tensor) -> torch.Tensor:
        half = self.time_dim // 2
        freqs = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / half)
        args = t.unsqueeze(-1) * freqs.unsqueeze(0) * 100.0
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    def encode_and_adapt(
        self,
        phoneme_ids: torch.Tensor,
        style_ids: Optional[torch.Tensor] = None,
        durations_gt: Optional[torch.Tensor] = None,
        f0_gt_norm: Optional[torch.Tensor] = None,
        vuv_gt: Optional[torch.Tensor] = None,
        energy_gt_norm: Optional[torch.Tensor] = None,
        duration_scale: float = 1.0,
        cond_noise_std: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        B = phoneme_ids.size(0)
        if style_ids is None:
            style_ids = torch.zeros(B, dtype=torch.long, device=phoneme_ids.device)
        st = self.style_emb(style_ids).unsqueeze(-1)  # [B, C, 1]
        x = self.emb_norm(self.emb(phoneme_ids).transpose(1, 2) + st)
        for blk in self.encoder:
            x = blk(x)
        h_enc = self.enc_out_norm(x)

        log_dur_pred = self.dur_pred(h_enc).squeeze(1)
        if durations_gt is not None:
            dur_used = durations_gt
            T_target = int(dur_used.sum(dim=1).max().item())
        else:
            dur_used = torch.clamp(torch.round(torch.expm1(log_dur_pred) * duration_scale), min=1).long()
            pm = (
                (phoneme_ids == 0) | (phoneme_ids == 2) | (phoneme_ids == 3)
                | (phoneme_ids == 4) | (phoneme_ids == 6) | (phoneme_ids == 7) | (phoneme_ids == 8)
            )
            dur_used = dur_used.masked_fill(pm, 0)
            T_target = None

        h_exp, rel_pos, log_dur_exp = self.length_regulator(h_enc, dur_used, max_len=T_target)
        h_exp = h_exp + self.pos_proj(torch.cat([rel_pos, log_dur_exp], dim=1))

        f0_out = self.f0_pred(h_exp)
        log_f0_pred, vuv_logit = f0_out[:, 0:1, :], f0_out[:, 1:2, :]
        vuv_prob = torch.sigmoid(vuv_logit)
        energy_pred = self.energy_pred(h_exp)

        if f0_gt_norm is not None and vuv_gt is not None and energy_gt_norm is not None:
            f0_c, vuv_c, en_c = f0_gt_norm, vuv_gt, energy_gt_norm
            if self.training and cond_noise_std > 0.0:
                f0_c = f0_c + torch.randn_like(f0_c) * cond_noise_std
                en_c = en_c + torch.randn_like(en_c) * cond_noise_std
        else:
            f0_c = log_f0_pred
            vuv_c = (vuv_prob > 0.5).to(log_f0_pred.dtype)
            en_c = energy_pred

        h_cond = h_exp + self.f0_cond_proj(torch.cat([f0_c, vuv_c], dim=1)) + self.energy_cond_proj(en_c)
        mu_mel = self.prior_mel_head(h_cond)

        return {
            "h_cond": h_cond,
            "mu_mel": mu_mel,
            "log_dur_pred": log_dur_pred,
            "log_f0_pred": log_f0_pred,
            "vuv_logit": vuv_logit,
            "vuv_prob": vuv_prob,
            "energy_pred": energy_pred,
        }

    def forward_velocity(self, x_t: torch.Tensor, t: torch.Tensor, mu_mel: torch.Tensor, h_cond: torch.Tensor):
        t_emb = self.time_mlp(self._sinusoidal_t(t))
        T = x_t.shape[-1]
        pad_t = T % 2
        inp = torch.cat([x_t, mu_mel, h_cond], dim=1)
        if pad_t != 0:
            inp = F.pad(inp, (0, 1), mode="replicate")
        hd = self.dec_stem(self.cfm_in(inp), t_emb)
        hb = self.down_norm(self.down_pw(self.down_dw(hd)))
        for blk in self.bottleneck:
            hb = blk(hb, t_emb)
        hu = self.up_pw(hb)
        B_u, C2, T2 = hu.shape
        hu = hu.view(B_u, C2 // 2, 2, T2).permute(0, 1, 3, 2).reshape(B_u, C2 // 2, T2 * 2)
        hr = self.dec_refine(hu + hd, t_emb)
        if pad_t != 0:
            hr = hr[:, :, :T]
        vel = self.vel_head(self.dec_out_norm(hr))
        return vel, hr

    def sample_euler(
        self,
        phoneme_ids: torch.Tensor,
        style_ids: Optional[torch.Tensor] = None,
        n_steps: int = 4,
        noise_scale: float = 0.667,
        duration_scale: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        ad = self.encode_and_adapt(phoneme_ids, style_ids=style_ids, duration_scale=duration_scale)
        mu = ad["mu_mel"]
        h_cond = ad["h_cond"]
        x = mu + noise_scale * torch.randn_like(mu)
        dt = 1.0 / float(n_steps)
        B = mu.size(0)
        for s in range(n_steps):
            t_val = torch.full((B,), float(s) * dt, device=mu.device, dtype=mu.dtype)
            v, _ = self.forward_velocity(x, t_val, mu, h_cond)
            x = x + dt * v
        ad["mel_coarse"] = mu
        ad["mel_final"] = x
        return ad
