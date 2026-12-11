"""NanoConv-JA-1M: Ultra-Lightweight (~1.0M) Non-Autoregressive Japanese Acoustic Model.

Architecture:
  - Phoneme + Japanese Pitch-Accent Prosody Embeddings (VOCAB_SIZE=53 -> d=128)
  - Phoneme Encoder: 5x ConvNeXt-1D (d=128, mid=320, k=7, dilations=[1,1,2,2,1])
  - Variance Adaptor:
      * Duration Predictor: 2x DS-Conv1d -> log(d + 1)
      * Length Regulator + Intra-phoneme relative position [rel_pos, log_dur] -> Linear(2, 128)
      * LogF0 + VUV Predictor: 2x DS-Conv1d (d=64) -> [log_f0_norm, vuv_logit]
      * Energy Predictor: 2x DS-Conv1d (d=48) -> [energy_norm]
      * Exposure-bias protection during training (noise injection + condition dropout)
  - 1-4-1 Temporal U-Net ConvNeXt-1D Decoder (100fps -> 50fps -> 100fps via PixelShuffle1D)
  - Residual Mel PostNet (2x DS-Conv1d) -> 80-bin Log-Mel
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .vocoder import ChannelLayerNorm, ConvNeXt1DBlock


class DSConv1dBlock(nn.Module):
    """Depthwise-Separable Conv1d + LayerNorm + SiLU + Dropout."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5, dropout: float = 0.25):
        super().__init__()
        pad = kernel_size // 2
        self.dw = nn.Conv1d(in_ch, in_ch, kernel_size, padding=pad, groups=in_ch)
        self.pw = nn.Conv1d(in_ch, out_ch, kernel_size=1)
        self.norm = ChannelLayerNorm(out_ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pw(self.dw(x))
        x = F.silu(self.norm(x))
        return self.drop(x)


class LengthRegulator(nn.Module):
    """Expands phoneme-level features to frame-level and computes intra-phoneme relative position (vectorized)."""

    def forward(
        self,
        h_enc: torch.Tensor,      # [B, C, T_p]
        durations: torch.Tensor,  # [B, T_p] integer frame counts
        max_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, T_p = h_enc.shape
        device = h_enc.device
        dtype = h_enc.dtype
        durations = torch.clamp(durations.long(), min=0)
        lengths = durations.sum(dim=1)
        T_max = int(max_len) if max_len is not None else int(lengths.max().item())
        T_max = max(T_max, 1)

        out = h_enc.new_zeros((B, C, T_max))
        rel_pos = h_enc.new_zeros((B, 1, T_max))
        log_dur_exp = h_enc.new_zeros((B, 1, T_max))

        for b in range(B):
            d_b = durations[b]
            total = int(d_b.sum().item())
            if total <= 0:
                continue
            take = min(total, T_max)
            # Vectorized phoneme-to-frame expansion on GPU
            idx = torch.repeat_interleave(torch.arange(T_p, device=device), d_b)[:take]
            out[b, :, :take] = h_enc[b, :, idx]
            d_rep = d_b[idx].to(dtype)
            log_dur_exp[b, 0, :take] = torch.log1p(d_rep)
            # Intra-phoneme relative position in [0, 1]
            ends = torch.cumsum(d_b, dim=0)
            starts = ends - d_b
            pos_in_ph = torch.arange(take, device=device, dtype=dtype) - starts[idx].to(dtype)
            denom = (d_rep - 1.0).clamp(min=1.0)
            rel_pos[b, 0, :take] = pos_in_ph / denom
        return out, rel_pos, log_dur_exp


class NanoConvAcousticModel(nn.Module):
    """~1.00M parameter Non-Autoregressive Japanese Acoustic Model."""

    def __init__(
        self,
        vocab_size: int = 53,
        enc_dim: int = 128,
        enc_layers: int = 5,
        dec_dim: int = 96,
        bot_dim: int = 144,
        bot_layers: int = 4,
        n_mels: int = 80,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.enc_dim = enc_dim
        self.n_mels = n_mels

        # 1. Phoneme + Prosody Embedding
        self.emb = nn.Embedding(vocab_size, enc_dim, padding_idx=0)
        self.emb_norm = ChannelLayerNorm(enc_dim)

        # 2. Phoneme Encoder (5x ConvNeXt-1D)
        dilations = [1, 1, 2, 2, 1][:enc_layers]
        self.encoder = nn.ModuleList([
            ConvNeXt1DBlock(enc_dim, int(enc_dim * 2.5), kernel_size=7, dilation=d)
            for d in dilations
        ])
        self.enc_out_norm = ChannelLayerNorm(enc_dim)

        # 3. Duration Predictor
        self.dur_pred = nn.Sequential(
            DSConv1dBlock(enc_dim, enc_dim, kernel_size=3, dropout=0.30),
            DSConv1dBlock(enc_dim, enc_dim, kernel_size=3, dropout=0.30),
            nn.Conv1d(enc_dim, 1, kernel_size=1),
        )
        self.length_regulator = LengthRegulator()
        self.pos_proj = nn.Conv1d(2, enc_dim, kernel_size=1)

        # 4. LogF0/VUV & Energy Predictors (frame-level)
        self.f0_pred = nn.Sequential(
            DSConv1dBlock(enc_dim, 64, kernel_size=5, dropout=dropout),
            DSConv1dBlock(64, 64, kernel_size=5, dropout=dropout),
            nn.Conv1d(64, 2, kernel_size=1),  # [log_f0_norm, vuv_logit]
        )
        self.energy_pred = nn.Sequential(
            DSConv1dBlock(enc_dim, 48, kernel_size=5, dropout=dropout),
            DSConv1dBlock(48, 48, kernel_size=5, dropout=dropout),
            nn.Conv1d(48, 1, kernel_size=1),
        )
        self.f0_cond_proj = nn.Conv1d(2, enc_dim, kernel_size=3, padding=1)
        self.energy_cond_proj = nn.Conv1d(1, enc_dim, kernel_size=3, padding=1)

        # 5. 1-4-1 Temporal U-Net ConvNeXt-1D Decoder (100fps -> 50fps -> 100fps)
        self.dec_in = nn.Conv1d(enc_dim, dec_dim, kernel_size=1)
        self.dec_stem = ConvNeXt1DBlock(dec_dim, dec_dim * 2, kernel_size=7, dilation=1)
        self.down_dw = nn.Conv1d(dec_dim, dec_dim, kernel_size=4, stride=2, padding=1, groups=dec_dim)
        self.down_pw = nn.Conv1d(dec_dim, bot_dim, kernel_size=1)
        self.down_norm = ChannelLayerNorm(bot_dim)

        bot_dilations = [1, 2, 4, 1][:bot_layers]
        self.bottleneck = nn.ModuleList([
            ConvNeXt1DBlock(bot_dim, bot_dim * 2, kernel_size=7, dilation=d)
            for d in bot_dilations
        ])

        self.up_pw = nn.Conv1d(bot_dim, dec_dim * 2, kernel_size=1)
        self.dec_refine = ConvNeXt1DBlock(dec_dim, dec_dim * 2, kernel_size=7, dilation=1)
        self.dec_out_norm = ChannelLayerNorm(dec_dim)
        self.mel_head = nn.Conv1d(dec_dim, n_mels, kernel_size=1)

        # 6. Residual Mel PostNet
        self.postnet = nn.Sequential(
            DSConv1dBlock(n_mels, n_mels, kernel_size=5, dropout=0.20),
            nn.Conv1d(n_mels, n_mels, kernel_size=5, padding=2, groups=n_mels),
            nn.Conv1d(n_mels, n_mels, kernel_size=1),
        )
        nn.init.zeros_(self.postnet[-1].weight)
        nn.init.zeros_(self.postnet[-1].bias)

    def forward(
        self,
        phoneme_ids: torch.Tensor,              # [B, T_p]
        durations_gt: Optional[torch.Tensor] = None,  # [B, T_p]
        f0_gt_norm: Optional[torch.Tensor] = None,    # [B, 1, T]
        vuv_gt: Optional[torch.Tensor] = None,        # [B, 1, T]
        energy_gt_norm: Optional[torch.Tensor] = None,# [B, 1, T]
        duration_scale: float = 1.0,
        cond_noise_std: float = 0.0,
        cond_drop_prob: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        # Encode
        x = self.emb(phoneme_ids).transpose(1, 2)  # [B, C, T_p]
        x = self.emb_norm(x)
        for blk in self.encoder:
            x = blk(x)
        h_enc = self.enc_out_norm(x)

        # Duration
        log_dur_pred = self.dur_pred(h_enc).squeeze(1)  # [B, T_p]
        if durations_gt is not None:
            dur_used = durations_gt
            T_target = int(dur_used.sum(dim=1).max().item())
        else:
            dur_used = torch.clamp(
                torch.round((torch.expm1(log_dur_pred)) * duration_scale), min=1
            ).long()
            # Keep pad and zero-duration prosody symbols (^, $, ?, #, [, ]) strictly 0 frames
            prosody_mask = (
                (phoneme_ids == 0)
                | (phoneme_ids == 2)
                | (phoneme_ids == 3)
                | (phoneme_ids == 4)
                | (phoneme_ids == 6)
                | (phoneme_ids == 7)
                | (phoneme_ids == 8)
            )
            dur_used = dur_used.masked_fill(prosody_mask, 0)
            T_target = None

        h_exp, rel_pos, log_dur_exp = self.length_regulator(h_enc, dur_used, max_len=T_target)
        h_exp = h_exp + self.pos_proj(torch.cat([rel_pos, log_dur_exp], dim=1))

        # Predict F0/VUV & Energy
        f0_out = self.f0_pred(h_exp)
        log_f0_pred = f0_out[:, 0:1, :]
        vuv_logit = f0_out[:, 1:2, :]
        vuv_prob = torch.sigmoid(vuv_logit)
        energy_pred = self.energy_pred(h_exp)

        # Condition selection (with training-time exposure bias protection)
        if f0_gt_norm is not None and vuv_gt is not None and energy_gt_norm is not None:
            f0_c = f0_gt_norm
            vuv_c = vuv_gt
            en_c = energy_gt_norm
            if self.training and cond_noise_std > 0.0:
                f0_c = f0_c + torch.randn_like(f0_c) * cond_noise_std
                en_c = en_c + torch.randn_like(en_c) * cond_noise_std
            if self.training and cond_drop_prob > 0.0:
                keep = (torch.rand((f0_c.size(0), 1, 1), device=f0_c.device) > cond_drop_prob).float()
                f0_c = f0_c * keep
                en_c = en_c * keep
        else:
            f0_c = log_f0_pred
            vuv_c = (vuv_prob > 0.5).to(log_f0_pred.dtype)
            en_c = energy_pred

        h_dec_in = h_exp + self.f0_cond_proj(torch.cat([f0_c, vuv_c], dim=1)) + self.energy_cond_proj(en_c)

        # 1-4-1 U-Net Decoder
        T = h_dec_in.shape[-1]
        pad_t = T % 2
        if pad_t != 0:
            h_dec_in = F.pad(h_dec_in, (0, 1), mode="replicate")

        hd = self.dec_stem(self.dec_in(h_dec_in))
        h_skip = hd

        hb = self.down_norm(self.down_pw(self.down_dw(hd)))  # [B, bot_dim, T//2]
        for blk in self.bottleneck:
            hb = blk(hb)

        # 1D PixelShuffle (scale=2) without transposed conv
        hu = self.up_pw(hb)  # [B, 2*dec_dim, T//2]
        B_u, C2, T2 = hu.shape
        hu = hu.view(B_u, C2 // 2, 2, T2).permute(0, 1, 3, 2).reshape(B_u, C2 // 2, T2 * 2)

        hr = self.dec_refine(hu + h_skip)
        if pad_t != 0:
            hr = hr[:, :, :T]

        mel_coarse = self.mel_head(self.dec_out_norm(hr))
        mel_final = mel_coarse + self.postnet(mel_coarse)

        return {
            "mel_coarse": mel_coarse,
            "mel_final": mel_final,
            "log_dur_pred": log_dur_pred,
            "log_f0_pred": log_f0_pred,
            "vuv_logit": vuv_logit,
            "vuv_prob": vuv_prob,
            "energy_pred": energy_pred,
            "h_mid": hr,  # exposed for training-time WavLM REPA loss
        }
