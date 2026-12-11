"""Loop 4-8 Acoustic Model: NanoConv-UTAU-IB (Neural-UTAU Prototype Bank + IB-Frame Bidirectional Warp + 1-Step Refiner)."""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .acoustic import DSConv1dBlock, LengthRegulator
from .utau_ip import (
    IBFrameBidirectionalWarpHead,
    NeuralUTAUPrototypeBank,
    TinyConsistencyFlowRefiner,
)
from .vocoder import ChannelLayerNorm, ConvNeXt1DBlock


class NanoConvUTAUIPModel(nn.Module):
    """
    Combines NanoConv-JA-1M (~1.0M) with:
      - (A) NeuralUTAUPrototypeBank (learnable phoneme prototype bank + coarticulation gate)
      - (B) IBFrameBidirectionalWarpHead (I/B-frame 1D frequency warp + occlusion blend)
      - (C) TinyConsistencyFlowRefiner (1-step Rectified Flow post-refiner, optional)
    """

    def __init__(
        self,
        vocab_size: int = 53,
        enc_dim: int = 128,
        dec_dim: int = 96,
        bot_dim: int = 144,
        n_mels: int = 80,
    ):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, enc_dim, padding_idx=0)
        self.emb_norm = ChannelLayerNorm(enc_dim)
        self.encoder = nn.ModuleList([
            ConvNeXt1DBlock(enc_dim, int(enc_dim * 2.5), kernel_size=7, dilation=d)
            for d in (1, 1, 2, 2, 1)
        ])
        self.enc_out_norm = ChannelLayerNorm(enc_dim)

        self.dur_pred = nn.Sequential(
            DSConv1dBlock(enc_dim, enc_dim, kernel_size=3, dropout=0.30),
            DSConv1dBlock(enc_dim, enc_dim, kernel_size=3, dropout=0.30),
            nn.Conv1d(enc_dim, 1, kernel_size=1),
        )
        self.length_regulator = LengthRegulator()
        self.pos_proj = nn.Conv1d(2, enc_dim, kernel_size=1)

        self.f0_pred = nn.Sequential(
            DSConv1dBlock(enc_dim, 64, kernel_size=5, dropout=0.25),
            DSConv1dBlock(64, 64, kernel_size=5, dropout=0.25),
            nn.Conv1d(64, 2, kernel_size=1),
        )
        self.energy_pred = nn.Sequential(
            DSConv1dBlock(enc_dim, 48, kernel_size=5, dropout=0.25),
            DSConv1dBlock(48, 48, kernel_size=5, dropout=0.25),
            nn.Conv1d(48, 1, kernel_size=1),
        )
        self.f0_cond_proj = nn.Conv1d(2, enc_dim, kernel_size=3, padding=1)
        self.energy_cond_proj = nn.Conv1d(1, enc_dim, kernel_size=3, padding=1)

        # (A) Neural-UTAU Prototype Bank
        self.proto_bank = NeuralUTAUPrototypeBank(
            vocab_size=vocab_size, num_protos=4, t_proto=8, mel_dim=n_mels, hidden_dim=enc_dim
        )
        self.proto_to_dec = nn.Conv1d(n_mels, enc_dim, kernel_size=1)

        # U-Net ConvNeXt Decoder
        self.dec_in = nn.Conv1d(enc_dim, dec_dim, kernel_size=1)
        self.dec_stem = ConvNeXt1DBlock(dec_dim, dec_dim * 2, kernel_size=7, dilation=1)
        self.down_dw = nn.Conv1d(dec_dim, dec_dim, kernel_size=4, stride=2, padding=1, groups=dec_dim)
        self.down_pw = nn.Conv1d(dec_dim, bot_dim, kernel_size=1)
        self.down_norm = ChannelLayerNorm(bot_dim)
        self.bottleneck = nn.ModuleList([
            ConvNeXt1DBlock(bot_dim, bot_dim * 2, kernel_size=7, dilation=d)
            for d in (1, 2, 4, 1)
        ])
        self.up_pw = nn.Conv1d(bot_dim, dec_dim * 2, kernel_size=1)
        self.dec_refine = ConvNeXt1DBlock(dec_dim, dec_dim * 2, kernel_size=7, dilation=1)
        self.dec_out_norm = ChannelLayerNorm(dec_dim)

        # (B) Bidirectional I/B-Frame Warp Head
        self.ib_head = IBFrameBidirectionalWarpHead(hidden_dim=dec_dim, mel_dim=n_mels, stride=4, flow_rank=8)

        # (C) 1-Step Consistency Flow Refiner
        self.refiner = TinyConsistencyFlowRefiner(mel_dim=n_mels, cond_dim=dec_dim, hidden_dim=96, time_dim=32)

    def _expand_phoneme_ids(self, phoneme_ids: torch.Tensor, durations: torch.Tensor, max_len: int) -> torch.Tensor:
        B, T_p = phoneme_ids.shape
        out = phoneme_ids.new_zeros((B, max_len))
        for b in range(B):
            d_b = torch.clamp(durations[b].long(), min=0)
            total = int(d_b.sum().item())
            if total <= 0:
                continue
            take = min(total, max_len)
            out[b, :take] = torch.repeat_interleave(phoneme_ids[b], d_b)[:take]
        return out

    def forward(
        self,
        phoneme_ids: torch.Tensor,
        durations_gt: Optional[torch.Tensor] = None,
        f0_gt_norm: Optional[torch.Tensor] = None,
        vuv_gt: Optional[torch.Tensor] = None,
        energy_gt_norm: Optional[torch.Tensor] = None,
        cond_noise_std: float = 0.0,
        use_refiner: bool = False,
    ) -> Dict[str, torch.Tensor]:
        x = self.emb_norm(self.emb(phoneme_ids).transpose(1, 2))
        for blk in self.encoder:
            x = blk(x)
        h_enc = self.enc_out_norm(x)

        log_dur_pred = self.dur_pred(h_enc).squeeze(1)
        if durations_gt is not None:
            dur_used = durations_gt
            T_target = int(dur_used.sum(dim=1).max().item())
        else:
            dur_used = torch.clamp(torch.round(torch.expm1(log_dur_pred)), min=1).long()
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
            T_target = int(dur_used.sum(dim=1).max().item())

        h_exp, rel_pos, log_dur_exp = self.length_regulator(h_enc, dur_used, max_len=T_target)
        T = h_exp.shape[-1]
        ph_exp = self._expand_phoneme_ids(phoneme_ids, dur_used, T)
        boundary_prox = 1.0 - torch.sin(3.14159265 * rel_pos)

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

        mel_proto, proto_w = self.proto_bank(ph_exp, rel_pos.squeeze(1), boundary_prox, h_exp)
        h_dec_in = (
            h_exp
            + self.f0_cond_proj(torch.cat([f0_c, vuv_c], dim=1))
            + self.energy_cond_proj(en_c)
            + self.proto_to_dec(mel_proto)
        )

        pad_t = T % 2
        if pad_t != 0:
            h_dec_in = F.pad(h_dec_in, (0, 1), mode="replicate")
        hd = self.dec_stem(self.dec_in(h_dec_in))
        hb = self.down_norm(self.down_pw(self.down_dw(hd)))
        for blk in self.bottleneck:
            hb = blk(hb)
        hu = self.up_pw(hb)
        B_u, C2, T2 = hu.shape
        hu = hu.view(B_u, C2 // 2, 2, T2).permute(0, 1, 3, 2).reshape(B_u, C2 // 2, T2 * 2)
        hr = self.dec_refine(hu + hd)
        if pad_t != 0:
            hr = hr[:, :, :T]
        h_dec = self.dec_out_norm(hr)

        ib_out = self.ib_head(h_dec, mel_proto)
        mel_base = ib_out["mel_out"]
        mel_final = self.refiner.sample_1step(mel_base, h_dec) if use_refiner else mel_base

        return {
            "mel_coarse": mel_proto,
            "mel_base": mel_base,
            "mel_final": mel_final,
            "log_dur_pred": log_dur_pred,
            "log_f0_pred": log_f0_pred,
            "vuv_logit": vuv_logit,
            "vuv_prob": vuv_prob,
            "energy_pred": energy_pred,
            "h_mid": hr,
            "proto_weights": proto_w,
            "delta_r": ib_out["delta_r"],
        }
