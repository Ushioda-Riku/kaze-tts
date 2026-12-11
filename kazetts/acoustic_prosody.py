"""KazeProsodyAcousticModel (Loops 22-29): Warm-Start-Compatible Pitch-First Japanese Prosody TTS.

Extends NanoConvAcousticModel (~1.00M) with modular, zero-initialized prosody upgrades
that preserve 100% warm-start compatibility with acoustic_ctc_loop18_best.pt (OOD CER 2.16%):
  - Loop 22: 16-dim dense per-phoneme mora prosody features preserved through LengthRegulator
  - Loop 23: Pitch-First conditioned decoder with Low-Rank Conv1D-AdaLN (r=16, +~21K params)
  - Loop 24: Deterministic Fujisaki H/L + declination + downstep + BPM prior + bounded residual
  - Loop 25: Factorized Domain Style (recitation/emotion/UNCOND) + 6-dim zero-anchored residual AdaLN-Zero
  - Loop 26: Differentiable ONNX-native 5-tap FIR residual F0 smoother (zero Loop ops)
  - Loop 28: Zero-initialized dense prosody conditioning into Duration Predictor
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .acoustic import DSConv1dBlock, LengthRegulator
from .prosody import PROSODY_FEAT_DIM
from .vocoder import ChannelLayerNorm, ConvNeXt1DBlock


class DilatedDSConv1dBlock(nn.Module):
    """Depthwise-Separable Dilated Conv1d + LayerNorm + SiLU + Residual + Dropout."""

    def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.25):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.dw = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation, groups=channels)
        self.pw = nn.Conv1d(channels, channels, kernel_size=1)
        self.norm = ChannelLayerNorm(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(F.silu(self.norm(self.pw(self.dw(x)))))


class LowRankAdaLN1D(nn.Module):
    """Zero-initialized low-rank FiLM / AdaLN modulation (no Transpose, ONNX-native)."""

    def __init__(self, channels: int, cond_dim: int):
        super().__init__()
        self.channels = channels
        self.proj = nn.Conv1d(cond_dim, channels * 2, kernel_size=1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gb = self.proj(cond)
        gamma, beta = gb[:, : self.channels, :], gb[:, self.channels :, :]
        return x * (1.0 + gamma) + beta


class StyleModulator1D(nn.Module):
    """Broadcast T=1 style AdaLN-Zero modulation (ultra-low CPU overhead)."""

    def __init__(self, channels: int, style_dim: int):
        super().__init__()
        self.channels = channels
        self.proj = nn.Linear(style_dim, channels * 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, style_vec: torch.Tensor) -> torch.Tensor:
        # style_vec: [B, style_dim]
        gb = self.proj(style_vec).unsqueeze(-1)  # [B, 2C, 1]
        gamma, beta = gb[:, : self.channels, :], gb[:, self.channels :, :]
        return x * (1.0 + gamma) + beta


class LengthRegulatorWithProsody(nn.Module):
    """Expands h_enc [B, C, T_p] AND pros_feat [B, P, T_p] simultaneously to frame level."""

    def forward(
        self,
        h_enc: torch.Tensor,
        pros_feat: torch.Tensor,
        durations: torch.Tensor,
        max_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, T_p = h_enc.shape
        P = pros_feat.shape[1]
        device = h_enc.device
        dtype = h_enc.dtype
        durations = torch.clamp(durations.long(), min=0)
        lengths = durations.sum(dim=1)
        T_max = int(max_len) if max_len is not None else int(lengths.max().item())
        T_max = max(T_max, 1)

        h_out = h_enc.new_zeros((B, C, T_max))
        p_out = pros_feat.new_zeros((B, P, T_max))
        rel_pos = h_enc.new_zeros((B, 1, T_max))
        log_dur_exp = h_enc.new_zeros((B, 1, T_max))

        for b in range(B):
            d_b = durations[b]
            total = int(d_b.sum().item())
            if total <= 0:
                continue
            take = min(total, T_max)
            idx = torch.repeat_interleave(torch.arange(T_p, device=device), d_b)[:take]
            h_out[b, :, :take] = h_enc[b, :, idx]
            p_out[b, :, :take] = pros_feat[b, :, idx]
            d_rep = d_b[idx].to(dtype)
            log_dur_exp[b, 0, :take] = torch.log1p(d_rep)
            ends = torch.cumsum(d_b, dim=0)
            starts = ends - d_b
            pos_in_ph = torch.arange(take, device=device, dtype=dtype) - starts[idx].to(dtype)
            denom = (d_rep - 1.0).clamp(min=1.0)
            rel_pos[b, 0, :take] = pos_in_ph / denom
        return h_out, p_out, rel_pos, log_dur_exp


class KazeProsodyAcousticModel(nn.Module):
    """~1.08M parameter Pitch-First Japanese Prosody Acoustic Model (warm-startable from NanoConvAcousticModel)."""

    def __init__(
        self,
        vocab_size: int = 53,
        prosody_dim: int = PROSODY_FEAT_DIM,
        enc_dim: int = 128,
        enc_layers: int = 5,
        dec_dim: int = 96,
        bot_dim: int = 144,
        bot_layers: int = 4,
        n_mels: int = 80,
        pitch_rank: int = 16,
        style_dim: int = 32,
        dropout: float = 0.25,
        use_dense_prosody: bool = True,
        use_pitch_first_adaln: bool = True,
        use_fujisaki_prior: bool = True,
        use_style_cond: bool = True,
        use_f0_fir_smooth: bool = False,
        use_dur_prosody: bool = False,
        enc_grad_scale: float = 0.2,
        res_bound: float = 0.90,  # in z-score log-F0 space (~+-0.215 Np / +-3.7 semitones: non-cancelling!)
    ):
        super().__init__()
        self.enc_dim = enc_dim
        self.dec_dim = dec_dim
        self.bot_dim = bot_dim
        self.n_mels = n_mels
        self.prosody_dim = prosody_dim
        self.use_dense_prosody = use_dense_prosody
        self.use_pitch_first_adaln = use_pitch_first_adaln
        self.use_fujisaki_prior = use_fujisaki_prior
        self.use_style_cond = use_style_cond
        self.use_f0_fir_smooth = use_f0_fir_smooth
        self.use_dur_prosody = use_dur_prosody
        self.enc_grad_scale = enc_grad_scale
        self.res_bound = res_bound

        # --- Core NanoConvAcousticModel modules (exact names for 100% warm-start compatibility) ---
        self.emb = nn.Embedding(vocab_size, enc_dim, padding_idx=0)
        self.emb_norm = ChannelLayerNorm(enc_dim)

        dilations = [1, 1, 2, 2, 1][:enc_layers]
        self.encoder = nn.ModuleList([
            ConvNeXt1DBlock(enc_dim, int(enc_dim * 2.5), kernel_size=7, dilation=d)
            for d in dilations
        ])
        self.enc_out_norm = ChannelLayerNorm(enc_dim)

        self.dur_pred = nn.Sequential(
            DSConv1dBlock(enc_dim, enc_dim, kernel_size=3, dropout=0.30),
            DSConv1dBlock(enc_dim, enc_dim, kernel_size=3, dropout=0.30),
            nn.Conv1d(enc_dim, 1, kernel_size=1),
        )
        self.length_regulator = LengthRegulator()
        self.lr_pros = LengthRegulatorWithProsody()
        self.pos_proj = nn.Conv1d(2, enc_dim, kernel_size=1)

        # Original f0_pred / energy_pred / cond_proj kept for warm-start compatibility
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

        self.postnet = nn.Sequential(
            DSConv1dBlock(n_mels, n_mels, kernel_size=5, dropout=0.20),
            nn.Conv1d(n_mels, n_mels, kernel_size=5, padding=2, groups=n_mels),
            nn.Conv1d(n_mels, n_mels, kernel_size=1),
        )
        nn.init.zeros_(self.postnet[-1].weight)
        nn.init.zeros_(self.postnet[-1].bias)

        # --- Loop 22: Dense Per-Phoneme Mora Prosody Injection (zero-initialized residual) ---
        if use_dense_prosody:
            self.pros_dec_proj = nn.Sequential(
                nn.Conv1d(prosody_dim, 48, kernel_size=1),
                nn.SiLU(),
                nn.Conv1d(48, enc_dim, kernel_size=1),
            )
            nn.init.zeros_(self.pros_dec_proj[-1].weight)
            nn.init.zeros_(self.pros_dec_proj[-1].bias)

            # Anti-memorization bottleneck on h_exp (128 -> 16 with strong dropout) so F0 residual head
            # CANNOT cancel y_prior_norm (y_prior_norm is strictly excluded from pf_in!) and relies on
            # generalizable dense prosody + micro-prosody (RF = 610 ms!)
            self.pf_h_proj = nn.Sequential(
                nn.Conv1d(enc_dim, 16, kernel_size=1),
                nn.SiLU(),
                nn.Dropout(0.45),
            )
            pf_in = 16 + prosody_dim + 2  # + rel_pos, log_dur_exp (NO y_prior_norm!)
            self.pf_in_proj = nn.Conv1d(pf_in, 80, kernel_size=1)
            self.pf_blocks = nn.Sequential(
                DilatedDSConv1dBlock(80, kernel_size=5, dilation=1, dropout=dropout),
                DilatedDSConv1dBlock(80, kernel_size=5, dilation=2, dropout=dropout),
                DilatedDSConv1dBlock(80, kernel_size=5, dilation=4, dropout=dropout),
                DilatedDSConv1dBlock(80, kernel_size=5, dilation=8, dropout=dropout),
            )
            self.pf_f0_head = nn.Conv1d(80, 1, kernel_size=1)

            # Dedicated full-bandwidth V/UV branch (phoneme identity is crucial for voicing!)
            self.pf_vuv_net = nn.Sequential(
                DSConv1dBlock(enc_dim + prosody_dim + 2, 64, kernel_size=5, dropout=dropout),
                DSConv1dBlock(64, 64, kernel_size=5, dropout=dropout),
                nn.Conv1d(64, 1, kernel_size=1),
            )
            if use_fujisaki_prior:
                nn.init.zeros_(self.pf_f0_head.weight)
                nn.init.zeros_(self.pf_f0_head.bias)

        # --- Loop 23: Low-Rank Conv1D-AdaLN Pitch-First Conditioning ---
        if use_pitch_first_adaln:
            # Takes [log_f0, delta_log_f0, vuv_prob] -> r=16 shared pitch embedding
            self.pitch_enc = nn.Sequential(
                nn.Conv1d(3, 32, kernel_size=3, padding=1),
                nn.SiLU(),
                nn.Conv1d(32, pitch_rank, kernel_size=3, padding=1),
                nn.SiLU(),
            )
            self.pitch_in_add = nn.Conv1d(pitch_rank, enc_dim, kernel_size=1)
            nn.init.zeros_(self.pitch_in_add.weight)
            nn.init.zeros_(self.pitch_in_add.bias)

            self.adaln_stem = LowRankAdaLN1D(dec_dim, pitch_rank)
            self.adaln_bot = nn.ModuleList([LowRankAdaLN1D(bot_dim, pitch_rank) for _ in range(bot_layers)])
            self.adaln_refine = LowRankAdaLN1D(dec_dim, pitch_rank)

        # --- Loop 25: Factorized Domain Style + Zero-Anchored Utterance Residual AdaLN-Zero ---
        if use_style_cond:
            # 0=UNCOND, 1=recitation, 2=emotion
            self.style_dom_emb = nn.Embedding(3, style_dim)
            self.style_res_mlp = nn.Sequential(
                nn.Linear(6, style_dim),
                nn.SiLU(),
                nn.Linear(style_dim, style_dim),
            )
            nn.init.zeros_(self.style_res_mlp[-1].weight)
            nn.init.zeros_(self.style_res_mlp[-1].bias)
            self.style_f0_mod = StyleModulator1D(80, style_dim)
            self.style_dec_mod = StyleModulator1D(dec_dim, style_dim)
            self.style_bot_mod = StyleModulator1D(bot_dim, style_dim)

        # --- Loop 26: Differentiable ONNX-native 5-tap FIR Residual F0 Smoother ---
        if use_f0_fir_smooth:
            self.fir_logits = nn.Parameter(torch.tensor([-1.5, -0.4, 1.4, -0.4, -1.5], dtype=torch.float32))

        # --- Loop 28: Zero-initialized Prosody Conditioning for Duration Predictor ---
        if use_dur_prosody:
            self.dur_pros_proj = nn.Sequential(
                nn.Conv1d(prosody_dim, 32, kernel_size=1),
                nn.SiLU(),
                nn.Conv1d(32, enc_dim, kernel_size=1),
            )
            nn.init.zeros_(self.dur_pros_proj[-1].weight)
            nn.init.zeros_(self.dur_pros_proj[-1].bias)
            if use_style_cond:
                self.style_dur_mod = StyleModulator1D(enc_dim, style_dim)

    def load_from_nanoconv(self, ckpt_path: str, map_location="cpu") -> Tuple[list, list]:
        sd = torch.load(ckpt_path, map_location=map_location, weights_only=True)
        missing, unexpected = self.load_state_dict(sd, strict=False)
        return missing, unexpected

    def compute_style_vec(
        self,
        style_id: Optional[torch.Tensor],
        u_res: Optional[torch.Tensor],
        B: int,
        device: torch.device,
        res_drop_prob: float = 0.0,
        full_drop_prob: float = 0.0,
    ) -> Optional[torch.Tensor]:
        if not self.use_style_cond:
            return None
        if style_id is None:
            style_id = torch.ones((B,), dtype=torch.long, device=device)  # default: recitation=1
        sid = style_id.clone()
        if self.training and full_drop_prob > 0.0:
            drop_full = torch.rand((B,), device=device) < full_drop_prob
            sid = torch.where(drop_full, torch.zeros_like(sid), sid)
        else:
            drop_full = torch.zeros((B,), dtype=torch.bool, device=device)

        c_dom = self.style_dom_emb(sid)  # [B, style_dim]
        if u_res is not None:
            u_in = u_res
            if self.training:
                u_in = u_in + torch.randn_like(u_in) * 0.12
            c_res = self.style_res_mlp(u_in)
            if self.training and res_drop_prob > 0.0:
                drop_r = (torch.rand((B, 1), device=device) < res_drop_prob) | drop_full.unsqueeze(1)
                c_res = c_res * (~drop_r).to(c_res.dtype)
            elif self.training:
                c_res = c_res * (~drop_full.unsqueeze(1)).to(c_res.dtype)
            return c_dom + c_res
        return c_dom

    def encode(
        self,
        phoneme_ids: torch.Tensor,
        pros_feat: Optional[torch.Tensor] = None,
        style_vec: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.emb_norm(self.emb(phoneme_ids).transpose(1, 2))
        for blk in self.encoder:
            x = blk(x)
        h_enc = self.enc_out_norm(x)

        dur_in = h_enc
        if self.use_dur_prosody and pros_feat is not None:
            dur_in = dur_in + self.dur_pros_proj(pros_feat)
            if self.use_style_cond and style_vec is not None:
                dur_in = self.style_dur_mod(dur_in, style_vec)
        log_dur_pred = self.dur_pred(dur_in).squeeze(1)
        return h_enc, log_dur_pred

    def decode_frames(
        self,
        h_exp: torch.Tensor,           # [B, enc_dim, T]
        pros_exp: torch.Tensor,        # [B, 16, T]
        rel_pos: torch.Tensor,         # [B, 1, T]
        log_dur_exp: torch.Tensor,     # [B, 1, T]
        y_prior_norm: Optional[torch.Tensor] = None,  # [B, 1, T]
        style_vec: Optional[torch.Tensor] = None,     # [B, style_dim]
        f0_gt_norm: Optional[torch.Tensor] = None,
        vuv_gt: Optional[torch.Tensor] = None,
        energy_gt_norm: Optional[torch.Tensor] = None,
        cond_noise_std: float = 0.0,
        cond_drop_prob: float = 0.0,
        pros_drop_prob: float = 0.0,
        use_pred_pitch_prob: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        B, _, T = h_exp.shape
        device = h_exp.device

        if y_prior_norm is None:
            y_prior_norm = h_exp.new_zeros((B, 1, T))

        pros_in = pros_exp
        if self.training and pros_drop_prob > 0.0:
            keep_p = (torch.rand((B, 1, 1), device=device) >= pros_drop_prob).to(pros_in.dtype)
            pros_in = pros_in * keep_p

        # 1. Pitch-First Prediction (with soft gradient scaling to protect encoder OOD CER)
        h_pos = h_exp + self.pos_proj(torch.cat([rel_pos, log_dur_exp], dim=1))
        if self.use_dense_prosody:
            h_for_pf = self.enc_grad_scale * h_pos + (1.0 - self.enc_grad_scale) * h_pos.detach()
            h_pf_bot = self.pf_h_proj(h_for_pf)
            pf_x = self.pf_in_proj(torch.cat([h_pf_bot, pros_in, rel_pos, log_dur_exp], dim=1))
            if self.use_style_cond and style_vec is not None:
                pf_x = self.style_f0_mod(pf_x, style_vec)
            pf_h = self.pf_blocks(pf_x)
            raw_f0 = self.pf_f0_head(pf_h)
            vuv_logit = self.pf_vuv_net(torch.cat([h_for_pf, pros_in, rel_pos, log_dur_exp], dim=1))

            if self.use_fujisaki_prior:
                delta_f0 = self.res_bound * torch.tanh(raw_f0 / self.res_bound)
                if self.use_f0_fir_smooth:
                    w_fir = F.softmax(self.fir_logits, dim=0).view(1, 1, -1)
                    delta_f0 = F.conv1d(F.pad(delta_f0, (2, 2), mode="replicate"), w_fir)
                log_f0_pred = y_prior_norm + delta_f0
            else:
                delta_f0 = raw_f0
                if self.use_f0_fir_smooth:
                    w_fir = F.softmax(self.fir_logits, dim=0).view(1, 1, -1)
                    log_f0_pred = F.conv1d(F.pad(raw_f0, (2, 2), mode="replicate"), w_fir)
                else:
                    log_f0_pred = raw_f0
        else:
            f0_out = self.f0_pred(h_pos)
            log_f0_pred = f0_out[:, 0:1, :]
            vuv_logit = f0_out[:, 1:2, :]
            delta_f0 = log_f0_pred

        vuv_prob = torch.sigmoid(vuv_logit)
        energy_pred = self.energy_pred(h_pos)

        # 2. Pitch & Energy Conditioning Selection (Utterance-level Scheduled Sampling + strict detach)
        if f0_gt_norm is not None and vuv_gt is not None and energy_gt_norm is not None:
            if self.training and use_pred_pitch_prob > 0.0:
                use_pred = (torch.rand((B, 1, 1), device=device) < use_pred_pitch_prob).to(h_exp.dtype)
                f0_gt_n = f0_gt_norm + (torch.randn_like(f0_gt_norm) * cond_noise_std if cond_noise_std > 0 else 0.0)
                en_gt_n = energy_gt_norm + (torch.randn_like(energy_gt_norm) * cond_noise_std if cond_noise_std > 0 else 0.0)
                f0_c = use_pred * log_f0_pred.detach() + (1.0 - use_pred) * f0_gt_n
                vuv_c = use_pred * vuv_prob.detach() + (1.0 - use_pred) * vuv_gt
                en_c = use_pred * energy_pred.detach() + (1.0 - use_pred) * en_gt_n
            else:
                f0_c = f0_gt_norm + (torch.randn_like(f0_gt_norm) * cond_noise_std if (self.training and cond_noise_std > 0) else 0.0)
                vuv_c = vuv_gt
                en_c = energy_gt_norm + (torch.randn_like(energy_gt_norm) * cond_noise_std if (self.training and cond_noise_std > 0) else 0.0)
            if self.training and cond_drop_prob > 0.0:
                keep_c = (torch.rand((B, 1, 1), device=device) >= cond_drop_prob).to(h_exp.dtype)
                f0_c = f0_c * keep_c
                en_c = en_c * keep_c
        else:
            f0_c = log_f0_pred
            vuv_c = vuv_prob
            en_c = energy_pred

        # 3. Decoder Input Assembly
        h_dec_in = h_pos + self.f0_cond_proj(torch.cat([f0_c, vuv_c], dim=1)) + self.energy_cond_proj(en_c)
        if self.use_dense_prosody:
            h_dec_in = h_dec_in + self.pros_dec_proj(pros_in)

        u_pitch = None
        if self.use_pitch_first_adaln:
            df0_c = F.pad(f0_c[:, :, 1:] - f0_c[:, :, :-1], (1, 0))
            p_feat = torch.cat([f0_c, df0_c, vuv_c], dim=1)  # [B, 3, T]
            u_pitch = self.pitch_enc(p_feat)                 # [B, pitch_rank, T]
            if self.training and cond_drop_prob > 0.0:
                keep_u = (torch.rand((B, 1, 1), device=device) >= cond_drop_prob).to(u_pitch.dtype)
                u_pitch = u_pitch * keep_u
            h_dec_in = h_dec_in + self.pitch_in_add(u_pitch)

        # 4. 1-4-1 U-Net Mel Decoder with Low-Rank Pitch AdaLN + Style AdaLN-Zero
        pad_t = T % 2
        if pad_t != 0:
            h_dec_in = F.pad(h_dec_in, (0, 1), mode="replicate")
            if u_pitch is not None:
                u_pitch = F.pad(u_pitch, (0, 1), mode="replicate")

        hd = self.dec_in(h_dec_in)
        if u_pitch is not None:
            hd = self.adaln_stem(hd, u_pitch)
        if self.use_style_cond and style_vec is not None:
            hd = self.style_dec_mod(hd, style_vec)
        hd = self.dec_stem(hd)
        h_skip = hd

        hb = self.down_norm(self.down_pw(self.down_dw(hd)))  # [B, bot_dim, T_even//2]
        u_pitch_half = F.avg_pool1d(u_pitch, kernel_size=2, stride=2) if u_pitch is not None else None
        if self.use_style_cond and style_vec is not None:
            hb = self.style_bot_mod(hb, style_vec)
        for i, blk in enumerate(self.bottleneck):
            if u_pitch_half is not None:
                hb = self.adaln_bot[i](hb, u_pitch_half)
            hb = blk(hb)

        hu = self.up_pw(hb)
        B_u, C2, T2 = hu.shape
        hu = hu.view(B_u, C2 // 2, 2, T2).permute(0, 1, 3, 2).reshape(B_u, C2 // 2, T2 * 2)

        hr_in = hu + h_skip
        if u_pitch is not None:
            hr_in = self.adaln_refine(hr_in, u_pitch)
        hr = self.dec_refine(hr_in)
        if pad_t != 0:
            hr = hr[:, :, :T]

        mel_coarse = self.mel_head(self.dec_out_norm(hr))
        mel_final = mel_coarse + self.postnet(mel_coarse)

        return {
            "mel_coarse": mel_coarse,
            "mel_final": mel_final,
            "log_f0_pred": log_f0_pred,
            "delta_log_f0": delta_f0,
            "vuv_logit": vuv_logit,
            "vuv_prob": vuv_prob,
            "energy_pred": energy_pred,
            "h_mid": hr,
        }

    def forward(
        self,
        phoneme_ids: torch.Tensor,
        pros_feat: torch.Tensor,
        durations_gt: Optional[torch.Tensor] = None,
        y_prior_norm: Optional[torch.Tensor] = None,
        style_id: Optional[torch.Tensor] = None,
        u_res: Optional[torch.Tensor] = None,
        f0_gt_norm: Optional[torch.Tensor] = None,
        vuv_gt: Optional[torch.Tensor] = None,
        energy_gt_norm: Optional[torch.Tensor] = None,
        duration_scale: float = 1.0,
        cond_noise_std: float = 0.0,
        cond_drop_prob: float = 0.0,
        pros_drop_prob: float = 0.0,
        use_pred_pitch_prob: float = 0.0,
        res_drop_prob: float = 0.0,
        full_drop_prob: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        B = phoneme_ids.size(0)
        style_vec = self.compute_style_vec(style_id, u_res, B, phoneme_ids.device, res_drop_prob, full_drop_prob)
        h_enc, log_dur_pred = self.encode(phoneme_ids, pros_feat=pros_feat, style_vec=style_vec)

        if durations_gt is not None:
            dur_used = durations_gt
            T_target = int(dur_used.sum(dim=1).max().item())
        else:
            dur_used = torch.clamp(torch.round(torch.expm1(log_dur_pred) * duration_scale), min=1).long()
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

        h_exp, pros_exp, rel_pos, log_dur_exp = self.lr_pros(h_enc, pros_feat, dur_used, max_len=T_target)
        out = self.decode_frames(
            h_exp, pros_exp, rel_pos, log_dur_exp,
            y_prior_norm=y_prior_norm, style_vec=style_vec,
            f0_gt_norm=f0_gt_norm, vuv_gt=vuv_gt, energy_gt_norm=energy_gt_norm,
            cond_noise_std=cond_noise_std, cond_drop_prob=cond_drop_prob,
            pros_drop_prob=pros_drop_prob, use_pred_pitch_prob=use_pred_pitch_prob,
        )
        out["log_dur_pred"] = log_dur_pred
        out["durations_used"] = dur_used
        return out
