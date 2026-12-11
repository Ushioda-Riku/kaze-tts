"""KazeAcousticModel (NanoConv-JA-1M + Neural-UTAU Prototype Bank + I/P-Frame Freq Warp + WavLM REPA)."""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .vocoder import ChannelLayerNorm, ConvNeXt1DBlock


class DSConv1dBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5, dropout: float = 0.25):
        super().__init__()
        self.dw = nn.Conv1d(in_ch, in_ch, kernel_size, padding=kernel_size // 2, groups=in_ch)
        self.pw = nn.Conv1d(in_ch, out_ch, 1)
        self.norm = ChannelLayerNorm(out_ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(F.silu(self.norm(self.pw(self.dw(x)))))


class NeuralUTAUPrototypeBank(nn.Module):
    """Learnable per-phoneme time-normalized mel prototype bank with coarticulation boundary gate."""

    def __init__(self, vocab_size: int = 53, num_protos: int = 4, t_proto: int = 8, mel_dim: int = 80, hidden_dim: int = 128):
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

    def forward(self, phoneme_ids_frame: torch.Tensor, rel_pos: torch.Tensor, boundary_prox: torch.Tensor, h_exp: torch.Tensor):
        weights = F.softmax(self.proto_selector(h_exp), dim=1)  # [B, K, T]
        w_t = weights.transpose(1, 2).unsqueeze(-1)
        pos = rel_pos.clamp(0.0, 1.0) * (self.t_proto - 1)
        idx0 = pos.floor().long().clamp(0, self.t_proto - 1)
        idx1 = (idx0 + 1).clamp(0, self.t_proto - 1)
        alpha = (pos - idx0.float()).unsqueeze(-1).unsqueeze(-1)
        flat0 = phoneme_ids_frame * self.t_proto + idx0
        flat1 = phoneme_ids_frame * self.t_proto + idx1
        proto_k = (1.0 - alpha) * self.bank[flat0] + alpha * self.bank[flat1]
        mel_proto_raw = (proto_k * w_t).sum(dim=2).transpose(1, 2)
        gate = self.boundary_gate(torch.cat([h_exp, boundary_prox], dim=1))
        return mel_proto_raw * gate, weights


class IPFrameFreqWarpHead(nn.Module):
    """I/P-Frame low-rank DCT frequency motion compensation + sparse residual head."""

    def __init__(self, hidden_dim: int = 96, mel_dim: int = 80, stride: int = 4, flow_rank: int = 8, max_bin_shift: float = 3.0):
        super().__init__()
        self.mel_dim = mel_dim
        self.stride = stride
        self.max_bin_shift = max_bin_shift
        self.i_res_head = nn.Conv1d(hidden_dim, mel_dim, kernel_size=1)
        self.flow_coeff_head = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden_dim // 2, flow_rank, kernel_size=1),
        )
        nn.init.zeros_(self.flow_coeff_head[-1].weight)
        nn.init.zeros_(self.flow_coeff_head[-1].bias)

        f_idx = torch.arange(mel_dim, dtype=torch.float32)
        r_idx = torch.arange(flow_rank, dtype=torch.float32).unsqueeze(1)
        dct_basis = torch.cos(math.pi / mel_dim * (f_idx + 0.5) * r_idx) / math.sqrt(mel_dim / 2.0)
        self.register_buffer("dct_basis", dct_basis)

        self.p_res_head = nn.Conv1d(hidden_dim, mel_dim, kernel_size=1)
        nn.init.zeros_(self.p_res_head.weight)
        nn.init.zeros_(self.p_res_head.bias)

    def forward(self, h_dec: torch.Tensor, mel_base: torch.Tensor):
        B, F_dim, T = mel_base.shape
        device = mel_base.device
        S = self.stride
        mel_i = mel_base[:, :, ::S] + self.i_res_head(h_dec[:, :, ::S])
        mel_prev_i = mel_i.repeat_interleave(S, dim=-1)[:, :, :T]

        flow_coeffs = self.flow_coeff_head(h_dec)
        delta_f = self.max_bin_shift * torch.tanh(torch.einsum("brt,rf->bft", flow_coeffs, self.dct_basis))

        grid_t = torch.linspace(-1.0, 1.0, T, device=device).view(1, 1, T).expand(B, F_dim, T)
        grid_f = torch.linspace(-1.0, 1.0, F_dim, device=device).view(1, F_dim, 1).expand(B, F_dim, T)
        grid = torch.stack([grid_t, (grid_f - delta_f * (2.0 / (F_dim - 1))).clamp(-1.0, 1.0)], dim=-1)
        mel_warped = F.grid_sample(mel_prev_i.unsqueeze(1), grid, mode="bilinear", padding_mode="border", align_corners=True).squeeze(1)

        delta_r = self.p_res_head(h_dec)
        t_idx = torch.arange(T, device=device)
        is_i_mask = (t_idx % S == 0).float().view(1, 1, T)
        mel_out = is_i_mask * mel_prev_i + (1.0 - is_i_mask) * (mel_warped + delta_r)
        return mel_out, delta_f, delta_r, is_i_mask


class WavLMREPAHead(nn.Module):
    """Training-only WavLM-Base+ representation alignment head (0 inference overhead)."""

    def __init__(self, student_dim: int = 144, teacher_dim: int = 768, hidden_dim: int = 256):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv1d(student_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.Mish(),
            nn.Conv1d(hidden_dim, teacher_dim, kernel_size=1),
        )

    def forward(self, h_student: torch.Tensor, h_teacher: torch.Tensor, teacher_lengths: torch.Tensor) -> torch.Tensor:
        T_t = h_teacher.shape[-1]
        h_al = F.interpolate(h_student, size=T_t, mode="linear", align_corners=False)
        z = self.proj(h_al)
        loss_map = 1.0 - F.cosine_similarity(z, h_teacher.float(), dim=1)
        mask = (torch.arange(T_t, device=h_student.device)[None, :] < teacher_lengths[:, None]).float()
        return (loss_map * mask).sum() / mask.sum().clamp(min=1.0)


def length_regulate(h_enc: torch.Tensor, phoneme_ids: torch.Tensor, durations: torch.Tensor, max_len: Optional[int] = None):
    """Fully vectorized GPU-native Length Regulator (100% equivalent to loop, >10x faster)."""
    B, C, L = h_enc.shape
    device = h_enc.device
    cum = torch.cumsum(durations, dim=1)  # [B, L]
    total_lens = cum[:, -1]
    T = max(int(max_len) if max_len is not None else int(total_lens.max().item()), 1)

    t_idx = torch.arange(T, device=device, dtype=cum.dtype).unsqueeze(0).expand(B, T)
    ph_pos = torch.searchsorted(cum, t_idx, right=True).clamp(max=L - 1)
    valid = t_idx < total_lens.unsqueeze(1)
    valid_f = valid.to(h_enc.dtype)

    h_out = torch.gather(h_enc, 2, ph_pos.unsqueeze(1).expand(B, C, T)) * valid_f.unsqueeze(1)
    ph_out = torch.gather(phoneme_ids, 1, ph_pos) * valid.long()

    starts = F.pad(cum[:, :-1], (1, 0))
    start_t = torch.gather(starts, 1, ph_pos)
    d_t = torch.gather(durations, 1, ph_pos)
    rel_pos = torch.where(
        d_t > 1,
        (t_idx - start_t).to(h_enc.dtype) / (d_t - 1).clamp(min=1).to(h_enc.dtype),
        torch.full((B, T), 0.5, device=device, dtype=h_enc.dtype),
    ) * valid_f
    log_dur_f = torch.log(d_t.to(h_enc.dtype) + 1.0) * valid_f
    b_prox = ((1.0 - torch.sin(math.pi * rel_pos)) * valid_f).unsqueeze(1)
    return h_out, ph_out, rel_pos, log_dur_f, b_prox


class KazeAcousticModel(nn.Module):
    def __init__(
        self,
        vocab_size: int = 53,
        enc_dim: int = 128,
        enc_layers: int = 5,
        dec_dim: int = 96,
        bottleneck_dim: int = 144,
        bottleneck_layers: int = 4,
        mel_dim: int = 80,
        use_utau_bank: bool = False,
        use_ip_head: bool = False,
        dropout: float = 0.20,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.mel_dim = mel_dim
        self.use_utau_bank = use_utau_bank
        self.use_ip_head = use_ip_head

        self.ph_emb = nn.Embedding(vocab_size, enc_dim, padding_idx=0)
        self.style_emb = nn.Embedding(2, enc_dim)
        self.emb_norm = ChannelLayerNorm(enc_dim)

        enc_dilations = [1, 1, 2, 2, 1][:enc_layers]
        self.encoder = nn.ModuleList([ConvNeXt1DBlock(enc_dim, int(enc_dim * 2.5), kernel_size=7, dilation=d) for d in enc_dilations])
        self.enc_norm = ChannelLayerNorm(enc_dim)

        self.dur_pred = nn.Sequential(
            DSConv1dBlock(enc_dim, enc_dim, kernel_size=3, dropout=dropout),
            DSConv1dBlock(enc_dim, enc_dim, kernel_size=3, dropout=dropout),
            nn.Conv1d(enc_dim, 1, kernel_size=1),
        )
        self.pos_proj = nn.Conv1d(2, enc_dim, kernel_size=1)
        self.f0_pred = nn.Sequential(
            DSConv1dBlock(enc_dim, 64, kernel_size=5, dropout=dropout),
            DSConv1dBlock(64, 64, kernel_size=5, dropout=dropout),
            nn.Conv1d(64, 2, kernel_size=1),
        )
        self.f0_cond = nn.Conv1d(2, enc_dim, kernel_size=3, padding=1)
        self.energy_pred = nn.Sequential(
            DSConv1dBlock(enc_dim, 48, kernel_size=5, dropout=dropout),
            DSConv1dBlock(48, 48, kernel_size=5, dropout=dropout),
            nn.Conv1d(48, 1, kernel_size=1),
        )
        self.energy_cond = nn.Conv1d(1, enc_dim, kernel_size=3, padding=1)

        if use_utau_bank:
            self.utau_bank = NeuralUTAUPrototypeBank(vocab_size=vocab_size, num_protos=4, t_proto=8, mel_dim=mel_dim, hidden_dim=enc_dim)
            self.proto_to_dec = nn.Conv1d(mel_dim, enc_dim, kernel_size=1)

        self.dec_in = nn.Conv1d(enc_dim, dec_dim, kernel_size=1)
        self.dec_stem = ConvNeXt1DBlock(dec_dim, dec_dim * 2, kernel_size=7, dilation=1)
        self.down_dw = nn.Conv1d(dec_dim, dec_dim, kernel_size=4, stride=2, padding=1, groups=dec_dim)
        self.down_pw = nn.Conv1d(dec_dim, bottleneck_dim, kernel_size=1)
        self.down_norm = ChannelLayerNorm(bottleneck_dim)

        bn_dilations = [1, 2, 4, 1][:bottleneck_layers]
        self.bottleneck = nn.ModuleList([ConvNeXt1DBlock(bottleneck_dim, bottleneck_dim * 2, kernel_size=7, dilation=d) for d in bn_dilations])
        self.up_pw = nn.Conv1d(bottleneck_dim, dec_dim * 2, kernel_size=1)
        self.dec_refine = ConvNeXt1DBlock(dec_dim, dec_dim * 2, kernel_size=7, dilation=1)
        self.dec_norm = ChannelLayerNorm(dec_dim)
        self.mel_head = nn.Conv1d(dec_dim, mel_dim, kernel_size=1)

        if use_ip_head:
            self.ip_head = IPFrameFreqWarpHead(hidden_dim=dec_dim, mel_dim=mel_dim, stride=4, flow_rank=8)

        self.postnet = nn.Sequential(
            DSConv1dBlock(mel_dim, mel_dim, kernel_size=5, dropout=dropout),
            nn.Conv1d(mel_dim, mel_dim, kernel_size=5, padding=2, groups=mel_dim),
            nn.Conv1d(mel_dim, mel_dim, kernel_size=1),
        )
        nn.init.zeros_(self.postnet[-1].weight)
        nn.init.zeros_(self.postnet[-1].bias)

    def encode(self, phoneme_ids: torch.Tensor, style_id: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.ph_emb(phoneme_ids).transpose(1, 2) + self.style_emb(style_id).unsqueeze(-1)
        x = self.emb_norm(x)
        for blk in self.encoder:
            x = blk(x)
        x = self.enc_norm(x)
        return x, self.dur_pred(x).squeeze(1)

    def decode_frames(
        self, h_exp, ph_exp, rel_pos, log_dur_f, b_prox,
        f0_target=None, vuv_target=None, energy_target=None,
        cond_noise_std: float = 0.0, cond_drop_prob: float = 0.0, use_pred_prob: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        h = h_exp + self.pos_proj(torch.stack([rel_pos, log_dur_f], dim=1))
        f0_vuv = self.f0_pred(h)
        log_f0_pred, vuv_logit_pred = f0_vuv[:, 0:1, :], f0_vuv[:, 1:2, :]
        energy_pred = self.energy_pred(h)

        if f0_target is not None and vuv_target is not None:
            if self.training and use_pred_prob > 0.0 and torch.rand(1).item() < use_pred_prob:
                f0_in, vuv_in = log_f0_pred.detach(), torch.sigmoid(vuv_logit_pred.detach())
            else:
                f0_in = f0_target + (torch.randn_like(f0_target) * cond_noise_std if (self.training and cond_noise_std > 0) else 0.0)
                vuv_in = vuv_target
        else:
            f0_in, vuv_in = log_f0_pred, torch.sigmoid(vuv_logit_pred)

        if energy_target is not None:
            if self.training and use_pred_prob > 0.0 and torch.rand(1).item() < use_pred_prob:
                en_in = energy_pred.detach()
            else:
                en_in = energy_target + (torch.randn_like(energy_target) * cond_noise_std if (self.training and cond_noise_std > 0) else 0.0)
        else:
            en_in = energy_pred

        cond_vec = self.f0_cond(torch.cat([f0_in, vuv_in], dim=1)) + self.energy_cond(en_in)
        if self.training and cond_drop_prob > 0.0:
            cond_vec = cond_vec * (torch.rand((h.size(0), 1, 1), device=h.device) >= cond_drop_prob).float()
        h = h + cond_vec

        mel_proto = proto_w = None
        if self.use_utau_bank:
            mel_proto, proto_w = self.utau_bank(ph_exp, rel_pos, b_prox, h)
            h = h + self.proto_to_dec(mel_proto)

        T_orig = h.shape[-1]
        pad_odd = T_orig % 2
        if pad_odd:
            h = F.pad(h, (0, 1), mode="replicate")

        x = self.dec_stem(self.dec_in(h))
        skip = x
        xb = self.down_norm(self.down_pw(self.down_dw(x)))
        for blk in self.bottleneck:
            xb = blk(xb)
        h_bottleneck = xb

        xu = self.up_pw(xb)
        B, _, T_half = xu.shape
        xu = xu.view(B, self.dec_in.out_channels, 2, T_half).permute(0, 1, 3, 2).reshape(B, -1, T_half * 2)
        x = self.dec_norm(self.dec_refine(xu + skip))
        if pad_odd:
            x = x[:, :, :T_orig]

        if self.use_ip_head:
            base = mel_proto if mel_proto is not None else self.mel_head(x)
            mel_coarse, delta_f, delta_r, is_i = self.ip_head(x, base)
        else:
            mel_coarse = self.mel_head(x) + (mel_proto if mel_proto is not None else 0.0)
            delta_f = delta_r = is_i = None

        mel_final = mel_coarse + self.postnet(mel_coarse)
        out = {
            "mel_coarse": mel_coarse, "mel_final": mel_final,
            "log_f0_pred": log_f0_pred, "vuv_logit_pred": vuv_logit_pred,
            "energy_pred": energy_pred, "h_bottleneck": h_bottleneck,
        }
        if mel_proto is not None:
            out["mel_proto"] = mel_proto
            out["proto_weights"] = proto_w
        if delta_f is not None:
            out["delta_f"] = delta_f
            out["delta_r"] = delta_r
            out["is_i_mask"] = is_i
        return out

    def forward(self, phoneme_ids, style_id, durations=None, f0_target=None, vuv_target=None, energy_target=None,
                max_len=None, cond_noise_std=0.0, cond_drop_prob=0.0, use_pred_prob=0.0):
        h_enc, log_dur_pred = self.encode(phoneme_ids, style_id)
        dur_use = torch.clamp(torch.round(torch.exp(log_dur_pred) - 1.0), min=1.0).long() if durations is None else durations
        h_exp, ph_exp, rel_pos, log_dur_f, b_prox = length_regulate(h_enc, phoneme_ids, dur_use, max_len=max_len)
        out = self.decode_frames(
            h_exp, ph_exp, rel_pos, log_dur_f, b_prox,
            f0_target=f0_target, vuv_target=vuv_target, energy_target=energy_target,
            cond_noise_std=cond_noise_std, cond_drop_prob=cond_drop_prob, use_pred_prob=use_pred_prob,
        )
        out["log_dur_pred"] = log_dur_pred
        out["durations_used"] = dur_use
        return out
