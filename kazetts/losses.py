"""Loss functions for LiteSF-FreeV Vocoder and NanoConv-JA-1M Acoustic Model."""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiResSTFTLoss(nn.Module):
    """Multi-resolution STFT loss (Spectral Convergence + Log-Magnitude L1)."""

    def __init__(
        self,
        fft_sizes: Tuple[int, ...] = (256, 512, 1024, 2048),
        hop_sizes: Tuple[int, ...] = (64, 128, 256, 512),
        win_lengths: Tuple[int, ...] = (256, 512, 1024, 2048),
    ):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths
        for i, w in enumerate(win_lengths):
            self.register_buffer(f"win_{i}", torch.hann_window(w), persistent=False)

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # y_hat, y: [B, T] or [B, 1, T]
        if y_hat.dim() == 3:
            y_hat = y_hat.squeeze(1)
        if y.dim() == 3:
            y = y.squeeze(1)

        total = 0.0
        for i, (n_fft, hop, win_len) in enumerate(zip(self.fft_sizes, self.hop_sizes, self.win_lengths)):
            win = getattr(self, f"win_{i}").to(y.device)
            s_hat = torch.stft(y_hat, n_fft=n_fft, hop_length=hop, win_length=win_len, window=win, return_complex=True)
            s_gt = torch.stft(y, n_fft=n_fft, hop_length=hop, win_length=win_len, window=win, return_complex=True)
            mag_hat = torch.abs(s_hat).clamp(min=1e-5)
            mag_gt = torch.abs(s_gt).clamp(min=1e-5)
            sc = torch.norm(mag_gt - mag_hat, p="fro") / (torch.norm(mag_gt, p="fro") + 1e-6)
            log_mag = F.l1_loss(torch.log(mag_hat), torch.log(mag_gt))
            total = total + sc + log_mag
        return total / float(len(self.fft_sizes))


def vuv_weighted_anti_wrapping_phase_loss(
    spec_re_gt: torch.Tensor,
    spec_im_gt: torch.Tensor,
    spec_re_hat: torch.Tensor,
    spec_im_hat: torch.Tensor,
    vuv: torch.Tensor,  # [B, 1, T] in [0, 1]
) -> torch.Tensor:
    """
    VUV + amplitude weighted Anti-Wrapping Phase Loss (IP + GD + IAF).
    Down-weights unvoiced sibilants/fricatives to prevent metallic sibilant whistle.
    """
    phi_gt = torch.atan2(spec_im_gt, spec_re_gt + 1e-8)
    phi_hat = torch.atan2(spec_im_hat, spec_re_hat + 1e-8)

    def aw(diff: torch.Tensor) -> torch.Tensor:
        return torch.abs(diff - 2.0 * math.pi * torch.round(diff / (2.0 * math.pi)))

    amp_gt = torch.sqrt(spec_re_gt * spec_re_gt + spec_im_gt * spec_im_gt + 1e-8)
    w_amp = (amp_gt / (amp_gt.amax(dim=(1, 2), keepdim=True) + 1e-6)).clamp(min=0.05)
    # Unvoiced frames get 0.08x weight so random fricative phase is not forced to align
    w_vuv = 0.08 + 0.92 * vuv
    w = w_amp * w_vuv

    l_ip = (aw(phi_gt - phi_hat) * w).mean()
    l_gd = (aw((phi_gt[:, 1:, :] - phi_gt[:, :-1, :]) - (phi_hat[:, 1:, :] - phi_hat[:, :-1, :])) * w[:, 1:, :]).mean()
    l_iaf = (aw((phi_gt[:, :, 1:] - phi_gt[:, :, :-1]) - (phi_hat[:, :, 1:] - phi_hat[:, :, :-1])) * w[:, :, 1:]).mean()
    return l_ip + l_gd + l_iaf


def hinge_discriminator_loss(d_real: List[torch.Tensor], d_fake: List[torch.Tensor]) -> torch.Tensor:
    loss = 0.0
    for dr, df in zip(d_real, d_fake):
        loss = loss + torch.mean(F.relu(1.0 - dr)) + torch.mean(F.relu(1.0 + df))
    return loss / float(len(d_real))


def hinge_generator_loss(d_fake: List[torch.Tensor]) -> torch.Tensor:
    loss = 0.0
    for df in d_fake:
        loss = loss - torch.mean(df)
    return loss / float(len(d_fake))


def feature_matching_loss(fmap_r: List[List[torch.Tensor]], fmap_g: List[List[torch.Tensor]]) -> torch.Tensor:
    loss = 0.0
    count = 0
    for dr, dg in zip(fmap_r, fmap_g):
        for r, g in zip(dr, dg):
            loss = loss + F.l1_loss(g, r.detach())
            count += 1
    return loss / float(max(count, 1))


def compute_acoustic_loss(
    out: Dict[str, torch.Tensor],
    mel_gt: torch.Tensor,         # [B, 80, T]
    dur_gt: torch.Tensor,         # [B, T_p]
    f0_gt_norm: torch.Tensor,     # [B, 1, T]
    vuv_gt: torch.Tensor,         # [B, 1, T]
    energy_gt_norm: torch.Tensor, # [B, 1, T]
    frame_mask: torch.Tensor,     # [B, 1, T]
    ph_mask: torch.Tensor,        # [B, T_p]
) -> Tuple[torch.Tensor, Dict[str, float]]:
    f_denom = (frame_mask.sum() * mel_gt.size(1)).clamp(min=1.0)
    l_mel_coarse = ((out["mel_coarse"] - mel_gt).abs() * frame_mask).sum() / f_denom
    l_mel_final = ((out["mel_final"] - mel_gt).abs() * frame_mask).sum() / f_denom

    # Temporal delta Mel L1 to combat over-smoothing
    dt_pred = out["mel_final"][:, :, 1:] - out["mel_final"][:, :, :-1]
    dt_gt = mel_gt[:, :, 1:] - mel_gt[:, :, :-1]
    m_t = frame_mask[:, :, 1:] * frame_mask[:, :, :-1]
    l_delta_mel = ((dt_pred - dt_gt).abs() * m_t).sum() / (m_t.sum() * mel_gt.size(1)).clamp(min=1.0)

    # Frequency gradient Mel L1 (sharpens formants)
    df_pred = out["mel_final"][:, 1:, :] - out["mel_final"][:, :-1, :]
    df_gt = mel_gt[:, 1:, :] - mel_gt[:, :-1, :]
    l_grad_f = ((df_pred - df_gt).abs() * frame_mask).sum() / (frame_mask.sum() * (mel_gt.size(1) - 1)).clamp(min=1.0)

    # Duration Huber loss on log(d + 1)
    log_dur_gt = torch.log1p(dur_gt.float())
    l_dur = (F.huber_loss(out["log_dur_pred"], log_dur_gt, delta=0.5, reduction="none") * ph_mask).sum() / ph_mask.sum().clamp(min=1.0)

    # Voiced-only LogF0 + delta LogF0 loss
    v_mask = frame_mask * vuv_gt
    v_denom = v_mask.sum().clamp(min=1.0)
    l_f0 = ((out["log_f0_pred"] - f0_gt_norm).abs() * v_mask).sum() / v_denom
    df0_pred = out["log_f0_pred"][:, :, 1:] - out["log_f0_pred"][:, :, :-1]
    df0_gt = f0_gt_norm[:, :, 1:] - f0_gt_norm[:, :, :-1]
    vm_t = v_mask[:, :, 1:] * v_mask[:, :, :-1]
    l_delta_f0 = ((df0_pred - df0_gt).abs() * vm_t).sum() / vm_t.sum().clamp(min=1.0)

    # VUV BCE + Energy L1
    l_vuv = (F.binary_cross_entropy_with_logits(out["vuv_logit"], vuv_gt, reduction="none") * frame_mask).sum() / frame_mask.sum().clamp(min=1.0)
    l_en = ((out["energy_pred"] - energy_gt_norm).abs() * frame_mask).sum() / frame_mask.sum().clamp(min=1.0)

    total = (
        1.0 * l_mel_coarse
        + 1.5 * l_mel_final
        + 0.5 * l_delta_mel
        + 0.3 * l_grad_f
        + 1.0 * l_dur
        + 1.0 * l_f0
        + 0.5 * l_delta_f0
        + 0.5 * l_vuv
        + 0.5 * l_en
    )
    metrics = {
        "mel_c": float(l_mel_coarse.item()),
        "mel_f": float(l_mel_final.item()),
        "dur": float(l_dur.item()),
        "f0": float(l_f0.item()),
        "vuv": float(l_vuv.item()),
        "en": float(l_en.item()),
    }
    return total, metrics
