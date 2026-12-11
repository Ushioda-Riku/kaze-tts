"""Composite Anti-Flattening Prosody & F0 Loss Functions for KazeTTS (Loops 22-29).

Zero inference overhead; combines:
  1. Voiced-weighted Huber loss on continuous interpolated log-F0
  2. Masked 1st-derivative (Delta-F0) and 2nd-derivative (Delta2-F0) L1 losses (Sobolev H1/H2)
  3. Voiced Concordance Correlation Coefficient (CCC) loss to prevent mean collapse
  4. Boundary-weighted BCE + Soft-Dice V/UV loss for crisp V/UV F1
  5. Fixed 4-scale Ricker CWT filterbank loss (mora, accent phrase, phrase, utterance)
  6. SCNet-style Magnitude-Aware Anti-Wrapping Phase Loss for Joint-GAN vocoder tuning
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleRickerCWTLoss(nn.Module):
    """Training-only differentiable 4-scale Ricker (Mexican Hat) CWT loss for log-F0."""

    def __init__(self, scales: Tuple[float, ...] = (4.0, 10.0, 24.0, 48.0), weights: Tuple[float, ...] = (0.6, 1.2, 1.2, 1.0)):
        super().__init__()
        self.scales = scales
        self.weights = weights
        for i, s in enumerate(scales):
            half = int(math.ceil(3.0 * s))
            t = torch.arange(-half, half + 1, dtype=torch.float32) / float(s)
            psi = (1.0 - t * t) * torch.exp(-0.5 * t * t)
            psi = psi - psi.mean()
            psi = psi / (psi.abs().sum() + 1e-8)
            self.register_buffer(f"kern_{i}", psi.view(1, 1, -1), persistent=False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, voiced_mask: torch.Tensor) -> torch.Tensor:
        # pred, target, voiced_mask: [B, 1, T]
        denom = voiced_mask.sum().clamp(min=1.0)
        total = pred.new_tensor(0.0)
        w_sum = 0.0
        for i, w in enumerate(self.weights):
            k = getattr(self, f"kern_{i}").to(pred.device, pred.dtype)
            pad = k.shape[-1] // 2
            p_c = F.conv1d(F.pad(pred, (pad, pad), mode="replicate"), k)
            t_c = F.conv1d(F.pad(target, (pad, pad), mode="replicate"), k)
            total = total + float(w) * ((p_c - t_c).abs() * voiced_mask).sum() / denom
            w_sum += float(w)
        return total / max(w_sum, 1e-6)


def voiced_ccc_loss(pred: torch.Tensor, target: torch.Tensor, voiced_mask: torch.Tensor) -> torch.Tensor:
    """Utterance-averaged Concordance Correlation Coefficient (CCC) loss over voiced frames."""
    B = pred.size(0)
    losses = []
    for b in range(B):
        m = voiced_mask[b, 0] > 0.5
        if int(m.sum().item()) < 8:
            continue
        x = pred[b, 0][m]
        y = target[b, 0][m]
        mx = x.mean()
        my = y.mean()
        vx = ((x - mx) ** 2).mean()
        vy = ((y - my) ** 2).mean()
        cov = ((x - mx) * (y - my)).mean()
        ccc = (2.0 * cov) / (vx + vy + (mx - my) ** 2 + 1e-5)
        losses.append(1.0 - ccc)
    if not losses:
        return pred.new_tensor(0.0)
    return torch.stack(losses).mean()


def boundary_bce_dice_vuv_loss(vuv_logit: torch.Tensor, vuv_gt: torch.Tensor, frame_mask: torch.Tensor, edge_weight: float = 2.0) -> torch.Tensor:
    """Boundary-weighted BCE + Soft-Dice loss directly optimizing V/UV F1."""
    # Detect V/UV transition edges
    diff_l = F.pad((vuv_gt[:, :, 1:] - vuv_gt[:, :, :-1]).abs(), (1, 0))
    diff_r = F.pad((vuv_gt[:, :, 1:] - vuv_gt[:, :, :-1]).abs(), (0, 1))
    edge = ((diff_l + diff_r) > 0.5).to(vuv_gt.dtype)
    w = (1.0 + edge_weight * edge) * frame_mask

    bce = F.binary_cross_entropy_with_logits(vuv_logit, vuv_gt, reduction="none")
    l_bce = (bce * w).sum() / w.sum().clamp(min=1.0)

    prob = torch.sigmoid(vuv_logit) * frame_mask
    gt = vuv_gt * frame_mask
    inter = (prob * gt).sum()
    l_dice = 1.0 - (2.0 * inter + 1e-4) / (prob.sum() + gt.sum() + 1e-4)
    return 0.5 * l_bce + 0.5 * l_dice


def compute_prosody_acoustic_loss(
    out: Dict[str, torch.Tensor],
    mel_gt: torch.Tensor,          # [B, 80, T]
    dur_gt: torch.Tensor,          # [B, T_p]
    f0_cont_gt: torch.Tensor,      # [B, 1, T] continuous interpolated normalized log-F0
    vuv_gt: torch.Tensor,          # [B, 1, T]
    energy_gt: torch.Tensor,       # [B, 1, T]
    frame_mask: torch.Tensor,      # [B, 1, T]
    ac_mask: torch.Tensor,         # [B, T_p] (1 for real phonemes, 0 for zero-dur symbols/pad)
    use_delta2: bool = True,
    ccc_weight: float = 0.0,
    cwt_loss_fn: MultiScaleRickerCWTLoss | None = None,
    cwt_weight: float = 0.0,
    use_dice_vuv: bool = True,
    res_reg_weight: float = 0.0,
    mel_weight: float = 1.0,
    dur_weight: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    f_denom = (frame_mask.sum() * mel_gt.size(1)).clamp(min=1.0)
    l_mel_c = ((out["mel_coarse"] - mel_gt).abs() * frame_mask).sum() / f_denom
    l_mel_f = ((out["mel_final"] - mel_gt).abs() * frame_mask).sum() / f_denom

    dt_pred = out["mel_final"][:, :, 1:] - out["mel_final"][:, :, :-1]
    dt_gt = mel_gt[:, :, 1:] - mel_gt[:, :, :-1]
    m_t = frame_mask[:, :, 1:] * frame_mask[:, :, :-1]
    l_dmel = ((dt_pred - dt_gt).abs() * m_t).sum() / (m_t.sum() * mel_gt.size(1)).clamp(min=1.0)

    df_pred = out["mel_final"][:, 1:, :] - out["mel_final"][:, :-1, :]
    df_gt = mel_gt[:, 1:, :] - mel_gt[:, :-1, :]
    l_fmel = ((df_pred - df_gt).abs() * frame_mask).sum() / (frame_mask.sum() * (mel_gt.size(1) - 1)).clamp(min=1.0)

    log_dur_gt = torch.log1p(dur_gt.float())
    l_dur = (F.huber_loss(out["log_dur_pred"], log_dur_gt, delta=0.5, reduction="none") * ac_mask).sum() / ac_mask.sum().clamp(min=1.0)

    # Continuous log-F0 voiced-weighted Huber loss (voiced=1.0, unvoiced=0.12)
    f0_pred = out["log_f0_pred"]
    w_f0 = (vuv_gt + 0.12 * (1.0 - vuv_gt)) * frame_mask
    l_f0_val = (F.huber_loss(f0_pred, f0_cont_gt, delta=0.4, reduction="none") * w_f0).sum() / w_f0.sum().clamp(min=1.0)

    # 1st derivative (velocity) Delta-F0 L1 loss
    v_mask = frame_mask * vuv_gt
    df0_p = f0_pred[:, :, 1:] - f0_pred[:, :, :-1]
    df0_g = f0_cont_gt[:, :, 1:] - f0_cont_gt[:, :, :-1]
    w_d1 = (v_mask[:, :, 1:] * v_mask[:, :, :-1] + 0.15 * (1.0 - v_mask[:, :, 1:] * v_mask[:, :, :-1])) * m_t
    l_df0 = ((df0_p - df0_g).abs() * w_d1).sum() / w_d1.sum().clamp(min=1.0)

    # 2nd derivative (curvature / acceleration) Delta2-F0 L1 loss
    if use_delta2 and f0_pred.size(-1) >= 3:
        d2p = f0_pred[:, :, 2:] - 2.0 * f0_pred[:, :, 1:-1] + f0_pred[:, :, :-2]
        d2g = f0_cont_gt[:, :, 2:] - 2.0 * f0_cont_gt[:, :, 1:-1] + f0_cont_gt[:, :, :-2]
        m2 = frame_mask[:, :, 2:] * frame_mask[:, :, 1:-1] * frame_mask[:, :, :-2]
        v2 = v_mask[:, :, 2:] * v_mask[:, :, 1:-1] * v_mask[:, :, :-2]
        w_d2 = (v2 + 0.10 * (1.0 - v2)) * m2
        l_d2f0 = ((d2p - d2g).abs() * w_d2).sum() / w_d2.sum().clamp(min=1.0)
    else:
        l_d2f0 = f0_pred.new_tensor(0.0)

    # Voiced CCC loss
    l_ccc = voiced_ccc_loss(f0_pred, f0_cont_gt, v_mask) if ccc_weight > 0.0 else f0_pred.new_tensor(0.0)

    # Multi-scale Ricker CWT loss
    l_cwt = cwt_loss_fn(f0_pred, f0_cont_gt, v_mask) if (cwt_loss_fn is not None and cwt_weight > 0.0) else f0_pred.new_tensor(0.0)

    # V/UV loss
    if use_dice_vuv:
        l_vuv = boundary_bce_dice_vuv_loss(out["vuv_logit"], vuv_gt, frame_mask)
    else:
        l_vuv = (F.binary_cross_entropy_with_logits(out["vuv_logit"], vuv_gt, reduction="none") * frame_mask).sum() / frame_mask.sum().clamp(min=1.0)

    # Energy L1
    l_en = ((out["energy_pred"] - energy_gt).abs() * frame_mask).sum() / frame_mask.sum().clamp(min=1.0)

    # Optional residual L2 regularization (for Fujisaki prior mode)
    l_res = f0_pred.new_tensor(0.0)
    if res_reg_weight > 0.0 and "delta_log_f0" in out:
        l_res = ((out["delta_log_f0"] ** 2) * frame_mask).sum() / frame_mask.sum().clamp(min=1.0)

    total = (
        mel_weight * (1.0 * l_mel_c + 1.5 * l_mel_f + 0.5 * l_dmel + 0.3 * l_fmel)
        + dur_weight * l_dur
        + 1.5 * l_f0_val
        + 1.0 * l_df0
        + (0.5 * l_d2f0 if use_delta2 else 0.0)
        + ccc_weight * l_ccc
        + cwt_weight * l_cwt
        + 0.8 * l_vuv
        + 0.5 * l_en
        + res_reg_weight * l_res
    )
    metrics = {
        "mel_f": float(l_mel_f.item()),
        "dur": float(l_dur.item()),
        "f0": float(l_f0_val.item()),
        "df0": float(l_df0.item()),
        "d2f0": float(l_d2f0.item()),
        "ccc": float(l_ccc.item()),
        "cwt": float(l_cwt.item()),
        "vuv": float(l_vuv.item()),
    }
    return total, metrics


def magnitude_aware_anti_wrapping_phase_loss(
    spec_re_gt: torch.Tensor,
    spec_im_gt: torch.Tensor,
    spec_re_hat: torch.Tensor,
    spec_im_hat: torch.Tensor,
    vuv: torch.Tensor,
) -> torch.Tensor:
    """SCNet (ICLR 2026) Magnitude-Aware Anti-Wrapping Phase Loss (IP + GD + IAF).

    Weights harmonic peaks by normalized amplitude^0.75 * VUV so phase alignment
    concentrates strictly on F0 harmonics rather than noise floor bins.
    """
    phi_gt = torch.atan2(spec_im_gt, spec_re_gt + 1e-8)
    phi_hat = torch.atan2(spec_im_hat, spec_re_hat + 1e-8)

    def aw(diff: torch.Tensor) -> torch.Tensor:
        return torch.abs(diff - 2.0 * math.pi * torch.round(diff / (2.0 * math.pi)))

    amp_gt = torch.sqrt(spec_re_gt * spec_re_gt + spec_im_gt * spec_im_gt + 1e-8)
    amp_norm = (amp_gt / (amp_gt.amax(dim=(1, 2), keepdim=True) + 1e-6)).clamp(min=0.02)
    w_amp = amp_norm.pow(0.75)
    w_vuv = 0.05 + 0.95 * vuv
    w = w_amp * w_vuv
    w_sum = w.sum().clamp(min=1.0)

    l_ip = (aw(phi_gt - phi_hat) * w).sum() / w_sum
    l_gd = (aw((phi_gt[:, 1:, :] - phi_gt[:, :-1, :]) - (phi_hat[:, 1:, :] - phi_hat[:, :-1, :])) * w[:, 1:, :]).sum() / w[:, 1:, :].sum().clamp(min=1.0)
    l_iaf = (aw((phi_gt[:, :, 1:] - phi_gt[:, :, :-1]) - (phi_hat[:, :, 1:] - phi_hat[:, :, :-1])) * w[:, :, 1:]).sum() / w[:, :, 1:].sum().clamp(min=1.0)
    return l_ip + l_gd + l_iaf
