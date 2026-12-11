import os
"""KazeTTS Recursive Intonation & Prosody Loops (Loop 22 -> Loop 29 + ONNX Export) on GPGPU.

Runs strictly under ./work (zero writes to /tmp).
Evaluates every loop quantitatively on Held-out Val 42 (Log-F0 RMSE, Pearson r,
F0 Std Ratio, V/UV F1, Accent Nucleus Drop Accuracy, Mel L1, stratified Rec/Emo)
and inspects per-phoneme F0 contours on the 3 user demo phrases.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

WORK_DIR = Path(os.environ.get("KAZE_WORK_DIR", "."))
OUT_DIR = WORK_DIR / "loop22_31"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(WORK_DIR))

from kazetts.acoustic import NanoConvAcousticModel
from kazetts.acoustic_prosody import KazeProsodyAcousticModel
from kazetts.audio import HOP_LENGTH, N_FFT, N_MELS, SR, build_mel_basis, build_mel_pinv
from kazetts.g2p import VOCAB_SIZE, ids_to_phonemes
from kazetts.losses import (
    MultiResSTFTLoss,
    feature_matching_loss,
    hinge_discriminator_loss,
    hinge_generator_loss,
)
from kazetts.prosody import (
    PROSODY_FEAT_DIM,
    build_fujisaki_fir_kernel,
    compute_fujisaki_prior_np,
    interpolate_log_f0_np,
)
from kazetts.prosody_losses import (
    MultiScaleRickerCWTLoss,
    compute_prosody_acoustic_loss,
    magnitude_aware_anti_wrapping_phase_loss,
)
from kazetts.vocoder import SlimMultiPeriodDiscriminator, SlimMultiResolutionDiscriminator
from kazetts.vocoder_micro import KazeVocoderMicro
from gpgpu_train_loop13_micro_voc import DAC7ScaleMelLoss, read_wav_pcm16, write_wav_pcm16

PROSODY_IDS = {0, 2, 3, 4, 6, 7, 8}
DEMO_KEYS = [
    ("demo_01_tokyo", "東京特許許可局"),
    ("demo_02_sensei", "せんせいあのね"),
    ("demo_03_adabana", "徒花がさくね"),
]


def expand_prosody_np(pros: np.ndarray, dur: np.ndarray, T: int) -> np.ndarray:
    """Expand [16, L] phoneme prosody features to [16, T] frame features using integer durations."""
    out = np.zeros((pros.shape[0], T), dtype=np.float32)
    pos = 0
    for i, d in enumerate(dur):
        d = int(d)
        if d <= 0:
            continue
        end = min(pos + d, T)
        if end > pos:
            out[:, pos:end] = pros[:, i : i + 1]
        pos = end
        if pos >= T:
            break
    return out


def fit_fujisaki_params_train(train_items: List[dict]) -> Dict[str, Dict[str, float]]:
    """Closed-form OLS fit of Fujisaki prior parameters strictly on Train 382 voiced frames."""
    kernel = build_fujisaki_fir_kernel(beta=20.0, dt=0.01, kernel_len=21)
    K = len(kernel)
    lead = 3
    bpm_k = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32)

    result = {}
    for sub in ("all", "recitation", "emotion"):
        Xs, ys = [], []
        for it in train_items:
            if sub != "all" and it["subset"] != sub:
                continue
            pf = it["pros_frame"]  # [16, T]
            T = pf.shape[1]
            h_det = pf[7]
            h_sh = np.concatenate([h_det[lead:], np.repeat(h_det[-1:], lead)]) if T > lead else h_det
            h_sm = np.convolve(np.pad(h_sh, (K - 1, 0), mode="edge"), kernel, mode="valid")[:T]
            bpm_sm = np.convolve(np.pad(pf[15], (2, 2), mode="edge"), bpm_k, mode="valid")[:T]

            v = it["vuv"] > 0.5
            if int(v.sum()) < 5:
                continue
            X = np.stack([
                np.ones(T, dtype=np.float32),
                h_sm,
                -pf[11],  # -r_bg
                -pf[9],   # -r_utt
                -pf[12],  # -k_acc_norm
                bpm_sm,
            ], axis=1)[v]
            y = it["log_f0_raw"][v].astype(np.float32)
            Xs.append(X)
            ys.append(y)

        X_all = np.concatenate(Xs, axis=0).astype(np.float64)
        y_all = np.concatenate(ys, axis=0).astype(np.float64)
        # Ridge-stabilized OLS (tiny ridge 1e-3 for numerical stability)
        A = X_all.T @ X_all + 1e-3 * np.eye(X_all.shape[1])
        b = X_all.T @ y_all
        coef = np.linalg.solve(A, b)
        result[sub] = {
            "mu_b": float(coef[0]),
            "a_acc": float(np.clip(coef[1], 0.05, 0.45)),
            "lam_bg": float(np.clip(coef[2], 0.0, 0.35)),
            "lam_utt": float(np.clip(coef[3], 0.0, 0.35)),
            "lam_ds": float(np.clip(coef[4], 0.0, 0.30)),
            "lam_bpm": float(np.clip(coef[5], 0.0, 0.25)),
            "beta": 20.0,
            "dt": 0.01,
            "kernel_len": 21,
        }
    return result


def compute_utterance_prosody_stats(items: List[dict]) -> Dict[str, dict]:
    """Compute 6-dim utterance prosody vector u_res, z-scored strictly within each domain on train."""
    raw_by_sub = {"recitation": [], "emotion": []}
    for it in items:
        v = it["vuv"] > 0.5
        lf = it["log_f0_raw"][v] if int(v.sum()) >= 4 else np.array([4.91], dtype=np.float32)
        en = it["energy_raw"]
        T = len(it["vuv"])
        n_ph = max(1, int(it["ac_mask"].sum()))
        vec = np.array([
            float(np.mean(lf)),
            float(np.std(lf)),
            float(np.percentile(lf, 95) - np.percentile(lf, 5)),
            math.log(max(float(v.sum()), 1.0) / float(n_ph)),
            float(np.std(en)),
            float(np.mean(en[v]) - np.mean(en)) if int(v.sum()) >= 4 else 0.0,
        ], dtype=np.float32)
        it["u_res_raw"] = vec
        if it["split"] == "train":
            raw_by_sub[it["subset"]].append(vec)

    dom_stats = {}
    for sub, arrs in raw_by_sub.items():
        mat = np.stack(arrs, axis=0)
        dom_stats[sub] = {
            "mean": mat.mean(axis=0).tolist(),
            "std": np.maximum(mat.std(axis=0), 1e-4).tolist(),
        }
    for it in items:
        st = dom_stats[it["subset"]]
        mu = np.array(st["mean"], dtype=np.float32)
        sd = np.array(st["std"], dtype=np.float32)
        it["u_res"] = np.clip((it["u_res_raw"] - mu) / sd, -3.5, 3.5).astype(np.float32)
    return dom_stats


def load_all_data():
    pack = torch.load(WORK_DIR / "kaze_feat_pack.pt", map_location="cpu", weights_only=False)
    stats = pack["stats"]
    ctc_durs = json.loads((WORK_DIR / "ctc_alignments_424.json").read_text(encoding="utf-8"))
    pros_npz = np.load(WORK_DIR / "prosody_pack_424_ood30.npz")

    mel_mean = np.array(stats["mel_mean"], dtype=np.float32)[:, None]
    mel_std = np.array(stats["mel_std"], dtype=np.float32)[:, None]
    f0_mean, f0_std = float(stats["log_f0_mean"]), float(stats["log_f0_std"])
    en_mean, en_std = float(stats["energy_mean"]), float(stats["energy_std"])

    prepared = {"train": [], "val": []}
    for sp in ("train", "val"):
        for r in pack[sp]:
            uid = r["utt_id"]
            ph_all = r["phoneme_ids"].astype(np.int64)
            dur = np.array(ctc_durs[uid], dtype=np.int64)
            mel_norm = ((r["log_mel"].astype(np.float32) - mel_mean) / mel_std).astype(np.float32)
            T = mel_norm.shape[1]
            assert int(dur.sum()) == T, f"{uid}: {dur.sum()} != {T}"
            ac_mask = np.array([0.0 if int(p) in PROSODY_IDS else 1.0 for p in ph_all], dtype=np.float32)

            pros = pros_npz[f"pros_{uid}"].astype(np.float32)
            assert pros.shape[1] == len(ph_all), f"Prosody len mismatch {uid}: {pros.shape[1]} != {len(ph_all)}"
            pros_frame = expand_prosody_np(pros, dur, T)

            vuv = r["vuv"].astype(np.float32)[:T]
            log_f0_raw = r["log_f0"].astype(np.float32)[:T]
            log_f0_cont = interpolate_log_f0_np(log_f0_raw, vuv, fallback_mean=f0_mean)
            f0_cont_norm = ((log_f0_cont - f0_mean) / f0_std).astype(np.float32)
            en_raw = r["energy"].astype(np.float32)[:T]
            en_norm = ((en_raw - en_mean) / en_std).astype(np.float32)

            prepared[sp].append({
                "split": sp,
                "utt_id": uid,
                "subset": r["subset"],
                "style_id": 1 if r["subset"] == "recitation" else 2,
                "ph_ids": ph_all,
                "dur": dur,
                "ac_mask": ac_mask,
                "pros": pros,
                "pros_frame": pros_frame,
                "mel": mel_norm,
                "f0_hz": r["f0"].astype(np.float32)[:T],
                "log_f0_raw": log_f0_raw,
                "log_f0_cont": log_f0_cont,
                "f0_cont_norm": f0_cont_norm,
                "vuv": vuv,
                "energy_raw": en_raw,
                "en_norm": en_norm,
            })

    fujisaki_params = fit_fujisaki_params_train(prepared["train"])
    dom_stats = compute_utterance_prosody_stats(prepared["train"] + prepared["val"])

    # Compute deterministic Fujisaki prior curve for every utterance
    for sp in ("train", "val"):
        for it in prepared[sp]:
            p_sub = fujisaki_params[it["subset"]]
            y_prior = compute_fujisaki_prior_np(it["pros_frame"], p_sub, lead_frames=3)
            it["y_prior_raw"] = y_prior
            it["y_prior_norm"] = ((y_prior - f0_mean) / f0_std).astype(np.float32)
            # Also store recitation-prior for style-agnostic mode
            y_prior_all = compute_fujisaki_prior_np(it["pros_frame"], fujisaki_params["all"], lead_frames=3)
            it["y_prior_all_norm"] = ((y_prior_all - f0_mean) / f0_std).astype(np.float32)

    return prepared, stats, fujisaki_params, dom_stats, pros_npz


class ProsodyAcousticDataset(Dataset):
    def __init__(self, items: List[dict], balance_domains: bool = True):
        self.items = items
        if balance_domains:
            n_rec = sum(1 for it in items if it["subset"] == "recitation")
            n_emo = sum(1 for it in items if it["subset"] == "emotion")
            # 55% recitation / 45% emotion balance
            w_rec = 0.55 / max(n_rec, 1)
            w_emo = 0.45 / max(n_emo, 1)
            self.weights = [w_rec if it["subset"] == "recitation" else w_emo for it in items]
        else:
            self.weights = [1.0 for _ in items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def collate_prosody(batch: List[dict], use_style_prior: bool = True):
    B = len(batch)
    L_max = max(len(x["ph_ids"]) for x in batch)
    T_max = max(x["mel"].shape[1] for x in batch)

    ph_ids = torch.zeros((B, L_max), dtype=torch.long)
    durs = torch.zeros((B, L_max), dtype=torch.long)
    ac_mask = torch.zeros((B, L_max), dtype=torch.float32)
    pros = torch.zeros((B, PROSODY_FEAT_DIM, L_max), dtype=torch.float32)

    mels = torch.zeros((B, N_MELS, T_max), dtype=torch.float32)
    f0s = torch.zeros((B, 1, T_max), dtype=torch.float32)
    vuvs = torch.zeros((B, 1, T_max), dtype=torch.float32)
    ens = torch.zeros((B, 1, T_max), dtype=torch.float32)
    y_priors = torch.zeros((B, 1, T_max), dtype=torch.float32)
    f_mask = torch.zeros((B, 1, T_max), dtype=torch.float32)

    style_ids = torch.zeros((B,), dtype=torch.long)
    u_res = torch.zeros((B, 6), dtype=torch.float32)

    for b, it in enumerate(batch):
        L = len(it["ph_ids"])
        T = it["mel"].shape[1]
        ph_ids[b, :L] = torch.from_numpy(it["ph_ids"])
        durs[b, :L] = torch.from_numpy(it["dur"])
        ac_mask[b, :L] = torch.from_numpy(it["ac_mask"])
        pros[b, :, :L] = torch.from_numpy(it["pros"])

        mels[b, :, :T] = torch.from_numpy(it["mel"])
        f0s[b, 0, :T] = torch.from_numpy(it["f0_cont_norm"])
        vuvs[b, 0, :T] = torch.from_numpy(it["vuv"])
        ens[b, 0, :T] = torch.from_numpy(it["en_norm"])
        yp = it["y_prior_norm"] if use_style_prior else it["y_prior_all_norm"]
        y_priors[b, 0, :T] = torch.from_numpy(yp)
        f_mask[b, 0, :T] = 1.0

        style_ids[b] = it["style_id"]
        u_res[b] = torch.from_numpy(it["u_res"])

    return ph_ids, durs, ac_mask, pros, mels, f0s, vuvs, ens, y_priors, f_mask, style_ids, u_res


@torch.no_grad()
def evaluate_val42(
    model: nn.Module,
    val_items: List[dict],
    stats: dict,
    device: torch.device,
    is_baseline_nanoconv: bool = False,
    use_style_prior: bool = True,
    vuv_thresh: float = 0.5,
    cfg_w: float = 1.0,
) -> Dict[str, float]:
    """Comprehensive Val 42 intonation & acoustic evaluation (reference-free u_res=0)."""
    model.eval()
    f0_mean, f0_std = float(stats["log_f0_mean"]), float(stats["log_f0_std"])

    sq_errs_all, sq_errs_rec, sq_errs_emo = [], [], []
    corrs_all, corrs_rec, corrs_emo = [], [], []
    std_ratios = []
    mel_l1s = []
    tp = fp = fn = 0
    nuc_total = nuc_ok = 0

    for it in val_items:
        ph = torch.from_numpy(it["ph_ids"]).unsqueeze(0).to(device)
        dur = torch.from_numpy(it["dur"]).unsqueeze(0).to(device)
        T = it["mel"].shape[1]

        if is_baseline_nanoconv:
            out = model(ph, durations_gt=dur)
        else:
            pros = torch.from_numpy(it["pros"]).unsqueeze(0).to(device)
            yp = it["y_prior_norm"] if use_style_prior else it["y_prior_all_norm"]
            yp_t = torch.from_numpy(yp).view(1, 1, T).to(device)
            sid = torch.tensor([it["style_id"]], dtype=torch.long, device=device)
            out = model(ph, pros, durations_gt=dur, y_prior_norm=yp_t, style_id=sid, u_res=None)
            if cfg_w > 1.0 and getattr(model, "use_style_cond", False):
                sid0 = torch.zeros_like(sid)
                out0 = model(ph, pros, durations_gt=dur, y_prior_norm=yp_t, style_id=sid0, u_res=None)
                out["log_f0_pred"] = out0["log_f0_pred"] + cfg_w * (out["log_f0_pred"] - out0["log_f0_pred"])

        pred_lf0 = (out["log_f0_pred"][0, 0, :T].cpu().numpy() * f0_std) + f0_mean
        gt_lf0 = it["log_f0_raw"][:T]
        gt_vuv = it["vuv"][:T] > 0.5
        pred_vuv = out["vuv_prob"][0, 0, :T].cpu().numpy() > vuv_thresh

        mel_pred = out["mel_final"][0, :, :T].cpu().numpy()
        mel_l1s.append(float(np.mean(np.abs(mel_pred - it["mel"]))))

        tp += int(np.sum(pred_vuv & gt_vuv))
        fp += int(np.sum(pred_vuv & (~gt_vuv)))
        fn += int(np.sum((~pred_vuv) & gt_vuv))

        if int(gt_vuv.sum()) >= 6:
            p_v = pred_lf0[gt_vuv]
            g_v = gt_lf0[gt_vuv]
            rmse = float(np.sqrt(np.mean((p_v - g_v) ** 2)))
            sq_errs_all.append(rmse)
            if it["subset"] == "recitation":
                sq_errs_rec.append(rmse)
            else:
                sq_errs_emo.append(rmse)

            if np.std(p_v) > 1e-5 and np.std(g_v) > 1e-5:
                r = float(np.corrcoef(p_v, g_v)[0, 1])
                corrs_all.append(r)
                if it["subset"] == "recitation":
                    corrs_rec.append(r)
                else:
                    corrs_emo.append(r)
                std_ratios.append(float(np.std(p_v) / np.std(g_v)))

        # Per-nucleus Accent Drop Accuracy: compare each contiguous is_nuc segment vs immediately following is_post_nuc
        pf = it["pros_frame"]
        nuc_arr = pf[1] > 0.5
        post_arr = pf[2] > 0.5
        idx_t = 0
        while idx_t < T:
            if nuc_arr[idx_t]:
                s0 = idx_t
                while idx_t < T and nuc_arr[idx_t]:
                    idx_t += 1
                e0 = idx_t
                # Find immediately following post-nucleus segment within 15 frames
                s1 = idx_t
                while s1 < min(T, e0 + 15) and not post_arr[s1]:
                    s1 += 1
                e1 = s1
                while e1 < T and post_arr[e1]:
                    e1 += 1
                m0 = gt_vuv[s0:e0]
                m1 = gt_vuv[s1:e1]
                if int(m0.sum()) >= 2 and int(m1.sum()) >= 2:
                    nuc_total += 1
                    if float(np.mean(pred_lf0[s0:e0][m0]) - np.mean(pred_lf0[s1:e1][m1])) > 0.05:
                        nuc_ok += 1
            else:
                idx_t += 1

    vuv_f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
    return {
        "val_log_f0_rmse": round(float(np.mean(sq_errs_all)), 4),
        "val_log_f0_rmse_rec": round(float(np.mean(sq_errs_rec)), 4) if sq_errs_rec else 0.0,
        "val_log_f0_rmse_emo": round(float(np.mean(sq_errs_emo)), 4) if sq_errs_emo else 0.0,
        "val_f0_corr": round(float(np.mean(corrs_all)), 4),
        "val_f0_corr_rec": round(float(np.mean(corrs_rec)), 4) if corrs_rec else 0.0,
        "val_f0_corr_emo": round(float(np.mean(corrs_emo)), 4) if corrs_emo else 0.0,
        "val_f0_std_ratio": round(float(np.mean(std_ratios)), 4) if std_ratios else 0.0,
        "val_vuv_f1": round(float(vuv_f1), 4),
        "val_nuc_drop_acc": round(float(nuc_ok / max(nuc_total, 1)), 4),
        "val_mel_l1": round(float(np.mean(mel_l1s)), 4),
    }


@torch.no_grad()
def inspect_demo3_f0(
    model: nn.Module,
    pros_npz,
    stats: dict,
    fujisaki_params: dict,
    device: torch.device,
    is_baseline_nanoconv: bool = False,
    style_id_val: int = 1,
    tag: str = "",
) -> dict:
    """Autonomous duration + F0 curve diagnostic on the 3 user demo phrases."""
    model.eval()
    f0_mean, f0_std = float(stats["log_f0_mean"]), float(stats["log_f0_std"])
    p_sub = fujisaki_params["recitation"] if style_id_val == 1 else fujisaki_params["emotion"]
    out_info = {}
    print(f"  --- Demo 3 F0 Diagnostic [{tag}] ---", flush=True)
    for key, text in DEMO_KEYS:
        ids = pros_npz[f"ids_{key}"].astype(np.int64)
        pros = pros_npz[f"pros_{key}"].astype(np.float32)
        phs = ids_to_phonemes(ids.tolist())
        ph_t = torch.from_numpy(ids).unsqueeze(0).to(device)
        pros_t = torch.from_numpy(pros).unsqueeze(0).to(device)

        if is_baseline_nanoconv:
            out = model(ph_t)
            durs = torch.clamp(torch.round(torch.expm1(out["log_dur_pred"][0])), min=1).long()
            for i, pid in enumerate(ids):
                if int(pid) in PROSODY_IDS:
                    durs[i] = 0
            durs_np = durs.cpu().numpy()
        else:
            sid = torch.tensor([style_id_val], dtype=torch.long, device=device)
            svec = model.compute_style_vec(sid, None, 1, device)
            h_enc, log_dur = model.encode(ph_t, pros_feat=pros_t, style_vec=svec)
            durs = torch.clamp(torch.round(torch.expm1(log_dur[0])), min=1).long()
            for i, pid in enumerate(ids):
                if int(pid) in PROSODY_IDS:
                    durs[i] = 0
            durs_np = durs.cpu().numpy()
            T = max(1, int(durs_np.sum()))
            pf_frame = expand_prosody_np(pros, durs_np, T)
            yp_raw = compute_fujisaki_prior_np(pf_frame, p_sub, lead_frames=3)
            yp_norm = torch.from_numpy(((yp_raw - f0_mean) / f0_std).astype(np.float32)).view(1, 1, T).to(device)
            h_exp, pros_exp, rel_pos, log_dur_exp = model.lr_pros(h_enc, pros_t, durs.unsqueeze(0), max_len=T)
            out = model.decode_frames(h_exp, pros_exp, rel_pos, log_dur_exp, y_prior_norm=yp_norm, style_vec=svec)

        T = out["log_f0_pred"].shape[-1]
        lf0 = (out["log_f0_pred"][0, 0, :T].cpu().numpy() * f0_std) + f0_mean
        f0_hz = np.exp(np.clip(lf0, 3.5, 6.5))
        vuv = out["vuv_prob"][0, 0, :T].cpu().numpy() > 0.5
        vf0 = f0_hz[vuv] if np.any(vuv) else f0_hz

        pos = 0
        segs = []
        for p, d in zip(phs, durs_np):
            if d <= 0:
                continue
            seg_f = f0_hz[pos : pos + int(d)]
            seg_v = vuv[pos : pos + int(d)]
            m = float(seg_f[seg_v].mean()) if np.any(seg_v) else 0.0
            segs.append(f"{p}:{m:.0f}")
            pos += int(d)
        line = " ".join(segs)
        print(f"    {text}: range={vf0.max()-vf0.min():.1f}Hz std={vf0.std():.1f}Hz | {line}", flush=True)
        out_info[key] = {
            "range_hz": round(float(vf0.max() - vf0.min()), 1),
            "std_hz": round(float(vf0.std()), 1),
            "per_ph": line,
        }
    return out_info


def train_stage(
    model: KazeProsodyAcousticModel,
    prepared: dict,
    stats: dict,
    device: torch.device,
    steps: int,
    lr_pros: float,
    lr_dec: float,
    lr_enc: float,
    lr_dur: float,
    use_delta2: bool = True,
    ccc_weight: float = 0.35,
    cwt_weight: float = 0.0,
    use_dice_vuv: bool = True,
    res_reg_weight: float = 0.015,
    balance_domains: bool = True,
    use_style_prior: bool = True,
    l2sp_anchor_sd: Optional[dict] = None,
    l2sp_weight: float = 0.0,
    pitch_shift_aug: bool = False,
    tag: str = "loop",
) -> Tuple[KazeProsodyAcousticModel, dict]:
    """Unified staged trainer with differential LRs, EMA, Scheduled Sampling, and L2-SP anchor."""
    enc_params, dur_params, dec_params, pros_params = [], [], [], []
    for name, p in model.named_parameters():
        if name.startswith(("emb", "encoder", "enc_out_norm")):
            p.requires_grad = lr_enc > 0.0
            if p.requires_grad:
                enc_params.append(p)
        elif name.startswith(("dur_pred", "dur_pros_proj", "style_dur_mod")):
            p.requires_grad = lr_dur > 0.0
            if p.requires_grad:
                dur_params.append(p)
        elif name.startswith(("pf_", "pros_dec_proj", "style_dom_emb", "style_res_mlp", "style_f0_mod", "fir_logits", "f0_pred")):
            p.requires_grad = lr_pros > 0.0
            if p.requires_grad:
                pros_params.append(p)
        else:
            p.requires_grad = lr_dec > 0.0
            if p.requires_grad:
                dec_params.append(p)

    param_groups = []
    if pros_params:
        param_groups.append({"params": pros_params, "lr": lr_pros, "weight_decay": 0.04})
    if dec_params:
        param_groups.append({"params": dec_params, "lr": lr_dec, "weight_decay": 0.03})
    if enc_params:
        param_groups.append({"params": enc_params, "lr": lr_enc, "weight_decay": 0.03})
    if dur_params:
        param_groups.append({"params": dur_params, "lr": lr_dur, "weight_decay": 0.03})

    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=[g["lr"] for g in param_groups],
        total_steps=steps,
        pct_start=0.10,
    )

    ema_model = copy.deepcopy(model).eval()
    cwt_fn = MultiScaleRickerCWTLoss().to(device) if cwt_weight > 0.0 else None

    ds_tr = ProsodyAcousticDataset(prepared["train"], balance_domains=balance_domains)
    tr_loader = DataLoader(
        ds_tr,
        batch_size=32,
        sampler=WeightedRandomSampler(ds_tr.weights, len(ds_tr), replacement=True),
        collate_fn=lambda b: collate_prosody(b, use_style_prior=use_style_prior),
        drop_last=True,
    )

    best_score = 999.0
    best_sd = None
    best_metrics = {}
    t0 = time.time()
    step = 0
    mel_w = 1.0 if (lr_dec > 0.0 or lr_enc > 0.0) else 0.0
    dur_w = 1.0 if lr_dur > 0.0 else 0.0

    while step < steps:
        for batch in tr_loader:
            if step >= steps:
                break
            step += 1
            ph_ids, durs, ac_mask, pros, mels, f0s, vuvs, ens, y_priors, f_mask, style_ids, u_res = [x.to(device) for x in batch]
            model.train()

            # Optional feature-space F0 offset augmentation (+-0.35 z-score ~ +-1.5 semitones)
            if pitch_shift_aug and torch.rand(1).item() < 0.35:
                shift = (torch.rand((ph_ids.size(0), 1, 1), device=device) * 2.0 - 1.0) * 0.35
                f0s_in = f0s + shift
                yp_in = y_priors + shift
            else:
                f0s_in = f0s
                yp_in = y_priors

            prog = step / float(steps)
            ss_prob = 0.0 if prog < 0.25 else min(0.65, 0.65 * (prog - 0.25) / 0.75)
            ccc_now = ccc_weight * min(1.0, prog / 0.15) if ccc_weight > 0.0 else 0.0
            res_drop = 0.45 + 0.30 * prog

            out = model(
                ph_ids, pros,
                durations_gt=durs,
                y_prior_norm=yp_in,
                style_id=style_ids,
                u_res=u_res,
                f0_gt_norm=f0s_in,
                vuv_gt=vuvs,
                energy_gt_norm=ens,
                cond_noise_std=0.12,
                cond_drop_prob=0.12,
                pros_drop_prob=0.15,
                use_pred_pitch_prob=ss_prob,
                res_drop_prob=res_drop,
                full_drop_prob=0.12,
            )

            loss, m = compute_prosody_acoustic_loss(
                out, mels, durs, f0s_in, vuvs, ens, f_mask, ac_mask,
                use_delta2=use_delta2,
                ccc_weight=ccc_now,
                cwt_loss_fn=cwt_fn,
                cwt_weight=cwt_weight,
                use_dice_vuv=use_dice_vuv,
                res_reg_weight=res_reg_weight,
                mel_weight=mel_w,
                dur_weight=dur_w,
            )

            # L2-SP encoder weight anchoring (prevents OOD CER drift)
            if l2sp_anchor_sd is not None and l2sp_weight > 0.0 and enc_params:
                l_sp = loss.new_tensor(0.0)
                for n, p in model.named_parameters():
                    if p.requires_grad and n in l2sp_anchor_sd:
                        l_sp = l_sp + ((p - l2sp_anchor_sd[n].to(device)) ** 2).mean()
                loss = loss + l2sp_weight * l_sp

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            # Dynamic EMA decay (faster warmup for small-data stability)
            beta = min(0.994, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for ep, p in zip(ema_model.parameters(), model.parameters()):
                    ep.data.mul_(beta).add_(p.data, alpha=1.0 - beta)

            if step % 150 == 0 or step == steps:
                vm = evaluate_val42(ema_model, prepared["val"], stats, device, use_style_prior=use_style_prior)
                # Composite selection score: minimize RMSE + (1-corr) + (1-VUV_F1) + Mel
                score = vm["val_log_f0_rmse"] + 0.35 * (1.0 - vm["val_f0_corr"]) + 0.35 * (1.0 - vm["val_vuv_f1"]) + 0.25 * vm["val_mel_l1"]
                if score < best_score:
                    best_score = score
                    best_sd = copy.deepcopy(ema_model.state_dict())
                    best_metrics = vm
                print(
                    f"  [{tag} {step:4d}/{steps} {time.time()-t0:5.1f}s] "
                    f"Val RMSE={vm['val_log_f0_rmse']:.4f} (Rec={vm['val_log_f0_rmse_rec']:.4f}/Emo={vm['val_log_f0_rmse_emo']:.4f}) "
                    f"Corr={vm['val_f0_corr']:.4f} StdR={vm['val_f0_std_ratio']:.3f} "
                    f"VUV_F1={vm['val_vuv_f1']:.4f} NucDrop={vm['val_nuc_drop_acc']:.2f} Mel={vm['val_mel_l1']:.4f}",
                    flush=True,
                )

    if best_sd is not None:
        ema_model.load_state_dict(best_sd)
    return ema_model.eval(), best_metrics


def run_joint_gan_loop29(
    ac_model: KazeProsodyAcousticModel,
    prepared: dict,
    stats: dict,
    device: torch.device,
    steps: int = 1200,
) -> Tuple[KazeProsodyAcousticModel, KazeVocoderMicro]:
    """Loop 29: Joint-GAN fine-tuning of KazeProsodyAcousticModel + KazeVocoderMicro
    with SCNet Magnitude-Aware Anti-Wrapping Phase Loss & Paradee spectral weight schedule."""
    ita_dir = WORK_DIR / "ita_data"
    wav_map = {}
    for l in (ita_dir / "metadata_train.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            wav_map[r["utt_id"]] = ita_dir / r["wav_rel"]

    for it in prepared["train"]:
        T = it["mel"].shape[1]
        wav = read_wav_pcm16(wav_map[it["utt_id"]])
        wav = np.pad(wav, (0, max(0, T * HOP_LENGTH - len(wav))))[: T * HOP_LENGTH]
        it["wav"] = wav.astype(np.float32)

    mel_pinv = torch.from_numpy(build_mel_pinv(build_mel_basis(), rcond=1e-4)).to(device)
    voc = KazeVocoderMicro(mel_pinv=mel_pinv, dim=112, n_layers=4, amp_rank=40, phase_rank=48).to(device)
    voc.load_state_dict(torch.load(WORK_DIR / "vocoder_micro_best.pt", map_location=device, weights_only=True))

    ac = copy.deepcopy(ac_model).to(device)
    # Freeze encoder & duration predictor during Joint-GAN to strictly preserve OOD CER
    for name, p in ac.named_parameters():
        if name.startswith(("emb", "encoder", "enc_out_norm", "dur_pred", "dur_pros_proj", "style_dur_mod")):
            p.requires_grad = False
        else:
            p.requires_grad = True

    ema_ac = copy.deepcopy(ac).eval()
    ema_voc = copy.deepcopy(voc).eval()

    mpd = SlimMultiPeriodDiscriminator().to(device)
    mrd = SlimMultiResolutionDiscriminator().to(device)
    mrstft = MultiResSTFTLoss().to(device)
    dac7 = DAC7ScaleMelLoss(SR).to(device)

    mel_mean_t = torch.tensor(stats["mel_mean"], device=device).view(1, N_MELS, 1)
    mel_std_t = torch.tensor(stats["mel_std"], device=device).view(1, N_MELS, 1)
    f0_mean, f0_std = float(stats["log_f0_mean"]), float(stats["log_f0_std"])
    win = torch.hann_window(N_FFT, device=device)

    opt_g = torch.optim.AdamW([
        {"params": [p for p in ac.parameters() if p.requires_grad], "lr": 3.5e-5, "weight_decay": 0.02},
        {"params": voc.parameters(), "lr": 2.0e-4, "weight_decay": 0.01},
    ], betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(list(mpd.parameters()) + list(mrd.parameters()), lr=2.0e-4, betas=(0.8, 0.99))

    ds = ProsodyAcousticDataset(prepared["train"], balance_domains=True)
    seg_f = 48
    t0 = time.time()
    rng = np.random.default_rng(2026)

    for step in range(1, steps + 1):
        idxs = rng.choice(len(ds), size=16, replace=True, p=np.array(ds.weights) / np.sum(ds.weights))
        batch_items = [ds[int(i)] for i in idxs]
        ph_ids, durs, ac_mask, pros, mels, f0s, vuvs, ens, y_priors, f_mask, style_ids, u_res = [
            x.to(device) for x in collate_prosody(batch_items, use_style_prior=True)
        ]
        B = ph_ids.size(0)
        ac.train(); voc.train(); mpd.train(); mrd.train()

        # 75% predicted pitch, 25% GT anchor
        use_pred = 0.75
        out = ac(
            ph_ids, pros, durations_gt=durs, y_prior_norm=y_priors,
            style_id=style_ids, u_res=u_res,
            f0_gt_norm=f0s, vuv_gt=vuvs, energy_gt_norm=ens,
            cond_noise_std=0.08, cond_drop_prob=0.05, pros_drop_prob=0.05,
            use_pred_pitch_prob=use_pred, res_drop_prob=0.70, full_drop_prob=0.05,
        )
        pred_log_mel = out["mel_final"] * mel_std_t + mel_mean_t
        pred_f0_hz = torch.exp((out["log_f0_pred"].detach() * f0_std + f0_mean).clamp(3.6, 6.4)) * (out["vuv_prob"].detach() > 0.5).float()

        mel_s = torch.zeros((B, N_MELS, seg_f), device=device)
        f0_s = torch.zeros((B, 1, seg_f), device=device)
        vuv_s = torch.zeros((B, 1, seg_f), device=device)
        wav_s = torch.zeros((B, seg_f * HOP_LENGTH), device=device)
        use_pred_f0_voc = (step > steps // 2) and (step % 2 == 0)

        for b, it in enumerate(batch_items):
            tl = it["mel"].shape[1]
            wav_b = torch.from_numpy(it["wav"]).to(device)
            f0_gt_b = torch.from_numpy(it["f0_hz"]).to(device).view(1, tl)
            if tl > seg_f:
                st = int(rng.integers(0, tl - seg_f))
                mel_s[b] = pred_log_mel[b, :, st : st + seg_f]
                f0_s[b] = pred_f0_hz[b, :, st : st + seg_f] if use_pred_f0_voc else f0_gt_b[:, st : st + seg_f]
                vuv_s[b] = vuvs[b, :, st : st + seg_f]
                wav_s[b] = wav_b[st * HOP_LENGTH : (st + seg_f) * HOP_LENGTH]
            else:
                mel_s[b, :, :tl] = pred_log_mel[b, :, :tl]
                f0_s[b, :, :tl] = pred_f0_hz[b, :, :tl] if use_pred_f0_voc else f0_gt_b[:, :tl]
                vuv_s[b, :, :tl] = vuvs[b, :, :tl]
                wav_s[b, : tl * HOP_LENGTH] = wav_b[: tl * HOP_LENGTH]

        n_re = torch.randn((B, 513, seg_f), device=device)
        n_im = torch.randn((B, 513, seg_f), device=device)
        wav_hat, s_re, s_im = voc.synthesize_torch(mel_s, f0_s, vuv_s, n_re, n_im)

        d_val = 0.0
        if step > 150:
            opt_d.zero_grad(set_to_none=True)
            y_r, y_g = wav_s.unsqueeze(1), wav_hat.detach().unsqueeze(1)
            mpd_r, mpd_g, _, _ = mpd(y_r, y_g)
            mrd_r, mrd_g, _, _ = mrd(y_r, y_g)
            loss_d = hinge_discriminator_loss(mpd_r, mpd_g) + hinge_discriminator_loss(mrd_r, mrd_g)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(list(mpd.parameters()) + list(mrd.parameters()), 1.0)
            opt_d.step()
            d_val = float(loss_d.item())

        opt_g.zero_grad(set_to_none=True)
        stft_gt = torch.stft(wav_s, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT, window=win, center=True, return_complex=True)[..., :seg_f]
        l_mr = mrstft(wav_hat, wav_s)
        l_dac = dac7(wav_hat, wav_s)
        l_ph = magnitude_aware_anti_wrapping_phase_loss(stft_gt.real, stft_gt.imag, s_re, s_im, vuv_s)

        # Acoustic anchor loss (keeps F0/VUV/Mel rock solid during GAN tuning)
        l_ac, _ = compute_prosody_acoustic_loss(
            out, mels, durs, f0s, vuvs, ens, f_mask, ac_mask,
            use_delta2=True, ccc_weight=0.35, use_dice_vuv=True, res_reg_weight=0.015,
            mel_weight=1.0, dur_weight=0.0,
        )

        # Paradee-style spectral weight decay after GAN warmup (prevents harmonic buzz)
        spec_scale = 1.0 if step <= 300 else max(0.45, 1.0 - 0.55 * (step - 300) / max(steps - 300, 1))
        loss_g = (12.0 * l_mr + 16.0 * l_dac) * spec_scale + 7.0 * l_ph + 5.0 * l_ac

        if step > 150:
            y_r, y_g = wav_s.unsqueeze(1), wav_hat.unsqueeze(1)
            _, mpd_g, fm_pr, fm_pg = mpd(y_r, y_g)
            _, mrd_g, fm_rr, fm_rg = mrd(y_r, y_g)
            loss_g = loss_g + 2.0 * (hinge_generator_loss(mpd_g) + hinge_generator_loss(mrd_g)) + 5.0 * (feature_matching_loss(fm_pr, fm_pg) + feature_matching_loss(fm_rr, fm_rg))

        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(list(ac.parameters()) + list(voc.parameters()), 1.0)
        opt_g.step()

        with torch.no_grad():
            for ep, p in zip(ema_ac.parameters(), ac.parameters()):
                ep.data.mul_(0.996).add_(p.data, alpha=0.004)
            for ep, p in zip(ema_voc.parameters(), voc.parameters()):
                ep.data.mul_(0.996).add_(p.data, alpha=0.004)

        if step % 300 == 0 or step == steps:
            print(f"  [Loop29-JointGAN {step:4d}/{steps} {time.time()-t0:5.1f}s] MR={l_mr.item():.3f} DAC7={l_dac.item():.3f} Ph={l_ph.item():.3f} Ac={l_ac.item():.3f} D={d_val:.3f}", flush=True)

    ema_voc.reparameterize()
    return ema_ac.eval(), ema_voc.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loops", type=str, default="all", help="Comma-separated loops to run, or 'all'")
    parser.add_argument("--gpu", type=int, default=1)
    args = parser.parse_args()

    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"=== KazeTTS Recursive Prosody Engine on {torch.cuda.get_device_name(device)} ===", flush=True)

    prepared, stats, fujisaki_params, dom_stats, pros_npz = load_all_data()
    (OUT_DIR / "fujisaki_params.json").write_text(json.dumps(fujisaki_params, indent=2), encoding="utf-8")
    (OUT_DIR / "dom_stats.json").write_text(json.dumps(dom_stats, indent=2), encoding="utf-8")
    print("Fitted Fujisaki Prior (Train 382 OLS):", json.dumps(fujisaki_params, indent=2), flush=True)

    # Pure deterministic Fujisaki prior baseline check on Val 42!
    f0_mean, f0_std = float(stats["log_f0_mean"]), float(stats["log_f0_std"])
    prior_rmses, prior_corrs = [], []
    for it in prepared["val"]:
        v = it["vuv"] > 0.5
        if int(v.sum()) >= 6:
            p = it["y_prior_raw"][v]; g = it["log_f0_raw"][v]
            prior_rmses.append(float(np.sqrt(np.mean((p - g) ** 2))))
            if np.std(p) > 1e-5 and np.std(g) > 1e-5:
                prior_corrs.append(float(np.corrcoef(p, g)[0, 1]))
    print(f"Pure Deterministic Fujisaki Prior on Val 42 (0 neural params!): RMSE={np.mean(prior_rmses):.4f}, Pearson r={np.mean(prior_corrs):.4f}", flush=True)

    history = {}
    base_ckpt = WORK_DIR / "acoustic_loop18_joint_micro.pt"
    base_sd = torch.load(base_ckpt, map_location="cpu", weights_only=True)

    # 0. Evaluate Baseline final_v2 (Loop 18) on exact same Val 42 harness
    print("\n=== BASELINE (Loop 18 final_v2 NanoConvAcousticModel) ===", flush=True)
    m_base = NanoConvAcousticModel(vocab_size=VOCAB_SIZE, dropout=0.20).to(device)
    m_base.load_state_dict(base_sd)
    vm_base = evaluate_val42(m_base, prepared["val"], stats, device, is_baseline_nanoconv=True)
    dm_base = inspect_demo3_f0(m_base, pros_npz, stats, fujisaki_params, device, is_baseline_nanoconv=True, tag="Loop18-Baseline")
    print("  Baseline Val 42:", json.dumps(vm_base), flush=True)
    history["loop18_baseline"] = {"val42": vm_base, "demo3": dm_base}

    # --- LOOP 22: Dense Per-Phoneme Mora Prosody Features (Warm-Start, Encoder/Dur frozen) ---
    print("\n=== LOOP 22: Dense 16-dim Mora Prosody Features Preserved Through LengthRegulator ===", flush=True)
    m22 = KazeProsodyAcousticModel(
        vocab_size=VOCAB_SIZE, use_dense_prosody=True, use_pitch_first_adaln=False,
        use_fujisaki_prior=False, use_style_cond=False, use_f0_fir_smooth=False, use_dur_prosody=False,
    ).to(device)
    m22.load_from_nanoconv(str(base_ckpt), map_location=device)
    m22, vm22 = train_stage(
        m22, prepared, stats, device, steps=600,
        lr_pros=2.0e-3, lr_dec=0.0, lr_enc=0.0, lr_dur=0.0,
        use_delta2=False, ccc_weight=0.0, cwt_weight=0.0, use_dice_vuv=False,
        balance_domains=False, use_style_prior=False, tag="Loop22-DensePros",
    )
    dm22 = inspect_demo3_f0(m22, pros_npz, stats, fujisaki_params, device, tag="Loop22")
    torch.save(m22.state_dict(), OUT_DIR / "acoustic_loop22.pt")
    history["loop22_dense_prosody"] = {"val42": vm22, "demo3": dm22}

    # --- LOOP 23: Pitch-First Conditioned Decoder (Low-Rank Conv1D-AdaLN) + Delta/Delta2 + CCC + BCE-Dice ---
    print("\n=== LOOP 23: Pitch-First Low-Rank Conv1D-AdaLN + Delta/Delta2 + CCC + BCE-Dice ===", flush=True)
    m23 = KazeProsodyAcousticModel(
        vocab_size=VOCAB_SIZE, use_dense_prosody=True, use_pitch_first_adaln=True,
        use_fujisaki_prior=False, use_style_cond=False, use_f0_fir_smooth=False, use_dur_prosody=False,
    ).to(device)
    m23.load_state_dict(m22.state_dict(), strict=False)
    m23, vm23 = train_stage(
        m23, prepared, stats, device, steps=600,
        lr_pros=1.5e-3, lr_dec=2.5e-4, lr_enc=0.0, lr_dur=0.0,
        use_delta2=True, ccc_weight=0.40, cwt_weight=0.0, use_dice_vuv=True,
        balance_domains=False, use_style_prior=False, tag="Loop23-PitchFirst",
    )
    dm23 = inspect_demo3_f0(m23, pros_npz, stats, fujisaki_params, device, tag="Loop23")
    torch.save(m23.state_dict(), OUT_DIR / "acoustic_loop23.pt")
    history["loop23_pitch_first_adaln"] = {"val42": vm23, "demo3": dm23}

    # --- LOOP 24: Deterministic Fujisaki H/L + Declination + Downstep + BPM Prior + Bounded Residual ---
    print("\n=== LOOP 24: Deterministic Fujisaki Prior + Bounded Neural Residual Delta-log-F0 ===", flush=True)
    m24 = KazeProsodyAcousticModel(
        vocab_size=VOCAB_SIZE, use_dense_prosody=True, use_pitch_first_adaln=True,
        use_fujisaki_prior=True, use_style_cond=False, use_f0_fir_smooth=False, use_dur_prosody=False,
    ).to(device)
    m24.load_state_dict(m23.state_dict(), strict=False)
    nn.init.zeros_(m24.pf_f0_head.weight)
    nn.init.zeros_(m24.pf_f0_head.bias)
    m24, vm24 = train_stage(
        m24, prepared, stats, device, steps=600,
        lr_pros=1.5e-3, lr_dec=2.0e-4, lr_enc=0.0, lr_dur=0.0,
        use_delta2=True, ccc_weight=0.45, cwt_weight=0.0, use_dice_vuv=True,
        res_reg_weight=0.04, balance_domains=False, use_style_prior=False, tag="Loop24-FujisakiRes",
    )
    dm24 = inspect_demo3_f0(m24, pros_npz, stats, fujisaki_params, device, tag="Loop24")
    torch.save(m24.state_dict(), OUT_DIR / "acoustic_loop24.pt")
    history["loop24_fujisaki_residual"] = {"val42": vm24, "demo3": dm24}

    # --- LOOP 25: Factorized Domain Style (Recitation/Emotion) + Zero-Anchored Residual AdaLN-Zero ---
    print("\n=== LOOP 25: Factorized Style Conditioning (Recitation vs Emotion) + Balanced Sampling ===", flush=True)
    m25 = KazeProsodyAcousticModel(
        vocab_size=VOCAB_SIZE, use_dense_prosody=True, use_pitch_first_adaln=True,
        use_fujisaki_prior=True, use_style_cond=True, use_f0_fir_smooth=False, use_dur_prosody=False,
    ).to(device)
    m25.load_state_dict(m24.state_dict(), strict=False)
    m25, vm25 = train_stage(
        m25, prepared, stats, device, steps=600,
        lr_pros=1.2e-3, lr_dec=2.0e-4, lr_enc=0.0, lr_dur=0.0,
        use_delta2=True, ccc_weight=0.45, cwt_weight=0.0, use_dice_vuv=True,
        res_reg_weight=0.04, balance_domains=True, use_style_prior=True, tag="Loop25-StyleCond",
    )
    dm25_rec = inspect_demo3_f0(m25, pros_npz, stats, fujisaki_params, device, style_id_val=1, tag="Loop25-Rec")
    dm25_emo = inspect_demo3_f0(m25, pros_npz, stats, fujisaki_params, device, style_id_val=2, tag="Loop25-Emo")
    torch.save(m25.state_dict(), OUT_DIR / "acoustic_loop25.pt")
    history["loop25_style_conditioning"] = {"val42": vm25, "demo3_rec": dm25_rec, "demo3_emo": dm25_emo}

    # --- LOOP 26: Multi-Scale Ricker CWT Loss + Differentiable 5-tap FIR Residual F0 Smoother ---
    print("\n=== LOOP 26: Multi-Scale Ricker CWT Loss + ONNX-Native 5-tap FIR F0 Smoother ===", flush=True)
    m26 = KazeProsodyAcousticModel(
        vocab_size=VOCAB_SIZE, use_dense_prosody=True, use_pitch_first_adaln=True,
        use_fujisaki_prior=True, use_style_cond=True, use_f0_fir_smooth=True, use_dur_prosody=False,
    ).to(device)
    m26.load_state_dict(m25.state_dict(), strict=False)
    m26, vm26 = train_stage(
        m26, prepared, stats, device, steps=600,
        lr_pros=1.0e-3, lr_dec=1.5e-4, lr_enc=0.0, lr_dur=0.0,
        use_delta2=True, ccc_weight=0.45, cwt_weight=0.50, use_dice_vuv=True,
        res_reg_weight=0.04, balance_domains=True, use_style_prior=True, tag="Loop26-CWT-FIR",
    )
    dm26 = inspect_demo3_f0(m26, pros_npz, stats, fujisaki_params, device, style_id_val=1, tag="Loop26")
    torch.save(m26.state_dict(), OUT_DIR / "acoustic_loop26.pt")
    history["loop26_cwt_fir"] = {"val42": vm26, "demo3": dm26}

    # --- LOOP 27: Feature-Space Pitch-Shift Augmentation + L2-SP Anchored Light Encoder Unfreeze ---
    print("\n=== LOOP 27: Pitch-Shift Aug + L2-SP Anchored Light Encoder Unfreeze ===", flush=True)
    m27 = copy.deepcopy(m26)
    m27, vm27 = train_stage(
        m27, prepared, stats, device, steps=600,
        lr_pros=5.0e-4, lr_dec=1.2e-4, lr_enc=3.0e-5, lr_dur=0.0,
        use_delta2=True, ccc_weight=0.45, cwt_weight=0.50, use_dice_vuv=True,
        res_reg_weight=0.04, balance_domains=True, use_style_prior=True,
        l2sp_anchor_sd=base_sd, l2sp_weight=0.30, pitch_shift_aug=True, tag="Loop27-Aug-L2SP",
    )
    dm27 = inspect_demo3_f0(m27, pros_npz, stats, fujisaki_params, device, style_id_val=1, tag="Loop27")
    torch.save(m27.state_dict(), OUT_DIR / "acoustic_loop27.pt")
    history["loop27_aug_l2sp"] = {"val42": vm27, "demo3": dm27}

    # --- LOOP 28: Prosody-Conditioned Duration Predictor (Phrase-Final Lengthening) ---
    print("\n=== LOOP 28: Prosody-Conditioned Duration Predictor (Zero-Init Residual) ===", flush=True)
    m28 = KazeProsodyAcousticModel(
        vocab_size=VOCAB_SIZE, use_dense_prosody=True, use_pitch_first_adaln=True,
        use_fujisaki_prior=True, use_style_cond=True, use_f0_fir_smooth=True, use_dur_prosody=True,
    ).to(device)
    m28.load_state_dict(m27.state_dict(), strict=False)
    m28, vm28 = train_stage(
        m28, prepared, stats, device, steps=450,
        lr_pros=2.5e-4, lr_dec=1.0e-4, lr_enc=0.0, lr_dur=5.0e-4,
        use_delta2=True, ccc_weight=0.45, cwt_weight=0.50, use_dice_vuv=True,
        res_reg_weight=0.04, balance_domains=True, use_style_prior=True, tag="Loop28-DurPros",
    )
    dm28 = inspect_demo3_f0(m28, pros_npz, stats, fujisaki_params, device, style_id_val=1, tag="Loop28")
    torch.save(m28.state_dict(), OUT_DIR / "acoustic_loop28.pt")
    history["loop28_dur_prosody"] = {"val42": vm28, "demo3": dm28}

    # --- LOOP 29: Joint-GAN Fine-Tune with KazeVocoderMicro + SCNet Phase Loss + Paradee Schedule ---
    print("\n=== LOOP 29: Joint-GAN Fine-Tune (Acoustic + KazeVocoderMicro + SCNet Phase Loss) ===", flush=True)
    ac_j, voc_j = run_joint_gan_loop29(m28, prepared, stats, device, steps=1200)
    vm29 = evaluate_val42(ac_j, prepared["val"], stats, device, use_style_prior=True)
    dm29 = inspect_demo3_f0(ac_j, pros_npz, stats, fujisaki_params, device, style_id_val=1, tag="Loop29-JointGAN")
    print("  Loop 29 Val 42:", json.dumps(vm29), flush=True)
    torch.save(ac_j.state_dict(), OUT_DIR / "acoustic_loop29_joint_micro.pt")
    torch.save(voc_j.state_dict(), OUT_DIR / "vocoder_loop29_joint_micro.pt")
    history["loop29_joint_gan_micro"] = {"val42": vm29, "demo3": dm29}

    # Save full progression report
    (OUT_DIR / "loop22_29_history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== ALL LOOPS 22-29 COMPLETED! ===", flush=True)
    for k, v in history.items():
        vm = v["val42"]
        print(
            f"  {k:28s} | RMSE={vm['val_log_f0_rmse']:.4f} Corr={vm['val_f0_corr']:.4f} "
            f"StdR={vm['val_f0_std_ratio']:.3f} VUV_F1={vm['val_vuv_f1']:.4f} "
            f"NucDrop={vm['val_nuc_drop_acc']:.2f} Mel={vm['val_mel_l1']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
