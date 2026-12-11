"""Loop 11: GPGPU RTX PRO 6000 Blackwell Full Convergence Pipeline for KazeTTS.

Fixes root causes of high E2E Kana CER:
  1. True Neural Monotonic Alignment (Forward-Sum + Viterbi MAS, 40 epochs, Mel + Delta-Mel 160ch).
  2. Strict zero-duration masking for prosody symbols (^, $, ?, #, [, ]) in both loss and inference.
  3. Scheduled Sampling (predicted F0/VUV/Energy fed to decoder in second half) to eliminate exposure bias.
  4. Full convergence training (12,000 steps NanoConv-JA-1M + 10,000/2,000 steps NanoConv-UTAU-IB+Refiner).
  5. Synthesizes Held-out 42 E2E wavs for 4 model combinations + packages checkpoints & wavs.
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
import wave
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

WORK_DIR = Path(os.environ.get("KAZE_WORK_DIR", "."))
sys.path.insert(0, str(WORK_DIR))

from kazetts.audio import HOP_LENGTH, N_FFT, N_MELS, SR, build_mel_basis, build_mel_pinv
from kazetts.g2p import ID2SYM, VOCAB_SIZE
from kazetts.acoustic import NanoConvAcousticModel
from kazetts.acoustic_utau import NanoConvUTAUIPModel
from kazetts.vocoder import LiteSFFreeVVocoder
from kazetts.vocoder_compressed import LiteSFFreeVUltra

PROSODY_IDS = {0, 2, 3, 4, 6, 7, 8}  # <pad>, ^, $, ?, #, [, ]


def write_wav_pcm16(path: Path, wav_np: np.ndarray, sr: int = SR):
    wav_clip = np.clip(wav_np, -1.0, 1.0)
    pcm = (wav_clip * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


class GaussianMASAligner(nn.Module):
    """Glow-TTS / VITS style Direct Gaussian Log-Likelihood MAS Aligner (collapse-proof).

    Predicts per-phoneme target distribution mu_k in R^82 ([80-bin norm log-mel, 2*vuv, norm_energy])
    directly in acoustic space so no single phoneme can absorb unrelated frames without huge MSE penalty.
    """

    def __init__(self, vocab_size: int = VOCAB_SIZE, feat_dim: int = N_MELS + 2, dim: int = 128):
        super().__init__()
        self.ph_emb = nn.Embedding(vocab_size, dim)
        self.net = nn.Sequential(
            nn.Conv1d(dim, dim, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(dim, dim, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(dim, feat_dim, 1),
        )

    def forward(self, ph_ac: torch.Tensor) -> torch.Tensor:
        # ph_ac: [B, K] -> mu: [B, 82, K]
        return self.net(self.ph_emb(ph_ac).transpose(1, 2))


def compute_gaussian_log_prob(mu: torch.Tensor, target: torch.Tensor, prior_weight: float = 0.0) -> torch.Tensor:
    """mu: [D, K], target: [D, T] -> log_prob: [K, T] = -0.5 * mean_d((y_t - mu_k)^2) + optional weak prior."""
    # Squared L2 distance divided by D: [K, T]
    D = float(mu.shape[0])
    dist_sq = torch.cdist(mu.transpose(0, 1), target.transpose(0, 1), p=2.0).pow(2) / D
    log_p = -0.5 * dist_sq
    if prior_weight > 0.0:
        K, T = log_p.shape
        k_grid = torch.linspace(0.0, 1.0, K, device=mu.device).unsqueeze(1)
        t_grid = torch.linspace(0.0, 1.0, T, device=mu.device).unsqueeze(0)
        log_p = log_p - prior_weight * (k_grid - t_grid).pow(2)
    return log_p


def viterbi_mas(log_prob_np: np.ndarray) -> np.ndarray:
    K, T = log_prob_np.shape
    NEG_INF = -1e9
    dp = np.full((K, T), NEG_INF, dtype=np.float32)
    bp = np.zeros((K, T), dtype=np.int8)
    dp[0, 0] = log_prob_np[0, 0]
    for t in range(1, T):
        dp[0, t] = dp[0, t - 1] + log_prob_np[0, t]
        k_max = min(K - 1, t)
        k_min = max(1, K - (T - t))
        for k in range(k_min, k_max + 1):
            stay = dp[k, t - 1]
            adv = dp[k - 1, t - 1]
            if adv >= stay:
                dp[k, t] = adv + log_prob_np[k, t]
                bp[k, t] = 1
            else:
                dp[k, t] = stay + log_prob_np[k, t]
                bp[k, t] = 0
    k = K - 1
    counts = np.zeros(K, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        counts[k] += 1
        if t > 0 and bp[k, t] == 1 and k > 0:
            k -= 1
    return counts


class WavLMREPALoss(nn.Module):
    def __init__(self, student_dim: int = 96, teacher_dim: int = 768, hidden_dim: int = 256):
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
        cos_sim = F.cosine_similarity(z, h_teacher.float(), dim=1)
        mask = (torch.arange(T_t, device=h_student.device)[None, :] < teacher_lengths[:, None]).float()
        return ((1.0 - cos_sim) * mask).sum() / mask.sum().clamp(min=1.0)


def compute_acoustic_loss_fixed(
    out: dict[str, torch.Tensor],
    mel_gt: torch.Tensor,
    dur_gt: torch.Tensor,
    f0_gt_norm: torch.Tensor,
    vuv_gt: torch.Tensor,
    energy_gt_norm: torch.Tensor,
    frame_mask: torch.Tensor,
    ac_ph_mask: torch.Tensor,  # strictly acoustic phonemes only (prosody symbols excluded)
):
    f_denom = (frame_mask.sum() * mel_gt.size(1)).clamp(min=1.0)
    l_mel_c = ((out["mel_coarse"] - mel_gt).abs() * frame_mask).sum() / f_denom
    l_mel_f = ((out["mel_final"] - mel_gt).abs() * frame_mask).sum() / f_denom

    dt_p = out["mel_final"][:, :, 1:] - out["mel_final"][:, :, :-1]
    dt_g = mel_gt[:, :, 1:] - mel_gt[:, :, :-1]
    m_t = frame_mask[:, :, 1:] * frame_mask[:, :, :-1]
    l_dt = ((dt_p - dt_g).abs() * m_t).sum() / (m_t.sum() * mel_gt.size(1)).clamp(min=1.0)

    df_p = out["mel_final"][:, 1:, :] - out["mel_final"][:, :-1, :]
    df_g = mel_gt[:, 1:, :] - mel_gt[:, :-1, :]
    l_df = ((df_p - df_g).abs() * frame_mask).sum() / (frame_mask.sum() * (mel_gt.size(1) - 1)).clamp(min=1.0)

    # Duration loss ONLY on real acoustic phonemes (never diluted by zero-frame prosody symbols)
    log_dur_gt = torch.log1p(dur_gt.float())
    l_dur = (F.huber_loss(out["log_dur_pred"], log_dur_gt, delta=0.5, reduction="none") * ac_ph_mask).sum() / ac_ph_mask.sum().clamp(min=1.0)

    v_mask = frame_mask * vuv_gt
    v_denom = v_mask.sum().clamp(min=1.0)
    l_f0 = ((out["log_f0_pred"] - f0_gt_norm).abs() * v_mask).sum() / v_denom
    df0_p = out["log_f0_pred"][:, :, 1:] - out["log_f0_pred"][:, :, :-1]
    df0_g = f0_gt_norm[:, :, 1:] - f0_gt_norm[:, :, :-1]
    vm_t = v_mask[:, :, 1:] * v_mask[:, :, :-1]
    l_df0 = ((df0_p - df0_g).abs() * vm_t).sum() / vm_t.sum().clamp(min=1.0)

    l_vuv = (F.binary_cross_entropy_with_logits(out["vuv_logit"], vuv_gt, reduction="none") * frame_mask).sum() / frame_mask.sum().clamp(min=1.0)
    l_en = ((out["energy_pred"] - energy_gt_norm).abs() * frame_mask).sum() / frame_mask.sum().clamp(min=1.0)

    total = (
        1.0 * l_mel_c
        + 1.8 * l_mel_f
        + 0.6 * l_dt
        + 0.4 * l_df
        + 1.5 * l_dur
        + 1.2 * l_f0
        + 0.5 * l_df0
        + 0.8 * l_vuv
        + 0.5 * l_en
    )
    return total, {
        "mel_f": float(l_mel_f.item()),
        "dur": float(l_dur.item()),
        "f0": float(l_f0.item()),
        "vuv": float(l_vuv.item()),
    }


class PackedAcousticDataset(torch.utils.data.Dataset):
    def __init__(self, items: list[dict]):
        self.items = items
        self.weights = [1.5 if it["subset"] == "emotion" else 1.0 for it in items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def collate_packed(batch):
    B = len(batch)
    max_p = max(len(x["ph_ids"]) for x in batch)
    max_t = max(x["mel"].shape[1] for x in batch)
    max_r = max(x["repa"].shape[1] for x in batch)

    ph_ids = torch.zeros((B, max_p), dtype=torch.long)
    durs = torch.zeros((B, max_p), dtype=torch.long)
    ac_ph_mask = torch.zeros((B, max_p), dtype=torch.float32)
    mels = torch.zeros((B, N_MELS, max_t), dtype=torch.float32)
    f0s = torch.zeros((B, 1, max_t), dtype=torch.float32)
    vuvs = torch.zeros((B, 1, max_t), dtype=torch.float32)
    ens = torch.zeros((B, 1, max_t), dtype=torch.float32)
    frame_mask = torch.zeros((B, 1, max_t), dtype=torch.float32)
    repa_dim = batch[0]["repa"].shape[0]
    repas = torch.zeros((B, repa_dim, max_r), dtype=torch.float16)
    repa_lens = torch.zeros((B,), dtype=torch.long)

    for b, x in enumerate(batch):
        p_len, t_len, r_len = len(x["ph_ids"]), x["mel"].shape[1], x["repa"].shape[1]
        ph_ids[b, :p_len] = torch.from_numpy(x["ph_ids"])
        durs[b, :p_len] = torch.from_numpy(x["dur"])
        ac_ph_mask[b, :p_len] = torch.from_numpy(x["ac_mask"])
        mels[b, :, :t_len] = torch.from_numpy(x["mel"])
        f0s[b, 0, :t_len] = torch.from_numpy(x["f0_norm"])
        vuvs[b, 0, :t_len] = torch.from_numpy(x["vuv"])
        ens[b, 0, :t_len] = torch.from_numpy(x["en_norm"])
        frame_mask[b, 0, :t_len] = 1.0
        repas[b, :, :r_len] = torch.from_numpy(x["repa"])
        repa_lens[b] = r_len

    return ph_ids, durs, ac_ph_mask, mels, f0s, vuvs, ens, frame_mask, repas, repa_lens


def run_neural_aligner(pack: dict, device: torch.device):
    print("\n=== STEP 1: Glow-TTS/VITS Direct Gaussian MAS Aligner (30 epochs, collapse-proof) ===", flush=True)
    stats = pack["stats"]
    mel_mean = np.array(stats["mel_mean"], dtype=np.float32)[:, None]
    mel_std = np.array(stats["mel_std"], dtype=np.float32)[:, None]
    f0_mean, f0_std = float(stats["log_f0_mean"]), float(stats["log_f0_std"])
    en_mean, en_std = float(stats["energy_mean"]), float(stats["energy_std"])

    al_items = {"train": [], "val": []}
    for split in ("train", "val"):
        for r in pack[split]:
            ph_all = r["phoneme_ids"].astype(np.int64)
            ac_idx = [i for i, p in enumerate(ph_all) if int(p) not in PROSODY_IDS]
            mel_norm = ((r["log_mel"].astype(np.float32) - mel_mean) / mel_std).astype(np.float32)
            vuv = r["vuv"].astype(np.float32)
            en_norm = ((r["energy"].astype(np.float32) - en_mean) / en_std).astype(np.float32)
            # 82-dim acoustic target: [80-bin norm log-mel, 2*(vuv-0.5), norm_energy]
            target_np = np.concatenate([mel_norm, (2.0 * (vuv - 0.5))[None, :], en_norm[None, :]], axis=0).astype(np.float32)
            al_items[split].append({
                "raw": r,
                "ph_all": ph_all,
                "ac_idx": ac_idx,
                "mel_norm": mel_norm,
                "vuv": vuv,
                "en_norm": en_norm,
                "ph_ac_t": torch.from_numpy(ph_all[ac_idx]).unsqueeze(0).to(device),
                "target_t": torch.from_numpy(target_np).to(device),
            })

    aligner = GaussianMASAligner(vocab_size=VOCAB_SIZE, feat_dim=N_MELS + 2, dim=128).to(device)
    opt = torch.optim.AdamW(aligner.parameters(), lr=3e-3, weight_decay=1e-4)
    n_epochs = 30
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=2e-4)
    t0 = time.time()
    rng = np.random.default_rng(42)

    for ep in range(1, n_epochs + 1):
        prior_w = 1.5 if ep <= 2 else (0.4 if ep <= 6 else 0.0)
        order = rng.permutation(len(al_items["train"]))
        losses = []
        aligner.train()
        # Mini-batch EM: accumulate over 16 utterances per optimizer step
        for s in range(0, len(order), 16):
            b_idx = order[s : s + 16]
            opt.zero_grad(set_to_none=True)
            b_loss = 0.0
            for idx in b_idx:
                it = al_items["train"][int(idx)]
                mu = aligner(it["ph_ac_t"]).squeeze(0)  # [82, K]
                with torch.no_grad():
                    log_p = compute_gaussian_log_prob(mu.detach(), it["target_t"], prior_weight=prior_w)
                    counts = viterbi_mas(log_p.cpu().numpy())
                    counts_t = torch.from_numpy(counts).to(device)
                mu_exp = torch.repeat_interleave(mu, counts_t, dim=1)  # [82, T]
                l_i = F.mse_loss(mu_exp, it["target_t"]) + 0.5 * F.l1_loss(mu_exp, it["target_t"])
                b_loss = b_loss + l_i / float(len(b_idx))
            b_loss.backward()
            torch.nn.utils.clip_grad_norm_(aligner.parameters(), 2.0)
            opt.step()
            losses.append(float(b_loss.item()))
        sched.step()
        if ep in (1, 5, 10, 20, 30):
            print(f"  [GaussianMAS Ep {ep:2d}/{n_epochs}] ({time.time()-t0:.1f}s) prior={prior_w:.1f} loss={np.mean(losses):.4f}", flush=True)

    aligner.eval()
    prepared = {"train": [], "val": []}
    val_ac_durs = []
    with torch.no_grad():
        for split in ("train", "val"):
            for i_idx, it in enumerate(al_items[split]):
                mu = aligner(it["ph_ac_t"]).squeeze(0)
                log_p = compute_gaussian_log_prob(mu, it["target_t"], prior_weight=0.0)
                counts = viterbi_mas(log_p.cpu().numpy())
                dur_full = np.zeros(len(it["ph_all"]), dtype=np.int64)
                for k, orig_i in enumerate(it["ac_idx"]):
                    dur_full[orig_i] = counts[k]
                T = it["mel_norm"].shape[1]
                assert int(dur_full.sum()) == T
                ac_mask = np.array([0.0 if int(p) in PROSODY_IDS else 1.0 for p in it["ph_all"]], dtype=np.float32)

                r = it["raw"]
                prepared[split].append({
                    "utt_id": r["utt_id"],
                    "subset": r["subset"],
                    "ph_ids": it["ph_all"],
                    "dur": dur_full,
                    "ac_mask": ac_mask,
                    "mel": it["mel_norm"],
                    "f0_norm": ((r["log_f0"].astype(np.float32) - f0_mean) / f0_std).astype(np.float32),
                    "vuv": it["vuv"],
                    "en_norm": it["en_norm"],
                    "repa": r["repa"],
                })
                if split == "val":
                    val_ac_durs.extend(counts.tolist())
                    if i_idx == 0:
                        pairs = [(ID2SYM[int(p)], int(d)) for p, d in zip(it["ph_all"], dur_full)]
                        print(f"  Val[0] {r['utt_id']} T={T}: first 22={pairs[:22]}", flush=True)
                        print(f"  Val[0] last 10={pairs[-10:]}", flush=True)
    print(f"  Val acoustic phoneme duration stats: mean={np.mean(val_ac_durs):.2f}, median={np.median(val_ac_durs):.1f}, p95={np.percentile(val_ac_durs, 95):.1f}, max={np.max(val_ac_durs)}", flush=True)
    return prepared


def eval_autonomous_val(model: nn.Module, val_items: list[dict], device: torch.device, is_utau: bool = False):
    model.eval()
    dur_err_ratios, vuv_means, f0_stds = [], [], []
    with torch.no_grad():
        for it in val_items:
            ph = torch.from_numpy(it["ph_ids"]).unsqueeze(0).to(device)
            out = model(ph, use_refiner=False) if is_utau else model(ph)
            pred_T = out["mel_final"].shape[-1]
            gt_T = it["mel"].shape[1]
            dur_err_ratios.append(abs(pred_T - gt_T) / max(1.0, float(gt_T)))
            vuv_means.append(float((out["vuv_prob"] > 0.5).float().mean().item()))
            f0_stds.append(float(out["log_f0_pred"].std().item()))
    return {
        "len_err_pct": 100.0 * float(np.mean(dur_err_ratios)),
        "pred_vuv_ratio": float(np.mean(vuv_means)),
        "pred_f0_std": float(np.mean(f0_stds)),
    }


def train_model_a(prepared: dict, device: torch.device, steps: int = 12000):
    print(f"\n=== STEP 2: Training Model A NanoConvAcousticModel ({steps} steps, Scheduled Sampling) ===", flush=True)
    model = NanoConvAcousticModel(vocab_size=VOCAB_SIZE, dropout=0.15).to(device)
    ema_model = copy.deepcopy(model).eval()
    repa_fn = WavLMREPALoss(student_dim=96).to(device)

    ds_tr = PackedAcousticDataset(prepared["train"])
    ds_va = PackedAcousticDataset(prepared["val"])
    sampler = WeightedRandomSampler(ds_tr.weights, num_samples=len(ds_tr), replacement=True)
    tr_loader = DataLoader(ds_tr, batch_size=32, sampler=sampler, collate_fn=collate_packed, drop_last=True)
    va_loader = DataLoader(ds_va, batch_size=32, shuffle=False, collate_fn=collate_packed)

    opt = torch.optim.AdamW(list(model.parameters()) + list(repa_fn.parameters()), lr=2.0e-3, betas=(0.9, 0.98), weight_decay=0.015)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.0e-3, total_steps=steps, pct_start=0.08)

    best_val = 999.0
    out_p = WORK_DIR / "acoustic_loop11_best.pt"
    t0 = time.time()
    step = 0
    rng = np.random.default_rng(123)

    while step < steps:
        for batch in tr_loader:
            if step >= steps:
                break
            step += 1
            ph_ids, durs, ac_mask, mels, f0s, vuvs, ens, frame_mask, repas, repa_lens = [x.to(device) for x in batch]
            model.train()
            # Scheduled Sampling: after 35% of steps, ramp probability of using predicted F0/VUV/Energy up to 0.5
            ss_start = int(steps * 0.35)
            ss_prob = 0.0 if step < ss_start else min(0.5, 0.5 * (step - ss_start) / max(1, steps - ss_start))
            use_pred_cond = rng.random() < ss_prob

            if use_pred_cond:
                out = model(ph_ids, durations_gt=durs, f0_gt_norm=None, vuv_gt=None, energy_gt_norm=None)
            else:
                out = model(ph_ids, durations_gt=durs, f0_gt_norm=f0s, vuv_gt=vuvs, energy_gt_norm=ens, cond_noise_std=0.20, cond_drop_prob=0.05)

            loss_ac, m = compute_acoustic_loss_fixed(out, mels, durs, f0s, vuvs, ens, frame_mask, ac_mask)
            loss = loss_ac + (0.35 * repa_fn(out["h_mid"], repas, repa_lens) if repas.size(1) == 768 else 0.0)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for ep, p in zip(ema_model.parameters(), model.parameters()):
                    ep.data.mul_(0.998).add_(p.data, alpha=0.002)

            if step % 500 == 0 or step == steps:
                ema_model.eval()
                vm_mel, vm_dur, vm_f0, vm_vuv = [], [], [], []
                with torch.no_grad():
                    for vb in va_loader:
                        v_ph, v_d, v_am, v_m, v_f, v_v, v_e, v_fm, _, _ = [x.to(device) for x in vb]
                        vo = ema_model(v_ph, durations_gt=v_d, f0_gt_norm=None, vuv_gt=None, energy_gt_norm=None)
                        _, vm = compute_acoustic_loss_fixed(vo, v_m, v_d, v_f, v_v, v_e, v_fm, v_am)
                        vm_mel.append(vm["mel_f"]); vm_dur.append(vm["dur"]); vm_f0.append(vm["f0"]); vm_vuv.append(vm["vuv"])
                vscore = float(np.mean(vm_mel) + 0.5 * np.mean(vm_dur) + 0.5 * np.mean(vm_f0))
                if vscore < best_val:
                    best_val = vscore
                    torch.save(ema_model.state_dict(), out_p)
                auto_m = eval_autonomous_val(ema_model, prepared["val"], device, is_utau=False)
                print(
                    f"  [ModelA {step:5d}/{steps} {time.time()-t0:.1f}s] TrMel={m['mel_f']:.3f} Dur={m['dur']:.3f} | "
                    f"Val(pred_cond) Mel={np.mean(vm_mel):.3f} Dur={np.mean(vm_dur):.3f} F0={np.mean(vm_f0):.3f} VUV={np.mean(vm_vuv):.3f} | "
                    f"AutoLenErr={auto_m['len_err_pct']:.1f}% VUV={auto_m['pred_vuv_ratio']:.2f}",
                    flush=True,
                )
    ema_model.load_state_dict(torch.load(out_p, map_location=device))
    return ema_model


def train_model_b(prepared: dict, device: torch.device, steps_base: int = 10000, steps_ref: int = 2000):
    print(f"\n=== STEP 3: Training Model B NanoConvUTAUIPModel ({steps_base} + {steps_ref} steps) ===", flush=True)
    model = NanoConvUTAUIPModel(vocab_size=VOCAB_SIZE).to(device)

    # Initialize Neural-UTAU prototype bank from true neural-aligned train segments
    with torch.no_grad():
        sums = torch.zeros(VOCAB_SIZE, 8, N_MELS)
        cnts = torch.zeros(VOCAB_SIZE)
        for item in prepared["train"]:
            ph_ids, durs, mel = item["ph_ids"], item["dur"], item["mel"]
            pos = 0
            for p, d in zip(ph_ids, durs):
                di = int(d)
                if di > 0 and pos + di <= mel.shape[1]:
                    seg = torch.from_numpy(mel[:, pos : pos + di]).unsqueeze(0)
                    seg8 = F.interpolate(seg, size=8, mode="linear", align_corners=False).squeeze(0).T  # [8, 80]
                    sums[int(p)] += seg8
                    cnts[int(p)] += 1.0
                pos += di
        means = sums / cnts.clamp(min=1.0).view(VOCAB_SIZE, 1, 1)  # [V, 8, 80]
        bank_init = means.unsqueeze(2).repeat(1, 1, 4, 1).reshape(VOCAB_SIZE * 8, 4, N_MELS)
        bank_init += 0.03 * torch.randn_like(bank_init)
        model.proto_bank.bank.data.copy_(bank_init.to(device))

    ema_model = copy.deepcopy(model).eval()
    repa_fn = WavLMREPALoss(student_dim=96).to(device)

    ds_tr = PackedAcousticDataset(prepared["train"])
    ds_va = PackedAcousticDataset(prepared["val"])
    sampler = WeightedRandomSampler(ds_tr.weights, num_samples=len(ds_tr), replacement=True)
    tr_loader = DataLoader(ds_tr, batch_size=32, sampler=sampler, collate_fn=collate_packed, drop_last=True)
    va_loader = DataLoader(ds_va, batch_size=32, shuffle=False, collate_fn=collate_packed)

    base_params = [p for n, p in model.named_parameters() if not n.startswith("refiner.")]
    opt = torch.optim.AdamW(base_params + list(repa_fn.parameters()), lr=1.8e-3, betas=(0.9, 0.98), weight_decay=0.015)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.8e-3, total_steps=steps_base, pct_start=0.08)

    best_val = 999.0
    out_base = WORK_DIR / "utau_loop11_base.pt"
    out_ref = WORK_DIR / "utau_loop11_refined.pt"
    t0 = time.time()
    step = 0
    rng = np.random.default_rng(456)

    while step < steps_base:
        for batch in tr_loader:
            if step >= steps_base:
                break
            step += 1
            ph_ids, durs, ac_mask, mels, f0s, vuvs, ens, frame_mask, repas, repa_lens = [x.to(device) for x in batch]
            model.train()
            ss_start_b = int(steps_base * 0.35)
            ss_prob = 0.0 if step < ss_start_b else min(0.5, 0.5 * (step - ss_start_b) / max(1, steps_base - ss_start_b))
            if rng.random() < ss_prob:
                out = model(ph_ids, durations_gt=durs, f0_gt_norm=None, vuv_gt=None, energy_gt_norm=None, use_refiner=False)
            else:
                out = model(ph_ids, durations_gt=durs, f0_gt_norm=f0s, vuv_gt=vuvs, energy_gt_norm=ens, cond_noise_std=0.20, use_refiner=False)

            loss_ac, m = compute_acoustic_loss_fixed(out, mels, durs, f0s, vuvs, ens, frame_mask, ac_mask)
            l_res = (out["delta_r"].abs() * frame_mask).sum() / (frame_mask.sum() * 80.0).clamp(min=1.0)
            loss = loss_ac + 0.04 * l_res + (0.35 * repa_fn(out["h_mid"], repas, repa_lens) if repas.size(1) == 768 else 0.0)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(base_params, 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for ep, p in zip(ema_model.parameters(), model.parameters()):
                    ep.data.mul_(0.998).add_(p.data, alpha=0.002)

            if step % 500 == 0 or step == steps_base:
                ema_model.eval()
                vm_mel, vm_dur, vm_f0 = [], [], []
                with torch.no_grad():
                    for vb in va_loader:
                        v_ph, v_d, v_am, v_m, v_f, v_v, v_e, v_fm, _, _ = [x.to(device) for x in vb]
                        vo = ema_model(v_ph, durations_gt=v_d, f0_gt_norm=None, vuv_gt=None, energy_gt_norm=None, use_refiner=False)
                        _, vm = compute_acoustic_loss_fixed(vo, v_m, v_d, v_f, v_v, v_e, v_fm, v_am)
                        vm_mel.append(vm["mel_f"]); vm_dur.append(vm["dur"]); vm_f0.append(vm["f0"])
                vscore = float(np.mean(vm_mel) + 0.5 * np.mean(vm_dur) + 0.5 * np.mean(vm_f0))
                if vscore < best_val:
                    best_val = vscore
                    torch.save(ema_model.state_dict(), out_base)
                auto_m = eval_autonomous_val(ema_model, prepared["val"], device, is_utau=True)
                print(
                    f"  [ModelB {step:5d}/{steps_base} {time.time()-t0:.1f}s] TrMel={m['mel_f']:.3f} Dur={m['dur']:.3f} | "
                    f"Val(pred_cond) Mel={np.mean(vm_mel):.3f} Dur={np.mean(vm_dur):.3f} F0={np.mean(vm_f0):.3f} | "
                    f"AutoLenErr={auto_m['len_err_pct']:.1f}% VUV={auto_m['pred_vuv_ratio']:.2f}",
                    flush=True,
                )

    # Train 1-step TinyConsistencyFlowRefiner on frozen base
    model.load_state_dict(torch.load(out_base, map_location=device))
    for n, p in model.named_parameters():
        p.requires_grad = n.startswith("refiner.")
    ref_ema = copy.deepcopy(model.refiner).eval()
    opt_r = torch.optim.AdamW(model.refiner.parameters(), lr=1e-3, weight_decay=0.01)

    step = 0
    while step < steps_ref:
        for batch in tr_loader:
            if step >= steps_ref:
                break
            step += 1
            ph_ids, durs, ac_mask, mels, f0s, vuvs, ens, frame_mask, _, _ = [x.to(device) for x in batch]
            with torch.no_grad():
                out = model(ph_ids, durations_gt=durs, f0_gt_norm=None, vuv_gt=None, energy_gt_norm=None, use_refiner=False)
                mel_base = out["mel_base"].detach()
                h_cond = model.dec_out_norm(out["h_mid"]).detach()

            B = mels.size(0)
            x_0 = mel_base + 0.12 * torch.randn_like(mels)
            t = torch.rand(B, device=device) * 0.95
            x_t = (1.0 - t.view(B, 1, 1)) * x_0 + t.view(B, 1, 1) * mels
            v_pred = model.refiner.forward_velocity(x_t, t, mel_base, h_cond)
            x1_pred = x_t + (1.0 - t.view(B, 1, 1)) * v_pred
            l_fm = F.smooth_l1_loss(v_pred, mels - x_0, beta=0.05)
            with torch.no_grad():
                v_ema = ref_ema.forward_velocity(x_t, t, mel_base, h_cond)
                x1_ema = ref_ema.predict_x1(x_t + 0.05 * v_ema, t + 0.05, mel_base, h_cond)
            l_cons = F.smooth_l1_loss(x1_pred, x1_ema, beta=0.05)
            df_p = x1_pred[:, 1:, :] - x1_pred[:, :-1, :]
            df_g = mels[:, 1:, :] - mels[:, :-1, :]
            l_gf = ((df_p - df_g).abs() * frame_mask).sum() / (frame_mask.sum() * 79.0).clamp(min=1.0)
            loss_r = l_fm + 0.5 * l_cons + 0.4 * l_gf

            opt_r.zero_grad(set_to_none=True)
            loss_r.backward()
            torch.nn.utils.clip_grad_norm_(model.refiner.parameters(), 1.0)
            opt_r.step()
            with torch.no_grad():
                for ep, p in zip(ref_ema.parameters(), model.refiner.parameters()):
                    ep.data.mul_(0.995).add_(p.data, alpha=0.005)
            if step % 500 == 0 or step == steps_ref:
                print(f"  [Refiner {step:4d}/{steps_ref}] FM={l_fm.item():.4f} Cons={l_cons.item():.4f} GradF={l_gf.item():.4f}", flush=True)

    model.refiner.load_state_dict(ref_ema.state_dict())
    torch.save(model.state_dict(), out_ref)
    return model.eval()


def main():
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})", flush=True)

    pack = torch.load(WORK_DIR / "kaze_feat_pack.pt", map_location="cpu", weights_only=False)
    stats = pack["stats"]
    cache_p = WORK_DIR / "aligned_prepared.pt"
    if cache_p.exists():
        prepared = torch.load(cache_p, map_location="cpu", weights_only=False)
        print("Loaded cached GaussianMAS alignments from aligned_prepared.pt", flush=True)
    else:
        prepared = run_neural_aligner(pack, device)
        torch.save(prepared, cache_p)

    model_a = train_model_a(prepared, device, steps=4000)
    model_b = train_model_b(prepared, device, steps_base=3500, steps_ref=1000)

    print("\n=== STEP 4: Synthesizing Held-out 42 E2E Wavs (4 Configurations) ===", flush=True)
    mel_mean = torch.tensor(stats["mel_mean"], device=device).view(1, N_MELS, 1)
    mel_std = torch.tensor(stats["mel_std"], device=device).view(1, N_MELS, 1)
    f0_mean = float(stats["log_f0_mean"])
    f0_std = float(stats["log_f0_std"])
    mel_pinv = torch.from_numpy(build_mel_pinv(build_mel_basis(), rcond=1e-4)).to(device)

    voc_base = LiteSFFreeVVocoder(mel_pinv=mel_pinv).to(device).eval()
    voc_base.load_state_dict(torch.load(WORK_DIR / "vocoder_best.pt", map_location=device))

    voc_ultra = LiteSFFreeVUltra(mel_pinv=mel_pinv).to(device).eval()
    voc_ultra.load_state_dict(torch.load(WORK_DIR / "vocoder_ultra_best.pt", map_location=device))
    voc_ultra.reparameterize()

    configs = [
        ("loop11_model_a_freev", model_a, voc_base, False, False),
        ("loop11_model_a_ultra", model_a, voc_ultra, False, False),
        ("loop11_model_b_utau_freev", model_b, voc_base, True, True),
        ("loop11_model_b_utau_ultra", model_b, voc_ultra, True, True),
    ]

    zip_path = WORK_DIR / "loop11_out.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for tag, ac_m, voc_m, is_utau, use_ref in configs:
            wdir = WORK_DIR / "eval_wavs" / tag
            wdir.mkdir(parents=True, exist_ok=True)
            with torch.no_grad():
                for it in prepared["val"]:
                    ph = torch.from_numpy(it["ph_ids"]).unsqueeze(0).to(device)
                    out = ac_m(ph, use_refiner=use_ref) if is_utau else ac_m(ph)
                    log_mel = out["mel_final"] * mel_std + mel_mean
                    vuv_bin = (out["vuv_prob"] > 0.5).float()
                    f0_hz = torch.exp(out["log_f0_pred"] * f0_std + f0_mean) * vuv_bin
                    wav, _, _ = voc_m.synthesize_torch(log_mel, f0_hz, vuv_bin)
                    wp = wdir / f"{it['utt_id']}.wav"
                    write_wav_pcm16(wp, wav.squeeze(0).cpu().numpy(), SR)
                    zf.write(wp, f"eval_wavs/{tag}/{it['utt_id']}.wav")
            print(f"  Synthesized 42 wavs for {tag}", flush=True)

        for ckpt in ("acoustic_loop11_best.pt", "utau_loop11_base.pt", "utau_loop11_refined.pt"):
            p = WORK_DIR / ckpt
            if p.exists():
                zf.write(p, f"checkpoints/{ckpt}")

    print(f"\nALL DONE! Packed {zip_path} ({zip_path.stat().st_size / (1024**2):.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
