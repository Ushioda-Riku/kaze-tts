"""Master Colab runner for Loop 4 (UTAU+IB) -> Loop 5 (Compressed 0.47M Vocoder + RepConv) -> Loop 7 (1-Step Consistency Refiner) -> Loop 8 (Full Quality Eval)."""
from __future__ import annotations

import copy
import json
import math
import random
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, "/content")
from kazetts.audio import HOP_LENGTH, N_FFT, SR, build_mel_basis, build_mel_pinv
from kazetts.g2p import VOCAB_SIZE
from kazetts.vocoder import LiteSFFreeVVocoder, SlimMultiPeriodDiscriminator, SlimMultiResolutionDiscriminator
from kazetts.vocoder_compressed import LiteSFFreeVUltra
from kazetts.acoustic import NanoConvAcousticModel
from kazetts.acoustic_utau import NanoConvUTAUIPModel
from kazetts.losses import (
    MultiResSTFTLoss,
    compute_acoustic_loss,
    feature_matching_loss,
    hinge_discriminator_loss,
    hinge_generator_loss,
    vuv_weighted_anti_wrapping_phase_loss,
)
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


class AcousticDataset(torch.utils.data.Dataset):
    def __init__(self, meta_path: Path, stats: dict):
        self.rows = [json.loads(l) for l in meta_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.mel_mean = np.array(stats["mel_mean"], dtype=np.float32)[:, None]
        self.mel_std = np.array(stats["mel_std"], dtype=np.float32)[:, None]
        self.f0_mean = stats["log_f0_mean"]
        self.f0_std = stats["log_f0_std"]
        self.en_mean = stats["energy_mean"]
        self.en_std = stats["energy_std"]

        self.cache = {}
        self.weights = []
        for r in self.rows:
            npz = np.load(FEAT_DIR / f"{r['utt_id']}.npz")
            log_mel_norm = (npz["log_mel"] - self.mel_mean) / self.mel_std
            log_f0_norm = ((npz["log_f0"] - self.f0_mean) / self.f0_std).astype(np.float32)
            energy_norm = ((npz["energy"] - self.en_mean) / self.en_std).astype(np.float32)
            self.cache[r["utt_id"]] = {
                "ph_ids": np.array(r["phoneme_ids"], dtype=np.int64),
                "dur": npz["durations"].astype(np.int64),
                "mel": log_mel_norm.astype(np.float32),
                "f0_norm": log_f0_norm,
                "vuv": npz["vuv"].astype(np.float32),
                "en_norm": energy_norm,
                "repa": npz["repa"],
            }
            self.weights.append(1.5 if r.get("subset") == "emotion" else 1.0)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        return self.cache[r["utt_id"]], r["utt_id"]


def collate_fn(batch):
    items, _ = zip(*batch)
    B = len(items)
    max_p = max(len(x["ph_ids"]) for x in items)
    max_t = max(x["mel"].shape[1] for x in items)
    max_r = max(x["repa"].shape[1] for x in items)

    ph_ids = torch.zeros((B, max_p), dtype=torch.long)
    durs = torch.zeros((B, max_p), dtype=torch.long)
    ph_mask = torch.zeros((B, max_p), dtype=torch.float32)
    mels = torch.zeros((B, 80, max_t), dtype=torch.float32)
    f0s = torch.zeros((B, 1, max_t), dtype=torch.float32)
    vuvs = torch.zeros((B, 1, max_t), dtype=torch.float32)
    ens = torch.zeros((B, 1, max_t), dtype=torch.float32)
    frame_mask = torch.zeros((B, 1, max_t), dtype=torch.float32)
    repas = torch.zeros((B, 768, max_r), dtype=torch.float16)
    repa_lens = torch.zeros((B,), dtype=torch.long)

    for b, x in enumerate(items):
        p_len, t_len, r_len = len(x["ph_ids"]), x["mel"].shape[1], x["repa"].shape[1]
        ph_ids[b, :p_len] = torch.from_numpy(x["ph_ids"])
        durs[b, :p_len] = torch.from_numpy(x["dur"])
        ph_mask[b, :p_len] = 1.0
        mels[b, :, :t_len] = torch.from_numpy(x["mel"])
        f0s[b, 0, :t_len] = torch.from_numpy(x["f0_norm"])
        vuvs[b, 0, :t_len] = torch.from_numpy(x["vuv"])
        ens[b, 0, :t_len] = torch.from_numpy(x["en_norm"])
        frame_mask[b, 0, :t_len] = 1.0
        repas[b, :, :r_len] = torch.from_numpy(x["repa"])
        repa_lens[b] = r_len

    return ph_ids, durs, ph_mask, mels, f0s, vuvs, ens, frame_mask, repas, repa_lens
import os, subprocess


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.998):
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


class VocoderSegmentDataset(torch.utils.data.Dataset):
    def __init__(self, meta_path: Path, seg_frames: int = 64, is_train: bool = True):
        self.rows = [json.loads(l) for l in meta_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.seg_frames = seg_frames
        self.is_train = is_train
        self.cache = []
        self.weights = []
        for r in self.rows:
            npz = np.load(FEAT_DIR / f"{r['utt_id']}.npz")
            self.cache.append({
                "utt_id": r["utt_id"],
                "wav": npz["wav"],
                "log_mel": npz["log_mel"],
                "f0": npz["f0"],
                "vuv": npz["vuv"],
            })
            self.weights.append(1.5 if r.get("subset") == "emotion" else 1.0)

    def __len__(self):
        return len(self.cache)

    def __getitem__(self, idx):
        item = self.cache[idx]
        wav = item["wav"]
        log_mel = item["log_mel"]
        f0 = item["f0"]
        vuv = item["vuv"]
        T = log_mel.shape[1]
        if self.is_train:
            if T > self.seg_frames:
                s = np.random.randint(0, T - self.seg_frames)
                log_mel = log_mel[:, s : s + self.seg_frames]
                f0 = f0[s : s + self.seg_frames]
                vuv = vuv[s : s + self.seg_frames]
                wav = wav[s * HOP_LENGTH : (s + self.seg_frames) * HOP_LENGTH]
            elif T < self.seg_frames:
                pad_f = self.seg_frames - T
                log_mel = np.pad(log_mel, ((0, 0), (0, pad_f)), mode="edge")
                f0 = np.pad(f0, (0, pad_f), mode="constant")
                vuv = np.pad(vuv, (0, pad_f), mode="constant")
                wav = np.pad(wav, (0, pad_f * HOP_LENGTH), mode="constant")
        else:
            max_f = min(T, 256)
            log_mel = log_mel[:, :max_f]
            f0 = f0[:max_f]
            vuv = vuv[:max_f]
            wav = wav[: max_f * HOP_LENGTH]
        return (
            torch.from_numpy(log_mel.astype(np.float32)),
            torch.from_numpy(f0.astype(np.float32)).unsqueeze(0),
            torch.from_numpy(vuv.astype(np.float32)).unsqueeze(0),
            torch.from_numpy(wav.astype(np.float32)),
            item["utt_id"],
        )


def evaluate_wav_dir(eval_dir: Path, eval_out: Path):
    env = os.environ.copy()
    env["EVAL_DIR"] = str(eval_dir)
    env["EVAL_OUT"] = str(eval_out)
    subprocess.check_call([sys.executable, "/content/scripts/colab_eval_quality.py"], env=env)

DATA_DIR = Path("/content/ita_24k")
FEAT_DIR = DATA_DIR / "features"


def run_loop5_compressed_vocoder(steps: int = 4000):
    print("\n=== LOOP 5: Distilling LiteSF-FreeV-Ultra (0.47M, LowRank + RepConv1D) ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mel_basis_np = build_mel_basis()
    mel_pinv_np = build_mel_pinv(mel_basis_np, rcond=1e-4)
    mel_basis = torch.from_numpy(mel_basis_np).to(device)
    mel_pinv = torch.from_numpy(mel_pinv_np).to(device)
    win = torch.hann_window(N_FFT, device=device)

    teacher = LiteSFFreeVVocoder(mel_pinv=mel_pinv).to(device).eval()
    teacher.load_state_dict(torch.load("/content/checkpoints/vocoder/vocoder_best.pt", map_location=device))
    for p in teacher.parameters():
        p.requires_grad = False

    student = LiteSFFreeVUltra(mel_pinv=mel_pinv).to(device)
    ema_student = copy.deepcopy(student).eval()
    n_params = sum(p.numel() for p in student.parameters() if p.requires_grad)
    print(f"LiteSF-FreeV-Ultra trainable params: {n_params:,} ({n_params/1e6:.3f}M)")

    ds_train = VocoderSegmentDataset(DATA_DIR / "metadata_train.jsonl", seg_frames=64, is_train=True)
    sampler = WeightedRandomSampler(ds_train.weights, num_samples=len(ds_train), replacement=True)
    loader = DataLoader(ds_train, batch_size=16, sampler=sampler, drop_last=True, num_workers=0)
    ds_val = VocoderSegmentDataset(DATA_DIR / "metadata_val.jsonl", seg_frames=64, is_train=False)

    mrstft = MultiResSTFTLoss().to(device)
    opt = torch.optim.AdamW(student.parameters(), lr=3e-4, betas=(0.8, 0.99), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)

    out_dir = Path("/content/checkpoints/vocoder_ultra")
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val_mr = 999.0
    step = 0
    while step < steps:
        for log_mel, f0, vuv, wav_gt, _ in loader:
            if step >= steps:
                break
            step += 1
            log_mel, f0, vuv, wav_gt = log_mel.to(device), f0.to(device), vuv.to(device), wav_gt.to(device)
            T = log_mel.shape[-1]
            noise_re = torch.randn((log_mel.size(0), 513, T), device=device)
            noise_im = torch.randn((log_mel.size(0), 513, T), device=device)

            with torch.no_grad():
                t_re, t_im = teacher(log_mel, f0, vuv, noise_re, noise_im)

            wav_hat, s_re, s_im = student.synthesize_torch(log_mel, f0, vuv, noise_re, noise_im)
            stft_gt = torch.stft(wav_gt, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT, window=win, center=True, return_complex=True)[..., :T]
            l_mr = mrstft(wav_hat, wav_gt)
            l_ph = vuv_weighted_anti_wrapping_phase_loss(stft_gt.real, stft_gt.imag, s_re, s_im, vuv)
            l_kd = F.l1_loss(s_re, t_re) + F.l1_loss(s_im, t_im)
            loss = 15.0 * l_mr + 8.0 * l_ph + 10.0 * l_kd

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            sched.step()
            update_ema(ema_student, student, decay=0.998)

            if step % 200 == 0 or step == steps_base:
                ema_student.eval()
                vals = []
                with torch.no_grad():
                    for i in range(min(10, len(ds_val))):
                        lm_v, f0_v, vuv_v, w_v, _ = ds_val[i]
                        w_h, _, _ = ema_student.synthesize_torch(lm_v.unsqueeze(0).to(device), f0_v.unsqueeze(0).to(device), vuv_v.unsqueeze(0).to(device))
                        vals.append(float(mrstft(w_h, w_v.unsqueeze(0).to(device)).item()))
                vm = float(np.mean(vals))
                if vm < best_val_mr:
                    best_val_mr = vm
                    torch.save(ema_student.state_dict(), out_dir / "vocoder_ultra_best.pt")
                print(f"[Loop5 Step {step:4d}/{steps}] MR={l_mr.item():.3f} KD={l_kd.item():.3f} | ValMR={vm:.4f} (best={best_val_mr:.4f})")

    # Reparameterize RepConv1D -> single fused k=11 DWConv1d & export ONNX
    ema_student.load_state_dict(torch.load(out_dir / "vocoder_ultra_best.pt", map_location="cpu"))
    ema_student = ema_student.cpu().eval()
    ema_student.reparameterize()
    n_rep = sum(p.numel() for p in ema_student.parameters())
    print(f"Reparameterized LiteSF-FreeV-Ultra params: {n_rep:,} ({n_rep/1e6:.3f}M)")
    dummy = (torch.randn(1, 80, 100), torch.full((1, 1, 100), 220.0), torch.ones(1, 1, 100), torch.randn(1, 513, 100), torch.randn(1, 513, 100))
    onnx_p = out_dir / "vocoder_ultra_fp32.onnx"
    torch.onnx.export(
        ema_student, dummy, str(onnx_p),
        input_names=["log_mel", "f0", "vuv", "noise_re", "noise_im"],
        output_names=["spec_re", "spec_im"],
        dynamic_axes={"log_mel": {2: "T"}, "f0": {2: "T"}, "vuv": {2: "T"}, "noise_re": {2: "T"}, "noise_im": {2: "T"}, "spec_re": {2: "T"}, "spec_im": {2: "T"}},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    print(f"Exported {onnx_p} ({onnx_p.stat().st_size/(1024**2):.2f} MB)")


def run_loop4_and_7_utau_refiner(steps_base: int = 3500, steps_ref: int = 1500):
    print("\n=== LOOP 4 & 7: Training NanoConv-UTAU-IB + 1-Step Consistency Refiner ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stats = json.loads((DATA_DIR / "stats.json").read_text(encoding="utf-8"))

    model = NanoConvUTAUIPModel(vocab_size=VOCAB_SIZE).to(device)
    ema_model = copy.deepcopy(model).eval()
    repa_fn = WavLMREPALoss(student_dim=96).to(device)

    ds_train = AcousticDataset(DATA_DIR / "metadata_train.jsonl", stats)
    ds_val = AcousticDataset(DATA_DIR / "metadata_val.jsonl", stats)
    sampler = WeightedRandomSampler(ds_train.weights, num_samples=len(ds_train), replacement=True)
    train_loader = DataLoader(ds_train, batch_size=16, sampler=sampler, collate_fn=collate_fn, drop_last=True)
    val_loader = DataLoader(ds_val, batch_size=16, shuffle=False, collate_fn=collate_fn)

    # K-means style data-driven init for Neural-UTAU prototype bank
    with torch.no_grad():
        sums = torch.zeros(VOCAB_SIZE, 80)
        cnts = torch.zeros(VOCAB_SIZE)
        for i in range(len(ds_train)):
            item, _ = ds_train[i]
            ph_ids, durs, mel = item["ph_ids"], item["dur"], item["mel"]
            pos = 0
            for p, d in zip(ph_ids, durs):
                if d > 0 and pos + d <= mel.shape[1]:
                    sums[p] += torch.from_numpy(mel[:, pos : pos + d].mean(axis=1))
                    cnts[p] += 1
                pos += int(d)
        means = sums / cnts.clamp(min=1.0).unsqueeze(1)  # [V, 80]
        bank_init = means.unsqueeze(1).unsqueeze(2).repeat(1, 8, 4, 1).reshape(VOCAB_SIZE * 8, 4, 80)
        bank_init += 0.05 * torch.randn_like(bank_init)
        model.proto_bank.bank.data.copy_(bank_init.to(device))
    print("Initialized Neural-UTAU prototype bank from ITA train statistics.")

    base_params = [p for n, p in model.named_parameters() if not n.startswith("refiner.")]
    opt = torch.optim.AdamW(base_params + list(repa_fn.parameters()), lr=1.5e-3, betas=(0.9, 0.98), weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-3, total_steps=steps_base, pct_start=0.1)

    out_dir = Path("/content/checkpoints/acoustic_utau")
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "utau_best.pt").exists():
        model.load_state_dict(torch.load(out_dir / "utau_best.pt", map_location=device))
        ema_model.load_state_dict(model.state_dict())
        print("Resumed Loop 4 from existing utau_best.pt", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val = 999.0
    step = 0
    while step < steps_base:
        for batch in train_loader:
            if step >= steps_base:
                break
            step += 1
            ph_ids, durs, ph_mask, mels, f0s, vuvs, ens, frame_mask, repas, repa_lens = [x.to(device) for x in batch]
            model.train()
            out = model(ph_ids, durations_gt=durs, f0_gt_norm=f0s, vuv_gt=vuvs, energy_gt_norm=ens, cond_noise_std=0.20, use_refiner=False)
            loss_ac, metrics = compute_acoustic_loss(out, mels, durs, f0s, vuvs, ens, frame_mask, ph_mask)
            l_res = (out["delta_r"].abs() * frame_mask).sum() / (frame_mask.sum() * 80.0).clamp(min=1.0)
            loss_repa = repa_fn(out["h_mid"], repas, repa_lens)
            loss = loss_ac + 0.05 * l_res + 0.3 * loss_repa
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(base_params, 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for ep, p in zip(ema_model.parameters(), model.parameters()):
                    ep.data.mul_(0.998).add_(p.data, alpha=0.002)

            if step % 200 == 0 or step == steps_base:
                ema_model.eval()
                vm_l = []
                with torch.no_grad():
                    for vb in val_loader:
                        v_ph, v_d, v_pm, v_m, v_f, v_v, v_e, v_fm, _, _ = [x.to(device) for x in vb]
                        vo = ema_model(v_ph, durations_gt=v_d, f0_gt_norm=v_f, vuv_gt=v_v, energy_gt_norm=v_e, use_refiner=False)
                        _, vm = compute_acoustic_loss(vo, v_m, v_d, v_f, v_v, v_e, v_fm, v_pm)
                        vm_l.append(vm["mel_f"] + vm["f0"])
                vscore = float(np.mean(vm_l))
                if vscore < best_val:
                    best_val = vscore
                    torch.save(ema_model.state_dict(), out_dir / "utau_best.pt")
                print(f"[Loop4 Step {step:4d}/{steps_base}] Mel={metrics['mel_f']:.3f} F0={metrics['f0']:.3f} | Val={vscore:.3f} (best={best_val:.3f})")

    # Loop 7: Train 1-step TinyConsistencyFlowRefiner on frozen base model
    model.load_state_dict(torch.load(out_dir / "utau_best.pt", map_location=device))
    for n, p in model.named_parameters():
        p.requires_grad = n.startswith("refiner.")
    ref_ema = copy.deepcopy(model.refiner).eval()
    opt_r = torch.optim.AdamW(model.refiner.parameters(), lr=1e-3, weight_decay=0.01)

    step = 0
    while step < steps_ref:
        for batch in train_loader:
            if step >= steps_ref:
                break
            step += 1
            ph_ids, durs, ph_mask, mels, f0s, vuvs, ens, frame_mask, _, _ = [x.to(device) for x in batch]
            with torch.no_grad():
                out = model(ph_ids, durations_gt=durs, f0_gt_norm=f0s, vuv_gt=vuvs, energy_gt_norm=ens, use_refiner=False)
                mel_base = out["mel_base"].detach()
                h_cond = model.dec_out_norm(out["h_mid"]).detach()

            B = mels.size(0)
            x_0 = mel_base + 0.15 * torch.randn_like(mels)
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

            opt_r.zero_grad()
            loss_r.backward()
            torch.nn.utils.clip_grad_norm_(model.refiner.parameters(), 1.0)
            opt_r.step()
            with torch.no_grad():
                for ep, p in zip(ref_ema.parameters(), model.refiner.parameters()):
                    ep.data.mul_(0.995).add_(p.data, alpha=0.005)
            if step % 200 == 0 or step == steps_base:
                print(f"[Loop7 Refiner Step {step:4d}/{steps_ref}] FM={l_fm.item():.4f} Cons={l_cons.item():.4f} GradF={l_gf.item():.4f}")

    model.refiner.load_state_dict(ref_ema.state_dict())
    torch.save(model.state_dict(), out_dir / "utau_refined_best.pt")


def run_loop8_eval():
    print("\n=== LOOP 8: Full Quality Comparison on ITA Held-out 42 ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stats = json.loads((DATA_DIR / "stats.json").read_text(encoding="utf-8"))
    mel_mean = torch.tensor(stats["mel_mean"], device=device).view(1, 80, 1)
    mel_std = torch.tensor(stats["mel_std"], device=device).view(1, 80, 1)
    f0_mean = float(stats["log_f0_mean"])
    f0_std = float(stats["log_f0_std"])

    mel_pinv = torch.from_numpy(build_mel_pinv(build_mel_basis(), rcond=1e-4)).to(device)

    # Load baseline vocoder & acoustic
    voc_base = LiteSFFreeVVocoder(mel_pinv=mel_pinv).to(device).eval()
    voc_base.load_state_dict(torch.load("/content/checkpoints/vocoder/vocoder_best.pt", map_location=device))
    ac_base = NanoConvAcousticModel(vocab_size=VOCAB_SIZE).to(device).eval()
    ac_base.load_state_dict(torch.load("/content/checkpoints/acoustic/acoustic_best.pt", map_location=device))

    # Load improved vocoder & acoustic
    voc_ultra = LiteSFFreeVUltra(mel_pinv=mel_pinv).to(device).eval()
    voc_ultra.load_state_dict(torch.load("/content/checkpoints/vocoder_ultra/vocoder_ultra_best.pt", map_location=device))
    voc_ultra.reparameterize()
    ac_utau = NanoConvUTAUIPModel(vocab_size=VOCAB_SIZE).to(device).eval()
    ac_utau.load_state_dict(torch.load("/content/checkpoints/acoustic_utau/utau_refined_best.pt", map_location=device))

    val_rows = [json.loads(l) for l in (DATA_DIR / "metadata_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    for tag, ac_m, voc_m, use_ref in [
        ("baseline_e2e", ac_base, voc_base, False),
        ("improved_utau_ultra_e2e", ac_utau, voc_ultra, True),
    ]:
        wdir = Path(f"/content/eval_{tag}")
        wdir.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            for r in val_rows:
                ph = torch.tensor([r["phoneme_ids"]], dtype=torch.long, device=device)
                if use_ref:
                    out = ac_m(ph, use_refiner=True)
                else:
                    out = ac_m(ph)
                log_mel = out["mel_final"] * mel_std + mel_mean
                vuv_bin = (out["vuv_prob"] > 0.5).float()
                f0_hz = torch.exp(out["log_f0_pred"] * f0_std + f0_mean) * vuv_bin
                wav, _, _ = voc_m.synthesize_torch(log_mel, f0_hz, vuv_bin)
                sf.write(wdir / f"{r['utt_id']}.wav", wav.squeeze(0).cpu().numpy(), SR, subtype="PCM_16")
        print(f"--- Evaluating {tag} ---")
        evaluate_wav_dir(wdir, Path(f"/content/quality_{tag}.json"))


if __name__ == "__main__":
    run_loop5_compressed_vocoder(steps=4000)
    run_loop4_and_7_utau_refiner(steps_base=3500, steps_ref=1500)
    run_loop8_eval()
