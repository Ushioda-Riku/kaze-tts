import os
"""Loop 20A (remote-gpu): 2-NFE Reflow Distillation + Joint E2E GAN (CFM + KazeVocoderMicro/FreeV + SlimMPD/MRD + DAC7)."""
from __future__ import annotations

import copy
import json
import sys
import time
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
from kazetts.g2p import VOCAB_SIZE
from kazetts.acoustic_cfm import NanoConvCFMModel
from kazetts.vocoder import LiteSFFreeVVocoder, SlimMultiPeriodDiscriminator, SlimMultiResolutionDiscriminator
from kazetts.vocoder_micro import KazeVocoderMicro
from kazetts.losses import (
    MultiResSTFTLoss,
    feature_matching_loss,
    hinge_discriminator_loss,
    hinge_generator_loss,
    vuv_weighted_anti_wrapping_phase_loss,
)
from gpgpu_train_loop11 import PROSODY_IDS, PackedAcousticDataset, collate_packed
from gpgpu_train_loop13_micro_voc import DAC7ScaleMelLoss, read_wav_pcm16, write_wav_pcm16


def main():
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== LOOP 20A: CFM 2-NFE Reflow + Joint GAN on {torch.cuda.get_device_name(0)} ===", flush=True)

    pack = torch.load(WORK_DIR / "kaze_feat_pack.pt", map_location="cpu", weights_only=False)
    stats = pack["stats"]
    ctc_durs = json.loads((WORK_DIR / "ctc_alignments_424.json").read_text(encoding="utf-8"))
    ita_dir = WORK_DIR / "ita_data"

    mel_mean = np.array(stats["mel_mean"], dtype=np.float32)[:, None]
    mel_std = np.array(stats["mel_std"], dtype=np.float32)[:, None]
    mel_mean_t = torch.tensor(stats["mel_mean"], device=device).view(1, N_MELS, 1)
    mel_std_t = torch.tensor(stats["mel_std"], device=device).view(1, N_MELS, 1)
    f0_mean, f0_std = float(stats["log_f0_mean"]), float(stats["log_f0_std"])
    en_mean, en_std = float(stats["energy_mean"]), float(stats["energy_std"])

    wav_map = {}
    for sp in ("train", "val"):
        for l in (ita_dir / f"metadata_{sp}.jsonl").read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                wav_map[r["utt_id"]] = ita_dir / r["wav_rel"]

    prepared = {"train": [], "val": []}
    for sp in ("train", "val"):
        for r in pack[sp]:
            uid = r["utt_id"]
            ph_all = r["phoneme_ids"].astype(np.int64)
            dur = np.array(ctc_durs[uid], dtype=np.int64)
            mel_norm = ((r["log_mel"].astype(np.float32) - mel_mean) / mel_std).astype(np.float32)
            T = mel_norm.shape[1]
            ac_mask = np.array([0.0 if int(p) in PROSODY_IDS else 1.0 for p in ph_all], dtype=np.float32)
            wav = read_wav_pcm16(wav_map[uid])
            wav = np.pad(wav, (0, max(0, T * HOP_LENGTH - len(wav))))[: T * HOP_LENGTH]
            prepared[sp].append({
                "utt_id": uid,
                "subset": r["subset"],
                "style_id": 1 if r["subset"] == "emotion" else 0,
                "ph_ids": ph_all,
                "dur": dur,
                "ac_mask": ac_mask,
                "mel": mel_norm,
                "f0_norm": ((r["log_f0"].astype(np.float32) - f0_mean) / f0_std).astype(np.float32),
                "f0_hz": r["f0"].astype(np.float32)[:T],
                "vuv": r["vuv"].astype(np.float32),
                "en_norm": ((r["energy"].astype(np.float32) - en_mean) / en_std).astype(np.float32),
                "wav": wav,
                "repa": r["repa"],
            })

    def collate_j(batch):
        B = len(batch)
        max_p = max(len(x["ph_ids"]) for x in batch)
        max_t = max(x["mel"].shape[1] for x in batch)
        ph = torch.zeros((B, max_p), dtype=torch.long)
        st = torch.tensor([x["style_id"] for x in batch], dtype=torch.long)
        du = torch.zeros((B, max_p), dtype=torch.long)
        am = torch.zeros((B, max_p), dtype=torch.float32)
        mel = torch.zeros((B, N_MELS, max_t), dtype=torch.float32)
        f0n = torch.zeros((B, 1, max_t), dtype=torch.float32)
        f0h = torch.zeros((B, 1, max_t), dtype=torch.float32)
        vuv = torch.zeros((B, 1, max_t), dtype=torch.float32)
        en = torch.zeros((B, 1, max_t), dtype=torch.float32)
        fm = torch.zeros((B, 1, max_t), dtype=torch.float32)
        wav = torch.zeros((B, max_t * HOP_LENGTH), dtype=torch.float32)
        tl = torch.zeros((B,), dtype=torch.long)
        for b, x in enumerate(batch):
            pl, t = len(x["ph_ids"]), x["mel"].shape[1]
            ph[b, :pl] = torch.from_numpy(x["ph_ids"])
            du[b, :pl] = torch.from_numpy(x["dur"])
            am[b, :pl] = torch.from_numpy(x["ac_mask"])
            mel[b, :, :t] = torch.from_numpy(x["mel"])
            f0n[b, 0, :t] = torch.from_numpy(x["f0_norm"])
            f0h[b, 0, :t] = torch.from_numpy(x["f0_hz"])
            vuv[b, 0, :t] = torch.from_numpy(x["vuv"])
            en[b, 0, :t] = torch.from_numpy(x["en_norm"])
            fm[b, 0, :t] = 1.0
            wav[b, : t * HOP_LENGTH] = torch.from_numpy(x["wav"])
            tl[b] = t
        return ph, st, du, am, mel, f0n, f0h, vuv, en, fm, wav, tl

    ds_tr = PackedAcousticDataset(prepared["train"])
    loader = DataLoader(ds_tr, batch_size=16, sampler=WeightedRandomSampler(ds_tr.weights, len(ds_tr), replacement=True), collate_fn=collate_j, drop_last=True)

    # 1. Reflow 2-NFE Distillation (straighten velocity field)
    cfm = NanoConvCFMModel(vocab_size=VOCAB_SIZE, dropout=0.20).to(device)
    cfm.load_state_dict(torch.load(WORK_DIR / "acoustic_cfm_loop19_best.pt", map_location=device))
    teacher = copy.deepcopy(cfm).eval()
    for p in teacher.parameters():
        p.requires_grad = False

    # Freeze encoder & duration predictor during Reflow + Joint GAN
    for name, p in cfm.named_parameters():
        if name.startswith("dur_pred.") or name.startswith("emb.") or name.startswith("encoder."):
            p.requires_grad = False

    mel_pinv = torch.from_numpy(build_mel_pinv(build_mel_basis(), rcond=1e-4)).to(device)
    voc = KazeVocoderMicro(mel_pinv=mel_pinv, dim=112, n_layers=4, amp_rank=40, phase_rank=48).to(device)
    voc.load_state_dict(torch.load(WORK_DIR / "vocoder_micro_best.pt", map_location=device))

    ema_cfm = copy.deepcopy(cfm).eval()
    ema_voc = copy.deepcopy(voc).eval()

    mpd = SlimMultiPeriodDiscriminator().to(device)
    mrd = SlimMultiResolutionDiscriminator().to(device)
    mrstft = MultiResSTFTLoss().to(device)
    dac7 = DAC7ScaleMelLoss(SR).to(device)
    win = torch.hann_window(N_FFT, device=device)

    opt_g = torch.optim.AdamW([
        {"params": [p for p in cfm.parameters() if p.requires_grad], "lr": 1.0e-4, "weight_decay": 0.02},
        {"params": voc.parameters(), "lr": 2.0e-4, "weight_decay": 0.01},
    ], betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(list(mpd.parameters()) + list(mrd.parameters()), lr=2.0e-4, betas=(0.8, 0.99))

    steps = 1500
    seg_f = 48
    noise_sigma = 0.667
    t0 = time.time()
    step = 0
    while step < steps:
        for batch in loader:
            if step >= steps:
                break
            step += 1
            ph, st, du, am, mel, f0n, f0h, vuv, en, fm, wav, tl = [x.to(device) for x in batch]
            B = ph.size(0)
            cfm.train(); voc.train(); mpd.train(); mrd.train()

            # 2-step differentiable Euler CFM from predicted F0/VUV/Energy -> end-to-end Mel!
            ad = cfm.encode_and_adapt(ph, style_ids=st, durations_gt=du, f0_gt_norm=None, vuv_gt=None, energy_gt_norm=None)
            mu = ad["mu_mel"]
            h_cond = ad["h_cond"]
            x0 = mu + noise_sigma * torch.randn_like(mu)

            # Teacher 4-NFE target for trajectory straightening
            with torch.no_grad():
                xt_t = x0.clone()
                for s_i in range(4):
                    tv = torch.full((B,), s_i * 0.25, device=device)
                    vt, _ = teacher.forward_velocity(xt_t, tv, mu.detach(), h_cond.detach())
                    xt_t = xt_t + 0.25 * vt
                x1_teacher = xt_t

            # Differentiable 2-NFE student path
            v0, _ = cfm.forward_velocity(x0, torch.zeros(B, device=device), mu, h_cond)
            x_mid = x0 + 0.5 * v0
            v1, _ = cfm.forward_velocity(x_mid, torch.full((B,), 0.5, device=device), mu, h_cond)
            mel_pred_norm = x_mid + 0.5 * v1
            pred_log_mel = mel_pred_norm * mel_std_t + mel_mean_t

            # Random waveform slice for Joint GAN + DAC7 + Phase
            mel_s = torch.zeros((B, N_MELS, seg_f), device=device)
            f0_s = torch.zeros((B, 1, seg_f), device=device)
            vuv_s = torch.zeros((B, 1, seg_f), device=device)
            wav_s = torch.zeros((B, seg_f * HOP_LENGTH), device=device)
            for b in range(B):
                t_len = int(tl[b].item())
                if t_len > seg_f:
                    s_idx = int(torch.randint(0, t_len - seg_f, (1,)).item())
                    mel_s[b] = pred_log_mel[b, :, s_idx : s_idx + seg_f]
                    f0_s[b] = f0h[b, :, s_idx : s_idx + seg_f]
                    vuv_s[b] = vuv[b, :, s_idx : s_idx + seg_f]
                    wav_s[b] = wav[b, s_idx * HOP_LENGTH : (s_idx + seg_f) * HOP_LENGTH]
                else:
                    mel_s[b, :, :t_len] = pred_log_mel[b, :, :t_len]
                    f0_s[b, :, :t_len] = f0h[b, :, :t_len]
                    vuv_s[b, :, :t_len] = vuv[b, :, :t_len]
                    wav_s[b, : t_len * HOP_LENGTH] = wav[b, : t_len * HOP_LENGTH]

            n_re = torch.randn((B, 513, seg_f), device=device)
            n_im = torch.randn((B, 513, seg_f), device=device)
            wav_hat, s_re, s_im = voc.synthesize_torch(mel_s, f0_s, vuv_s, n_re, n_im)

            d_val = 0.0
            if step > 150:
                opt_d.zero_grad(set_to_none=True)
                yr, yg = wav_s.unsqueeze(1), wav_hat.detach().unsqueeze(1)
                mpdr, mpdg, _, _ = mpd(yr, yg)
                mrdr, mrdg, _, _ = mrd(yr, yg)
                loss_d = hinge_discriminator_loss(mpdr, mpdg) + hinge_discriminator_loss(mrdr, mrdg)
                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(list(mpd.parameters()) + list(mrd.parameters()), 1.0)
                opt_d.step()
                d_val = float(loss_d.item())

            opt_g.zero_grad(set_to_none=True)
            stft_gt = torch.stft(wav_s, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT, window=win, center=True, return_complex=True)[..., :seg_f]
            l_mr = mrstft(wav_hat, wav_s)
            l_dac = dac7(wav_hat, wav_s)
            l_ph = vuv_weighted_anti_wrapping_phase_loss(stft_gt.real, stft_gt.imag, s_re, s_im, vuv_s)
            f_denom = (fm.sum() * N_MELS).clamp(min=1.0)
            l_reflow = ((mel_pred_norm - (0.5 * mel + 0.5 * x1_teacher)).abs() * fm).sum() / f_denom

            loss_g = 12.0 * l_mr + 18.0 * l_dac + 6.0 * l_ph + 8.0 * l_reflow
            if step > 150:
                yr, yg = wav_s.unsqueeze(1), wav_hat.unsqueeze(1)
                _, mpdg, fmpr, fmpg = mpd(yr, yg)
                _, mrdg, fmrr, fmrg = mrd(yr, yg)
                loss_g = loss_g + 2.0 * (hinge_generator_loss(mpdg) + hinge_generator_loss(mrdg)) + 5.0 * (feature_matching_loss(fmpr, fmpg) + feature_matching_loss(fmrr, fmrg))

            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(list(cfm.parameters()) + list(voc.parameters()), 1.0)
            opt_g.step()

            with torch.no_grad():
                for ep, p in zip(ema_cfm.parameters(), cfm.parameters()):
                    ep.data.mul_(0.998).add_(p.data, alpha=0.002)
                for ep, p in zip(ema_voc.parameters(), voc.parameters()):
                    ep.data.mul_(0.998).add_(p.data, alpha=0.002)
            if step % 300 == 0 or step == steps:
                print(f"  [Loop20-JointCFM {step:4d}/{steps} {time.time()-t0:.1f}s] MR={l_mr.item():.3f} DAC7={l_dac.item():.3f} Reflow={l_reflow.item():.3f} D={d_val:.3f}", flush=True)

    ema_voc.reparameterize()
    torch.save(ema_cfm.state_dict(), WORK_DIR / "acoustic_cfm_loop20_best.pt")
    torch.save(ema_voc.state_dict(), WORK_DIR / "vocoder_micro_loop20_best.pt")

    ema_cfm.eval(); ema_voc.eval()
    wdir = WORK_DIR / "eval_wavs/loop20_joint_cfm2_micro"
    wdir.mkdir(parents=True, exist_ok=True)
    zip_p = WORK_DIR / "loop20_joint_out.zip"
    with zipfile.ZipFile(zip_p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        torch.manual_seed(42)
        with torch.no_grad():
            for it in prepared["val"]:
                ph = torch.from_numpy(it["ph_ids"]).unsqueeze(0).to(device)
                st = torch.tensor([it["style_id"]], dtype=torch.long, device=device)
                out = ema_cfm.sample_euler(ph, style_ids=st, n_steps=2, noise_scale=noise_sigma)
                log_mel = out["mel_final"] * mel_std_t + mel_mean_t
                vuv_bin = (out["vuv_prob"] > 0.5).float()
                f0_hz = torch.exp(out["log_f0_pred"] * f0_std + f0_mean) * vuv_bin
                wav, _, _ = ema_voc.synthesize_torch(log_mel, f0_hz, vuv_bin)
                wp = wdir / f"{it['utt_id']}.wav"
                write_wav_pcm16(wp, wav.squeeze(0).cpu().numpy(), SR)
                zf.write(wp, f"eval_wavs/loop20_joint_cfm2_micro/{it['utt_id']}.wav")
        zf.write(WORK_DIR / "acoustic_cfm_loop20_best.pt", "checkpoints/acoustic_cfm_loop20_best.pt")
        zf.write(WORK_DIR / "vocoder_micro_loop20_best.pt", "checkpoints/vocoder_micro_loop20_best.pt")
    print(f"ALL DONE Loop 20A! Packed {zip_p} ({zip_p.stat().st_size/(1024**2):.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
