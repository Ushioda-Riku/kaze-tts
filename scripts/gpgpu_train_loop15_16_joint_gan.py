import os
"""Loop 15 & 16: E2E Joint Fine-tuning (Acoustic + Vocoder Gradient-Connected) with SlimMPD + SlimMRD GAN + 7-Scale DAC Mel.

Implements SA-10 (Joint FT: Asymmetric LR 0.2x Acoustic / 1.0x Vocoder, Dual-Window 0.64s GAN slice + Acoustic Anchor)
and SA-5 (Feature Noise + Strong Regularization) to simultaneously boost UTMOS (1.33 -> 2.3+) and lower Kana CER!
"""
from __future__ import annotations

import copy
import json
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
from kazetts.g2p import VOCAB_SIZE
from kazetts.acoustic import NanoConvAcousticModel
from kazetts.vocoder import (
    LiteSFFreeVVocoder,
    SlimMultiPeriodDiscriminator,
    SlimMultiResolutionDiscriminator,
)
from kazetts.vocoder_micro import KazeVocoderMicro
from kazetts.losses import (
    MultiResSTFTLoss,
    feature_matching_loss,
    hinge_discriminator_loss,
    hinge_generator_loss,
    vuv_weighted_anti_wrapping_phase_loss,
)
from gpgpu_train_loop13_micro_voc import DAC7ScaleMelLoss, read_wav_pcm16, write_wav_pcm16


class JointE2EDataset(torch.utils.data.Dataset):
    def __init__(self, items: list[dict]):
        self.items = items
        self.weights = [1.5 if it["subset"] == "emotion" else 1.0 for it in items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def collate_joint(batch):
    B = len(batch)
    max_p = max(len(x["ph_ids"]) for x in batch)
    max_t = max(x["mel_norm"].shape[1] for x in batch)
    ph_ids = torch.zeros((B, max_p), dtype=torch.long)
    durs = torch.zeros((B, max_p), dtype=torch.long)
    ac_mask = torch.zeros((B, max_p), dtype=torch.float32)
    mels = torch.zeros((B, N_MELS, max_t), dtype=torch.float32)
    f0s_norm = torch.zeros((B, 1, max_t), dtype=torch.float32)
    f0s_hz = torch.zeros((B, 1, max_t), dtype=torch.float32)
    vuvs = torch.zeros((B, 1, max_t), dtype=torch.float32)
    ens = torch.zeros((B, 1, max_t), dtype=torch.float32)
    f_mask = torch.zeros((B, 1, max_t), dtype=torch.float32)
    wavs = torch.zeros((B, max_t * HOP_LENGTH), dtype=torch.float32)
    t_lens = torch.zeros((B,), dtype=torch.long)

    for b, x in enumerate(batch):
        pl, tl = len(x["ph_ids"]), x["mel_norm"].shape[1]
        ph_ids[b, :pl] = torch.from_numpy(x["ph_ids"])
        durs[b, :pl] = torch.from_numpy(x["dur"])
        ac_mask[b, :pl] = torch.from_numpy(x["ac_mask"])
        mels[b, :, :tl] = torch.from_numpy(x["mel_norm"])
        f0s_norm[b, 0, :tl] = torch.from_numpy(x["f0_norm"])
        f0s_hz[b, 0, :tl] = torch.from_numpy(x["f0_hz"])
        vuvs[b, 0, :tl] = torch.from_numpy(x["vuv"])
        ens[b, 0, :tl] = torch.from_numpy(x["en_norm"])
        f_mask[b, 0, :tl] = 1.0
        wlen = min(len(x["wav"]), tl * HOP_LENGTH)
        wavs[b, :wlen] = torch.from_numpy(x["wav"][:wlen])
        t_lens[b] = tl
    return ph_ids, durs, ac_mask, mels, f0s_norm, f0s_hz, vuvs, ens, f_mask, wavs, t_lens


def main():
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pack = torch.load(WORK_DIR / "kaze_feat_pack.pt", map_location="cpu", weights_only=False)
    stats = pack["stats"]
    prepared = torch.load(WORK_DIR / "aligned_prepared.pt", map_location="cpu", weights_only=False)
    ita_dir = WORK_DIR / "ita_data"

    wav_map = {}
    for sp in ("train", "val"):
        for l in (ita_dir / f"metadata_{sp}.jsonl").read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                wav_map[r["utt_id"]] = ita_dir / r["wav_rel"]
    raw_lookup = {r["utt_id"]: r for sp in ("train", "val") for r in pack[sp]}

    joint_train = []
    for it in prepared["train"]:
        uid = it["utt_id"]
        wav = read_wav_pcm16(wav_map[uid])
        T = it["mel"].shape[1]
        if len(wav) < T * HOP_LENGTH:
            wav = np.pad(wav, (0, T * HOP_LENGTH - len(wav)), mode="constant")
        else:
            wav = wav[: T * HOP_LENGTH]
        joint_train.append({
            "utt_id": uid,
            "subset": it["subset"],
            "ph_ids": it["ph_ids"],
            "dur": it["dur"],
            "ac_mask": it["ac_mask"],
            "mel_norm": it["mel"],
            "f0_norm": it["f0_norm"],
            "f0_hz": raw_lookup[uid]["f0"].astype(np.float32)[:T],
            "vuv": it["vuv"],
            "en_norm": it["en_norm"],
            "wav": wav,
        })

    mel_mean_t = torch.tensor(stats["mel_mean"], device=device).view(1, N_MELS, 1)
    mel_std_t = torch.tensor(stats["mel_std"], device=device).view(1, N_MELS, 1)
    f0_mean, f0_std = float(stats["log_f0_mean"]), float(stats["log_f0_std"])
    mel_pinv = torch.from_numpy(build_mel_pinv(build_mel_basis(), rcond=1e-4)).to(device)
    win = torch.hann_window(N_FFT, device=device)

    # Load Acoustic Model A (Loop 11) + GTA-FreeV (Loop 13)
    ac = NanoConvAcousticModel(vocab_size=VOCAB_SIZE, dropout=0.15).to(device)
    ac.load_state_dict(torch.load(WORK_DIR / "acoustic_loop11_best.pt", map_location=device))
    # Freeze duration predictor during Joint GAN FT (SA-10 rule: prevent duration drift)
    for p in ac.dur_pred.parameters():
        p.requires_grad = False

    voc = LiteSFFreeVVocoder(mel_pinv=mel_pinv).to(device)
    voc_init = WORK_DIR / "vocoder_gta_best.pt" if (WORK_DIR / "vocoder_gta_best.pt").exists() else WORK_DIR / "vocoder_best.pt"
    voc.load_state_dict(torch.load(voc_init, map_location=device))

    ema_ac = copy.deepcopy(ac).eval()
    ema_voc = copy.deepcopy(voc).eval()

    mpd = SlimMultiPeriodDiscriminator().to(device)
    mrd = SlimMultiResolutionDiscriminator().to(device)
    mrstft = MultiResSTFTLoss().to(device)
    dac7 = DAC7ScaleMelLoss(SR).to(device)

    # Asymmetric LR: Acoustic 3e-5 (0.2x), Vocoder 1.5e-4 (1.0x)
    opt_g = torch.optim.AdamW([
        {"params": [p for p in ac.parameters() if p.requires_grad], "lr": 3e-5, "weight_decay": 0.02},
        {"params": voc.parameters(), "lr": 1.5e-4, "weight_decay": 0.01},
    ], betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(list(mpd.parameters()) + list(mrd.parameters()), lr=1.5e-4, betas=(0.8, 0.99))

    ds = JointE2EDataset(joint_train)
    loader = DataLoader(ds, batch_size=16, sampler=WeightedRandomSampler(ds.weights, len(ds), replacement=True), collate_fn=collate_joint, drop_last=True)

    steps = 2000
    seg_f = 48  # 0.48s random slice for MPD/MRD GAN
    t0 = time.time()
    step = 0
    print(f"\n=== LOOP 15 & 16: Joint E2E GAN Fine-tuning ({steps} steps, MPD+MRD+DAC7+Anchor) ===", flush=True)

    while step < steps:
        for batch in loader:
            if step >= steps:
                break
            step += 1
            ph_ids, durs, ac_mask, mels, f0s_norm, f0s_hz, vuvs, ens, f_mask, wavs, t_lens = [x.to(device) for x in batch]
            B = ph_ids.size(0)
            ac.train(); voc.train(); mpd.train(); mrd.train()

            # Forward Acoustic (50% predicted cond, 50% noisy GT cond)
            if step % 2 == 0:
                out = ac(ph_ids, durations_gt=durs, f0_gt_norm=None, vuv_gt=None, energy_gt_norm=None)
            else:
                out = ac(ph_ids, durations_gt=durs, f0_gt_norm=f0s_norm, vuv_gt=vuvs, energy_gt_norm=ens, cond_noise_std=0.15)

            pred_log_mel = out["mel_final"] * mel_std_t + mel_mean_t  # [B, 80, T]

            # Random slice of length seg_f for waveform GAN + DAC7 + Phase
            mel_s = torch.zeros((B, N_MELS, seg_f), device=device)
            f0_s = torch.zeros((B, 1, seg_f), device=device)
            vuv_s = torch.zeros((B, 1, seg_f), device=device)
            wav_s = torch.zeros((B, seg_f * HOP_LENGTH), device=device)
            for b in range(B):
                tl = int(t_lens[b].item())
                if tl > seg_f:
                    st = int(torch.randint(0, tl - seg_f, (1,)).item())
                    mel_s[b] = pred_log_mel[b, :, st : st + seg_f]
                    f0_s[b] = f0s_hz[b, :, st : st + seg_f]
                    vuv_s[b] = vuvs[b, :, st : st + seg_f]
                    wav_s[b] = wavs[b, st * HOP_LENGTH : (st + seg_f) * HOP_LENGTH]
                else:
                    mel_s[b, :, :tl] = pred_log_mel[b, :, :tl]
                    f0_s[b, :, :tl] = f0s_hz[b, :, :tl]
                    vuv_s[b, :, :tl] = vuvs[b, :, :tl]
                    wav_s[b, : tl * HOP_LENGTH] = wavs[b, : tl * HOP_LENGTH]

            n_re = torch.randn((B, 513, seg_f), device=device)
            n_im = torch.randn((B, 513, seg_f), device=device)
            wav_hat, s_re, s_im = voc.synthesize_torch(mel_s, f0_s, vuv_s, n_re, n_im)

            # 1. Discriminator step (start GAN after 200 warmup steps)
            d_loss_val = 0.0
            if step > 200:
                opt_d.zero_grad(set_to_none=True)
                y_r = wav_s.unsqueeze(1)
                y_g = wav_hat.detach().unsqueeze(1)
                mpd_r, mpd_g, _, _ = mpd(y_r, y_g)
                mrd_r, mrd_g, _, _ = mrd(y_r, y_g)
                loss_d = hinge_discriminator_loss(mpd_r, mpd_g) + hinge_discriminator_loss(mrd_r, mrd_g)
                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(list(mpd.parameters()) + list(mrd.parameters()), 1.0)
                opt_d.step()
                d_loss_val = float(loss_d.item())

            # 2. Generator (Acoustic + Vocoder Joint) step
            opt_g.zero_grad(set_to_none=True)
            stft_gt = torch.stft(wav_s, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT, window=win, center=True, return_complex=True)[..., :seg_f]
            l_mr = mrstft(wav_hat, wav_s)
            l_dac = dac7(wav_hat, wav_s)
            l_ph = vuv_weighted_anti_wrapping_phase_loss(stft_gt.real, stft_gt.imag, s_re, s_im, vuv_s)

            # Acoustic anchor loss (prevent OOD CER drift)
            f_denom = (f_mask.sum() * N_MELS).clamp(min=1.0)
            l_ac_mel = ((out["mel_final"] - mels).abs() * f_mask).sum() / f_denom
            l_ac_f0 = ((out["log_f0_pred"] - f0s_norm).abs() * f_mask * vuvs).sum() / (f_mask * vuvs).sum().clamp(min=1.0)
            l_ac_vuv = (F.binary_cross_entropy_with_logits(out["vuv_logit"], vuvs, reduction="none") * f_mask).sum() / f_mask.sum().clamp(min=1.0)

            loss_g = 12.0 * l_mr + 18.0 * l_dac + 6.0 * l_ph + 8.0 * l_ac_mel + 2.0 * l_ac_f0 + 1.0 * l_ac_vuv
            if step > 200:
                y_r = wav_s.unsqueeze(1)
                y_g = wav_hat.unsqueeze(1)
                _, mpd_g, fm_pr, fm_pg = mpd(y_r, y_g)
                _, mrd_g, fm_rr, fm_rg = mrd(y_r, y_g)
                l_adv = hinge_generator_loss(mpd_g) + hinge_generator_loss(mrd_g)
                l_fm = feature_matching_loss(fm_pr, fm_pg) + feature_matching_loss(fm_rr, fm_rg)
                loss_g = loss_g + 1.5 * l_adv + 4.0 * l_fm

            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(list(ac.parameters()) + list(voc.parameters()), 1.0)
            opt_g.step()

            with torch.no_grad():
                for ep, p in zip(ema_ac.parameters(), ac.parameters()):
                    ep.data.mul_(0.998).add_(p.data, alpha=0.002)
                for ep, p in zip(ema_voc.parameters(), voc.parameters()):
                    ep.data.mul_(0.998).add_(p.data, alpha=0.002)

            if step % 400 == 0 or step == steps:
                print(f"  [JointGAN {step:4d}/{steps} {time.time()-t0:.1f}s] MR={l_mr.item():.3f} DAC7={l_dac.item():.3f} AcMel={l_ac_mel.item():.3f} D={d_loss_val:.3f}", flush=True)

    torch.save(ema_ac.state_dict(), WORK_DIR / "acoustic_joint_gan_best.pt")
    torch.save(ema_voc.state_dict(), WORK_DIR / "vocoder_joint_gan_best.pt")

    # Synthesize Held-out 42 E2E wavs
    ema_ac.eval(); ema_voc.eval()
    wdir = WORK_DIR / "eval_wavs/loop16_joint_gan_e2e"
    wdir.mkdir(parents=True, exist_ok=True)
    zip_p = WORK_DIR / "loop16_out.zip"
    with zipfile.ZipFile(zip_p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        with torch.no_grad():
            for it in prepared["val"]:
                ph = torch.from_numpy(it["ph_ids"]).unsqueeze(0).to(device)
                out = ema_ac(ph)
                log_mel = out["mel_final"] * mel_std_t + mel_mean_t
                vuv_bin = (out["vuv_prob"] > 0.5).float()
                f0_hz = torch.exp(out["log_f0_pred"] * f0_std + f0_mean) * vuv_bin
                wav, _, _ = ema_voc.synthesize_torch(log_mel, f0_hz, vuv_bin)
                wp = wdir / f"{it['utt_id']}.wav"
                write_wav_pcm16(wp, wav.squeeze(0).cpu().numpy(), SR)
                zf.write(wp, f"eval_wavs/loop16_joint_gan_e2e/{it['utt_id']}.wav")
        zf.write(WORK_DIR / "acoustic_joint_gan_best.pt", "checkpoints/acoustic_joint_gan_best.pt")
        zf.write(WORK_DIR / "vocoder_joint_gan_best.pt", "checkpoints/vocoder_joint_gan_best.pt")
    print(f"ALL DONE Loop 15-16! Packed {zip_p} ({zip_p.stat().st_size/(1024**2):.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
