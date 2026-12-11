"""Loop 2: Train LiteSF-FreeV (0.662M) Vocoder on Colab GPU + Export ONNX + Evaluate Held-out 42.

3-stage schedule tuned for 424-utterance (25 min) ITA corpus:
  Stage 1 (Warmup, 0..30%): MR-STFT + Log-Mel + Amp-Weighted Anti-Wrapping Phase + STFT Consistency (no GAN)
  Stage 2 (Ramp-up, 30..60%): Slim MPD + Slim MRD (0.5x ch + Spectral Norm), 1:2 D update, linear GAN ramp
  Stage 3 (Polish, 60..100%): Adaptive D-gating (skip D if L_D < 0.35), EMA decay 0.999, Cosine LR
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import auraloss
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

sys.path.insert(0, "/content")
from kazetts.audio import HOP_LENGTH, LOG_EPS, N_FFT, N_MELS, SR, WIN_LENGTH
from kazetts.vocoder import (
    LiteSFFreeVVocoder,
    SlimMultiPeriodDiscriminator,
    SlimMultiResolutionDiscriminator,
    anti_wrapping_phase_loss,
)

FEAT_ROOT = Path("/content/features")
OUT_ROOT = Path("/content/runs/loop2_vocoder_v1")


class ITAVocoderDataset(Dataset):
    def __init__(self, split: str = "train", seg_frames: int = 64, random_gain_db: float = 6.0):
        self.files = sorted((FEAT_ROOT / split).glob("*.npz"))
        self.seg_frames = seg_frames
        self.random_gain_db = random_gain_db if split == "train" else 0.0
        self.split = split
        # Preload into RAM (25 min @ 24kHz is only ~150MB!)
        self.cache = []
        self.weights = []
        for fp in self.files:
            d = np.load(fp)
            self.cache.append({
                "utt_id": fp.stem,
                "wav": d["wav"],
                "log_mel": d["log_mel"],
                "f0": d["f0"],
                "vuv": d["vuv"],
                "style_id": int(d["style_id"]),
            })
            # Oversample emotion 1.5x for wider F0 dynamics
            self.weights.append(1.5 if int(d["style_id"]) == 1 else 1.0)

    def __len__(self):
        return len(self.cache)

    def __getitem__(self, idx):
        item = self.cache[idx]
        wav = item["wav"]
        log_mel = item["log_mel"]
        f0 = item["f0"]
        vuv = item["vuv"]
        T = log_mel.shape[1]

        if self.split == "train":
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

            if self.random_gain_db > 0.0:
                gain_db = np.random.uniform(-self.random_gain_db, self.random_gain_db)
                gain = float(10.0 ** (gain_db / 20.0))
                wav = wav * gain
                # In log-magnitude domain, multiplying waveform by gain adds log(gain)
                log_mel = log_mel + math.log(gain)

        return (
            torch.from_numpy(wav.astype(np.float32)),
            torch.from_numpy(log_mel.astype(np.float32)),
            torch.from_numpy(f0.astype(np.float32)).unsqueeze(0),
            torch.from_numpy(vuv.astype(np.float32)).unsqueeze(0),
        )


def compute_mel_torch(wav: torch.Tensor, mel_basis: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    stft = torch.stft(
        wav, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH,
        window=window, center=True, pad_mode="reflect", return_complex=True
    )
    mag = torch.abs(stft)
    mel = torch.matmul(mel_basis, mag)
    return torch.log(torch.clamp(mel, min=LOG_EPS))


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.998):
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    np.random.seed(42)

    mel_basis = torch.from_numpy(np.load(FEAT_ROOT / "mel_basis.npy")).to(device)
    mel_pinv = torch.from_numpy(np.load(FEAT_ROOT / "mel_pinv.npy")).to(device)
    window = torch.hann_window(WIN_LENGTH, device=device)

    gen = LiteSFFreeVVocoder(mel_pinv=mel_pinv).to(device)
    ema_gen = copy.deepcopy(gen).eval()
    mpd = SlimMultiPeriodDiscriminator().to(device)
    mrd = SlimMultiResolutionDiscriminator().to(device)

    n_params = sum(p.numel() for p in gen.parameters() if p.requires_grad)
    print(f"LiteSFFreeVVocoder trainable params: {n_params:,} ({n_params/1e6:.3f}M)")

    ds_train = ITAVocoderDataset("train", seg_frames=64, random_gain_db=6.0)
    ds_val = ITAVocoderDataset("val", seg_frames=64, random_gain_db=0.0)
    sampler = WeightedRandomSampler(ds_train.weights, num_samples=len(ds_train) * 4, replacement=True)
    loader = DataLoader(ds_train, batch_size=16, sampler=sampler, num_workers=0, pin_memory=True, drop_last=True)

    opt_g = torch.optim.AdamW(gen.parameters(), lr=3e-4, betas=(0.8, 0.99), weight_decay=0.01)
    opt_d = torch.optim.AdamW(
        list(mpd.parameters()) + list(mrd.parameters()),
        lr=1.5e-4, betas=(0.8, 0.99), weight_decay=0.01
    )

    total_steps = int(os.environ.get("VOCODER_STEPS", "6000"))
    stage1_end = int(total_steps * 0.30)
    stage2_end = int(total_steps * 0.60)

    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=total_steps, eta_min=1e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=total_steps, eta_min=1e-5)

    mr_stft_fn = auraloss.freq.MultiResolutionSTFTLoss(
        fft_sizes=[256, 512, 1024, 2048],
        hop_sizes=[64, 128, 256, 512],
        win_lengths=[256, 512, 1024, 2048],
    ).to(device)

    step = 0
    t_start = time.time()
    best_val_stft = 1e9
    history = []

    while step < total_steps:
        for wav, log_mel, f0, vuv in loader:
            if step >= total_steps:
                break
            step += 1
            wav = wav.to(device, non_blocking=True)
            log_mel = log_mel.to(device, non_blocking=True)
            f0 = f0.to(device, non_blocking=True)
            vuv = vuv.to(device, non_blocking=True)

            # Ground-truth complex STFT aligned to T frames
            T = log_mel.shape[-1]
            stft_gt = torch.stft(
                wav, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH,
                window=window, center=True, pad_mode="reflect", return_complex=True
            )[..., :T]

            # Schedule weights (Paradee-inspired annealing + FreeV phase schedule)
            if step <= stage1_end:
                w_mr, w_mel, w_ph, w_con, w_fm, w_gan = 20.0, 45.0, 20.0, 10.0, 0.0, 0.0
                use_gan = False
            elif step <= stage2_end:
                prog = (step - stage1_end) / max(1, stage2_end - stage1_end)
                w_mr = 20.0 - 5.0 * prog
                w_mel = 45.0 - 15.0 * prog
                w_ph = 20.0 - 12.0 * prog
                w_con = 10.0
                w_fm = 2.0 * prog
                w_gan = 0.5 * prog
                use_gan = True
            else:
                w_mr, w_mel, w_ph, w_con, w_fm, w_gan = 10.0, 20.0, 6.0, 8.0, 2.0, 0.5
                use_gan = True

            # Forward generator
            wav_hat, spec_re_hat, spec_im_hat = gen.synthesize_torch(log_mel, f0, vuv)

            # 1. Update Discriminator (Stage 2: 1:2, Stage 3: Adaptive gating)
            loss_d_val = 0.0
            if use_gan and (step % 2 == 0 or step > stage2_end):
                noise_std = max(0.0, 1e-3 * (1.0 - step / total_steps))
                y_r = wav.unsqueeze(1) + torch.randn_like(wav.unsqueeze(1)) * noise_std
                y_g = wav_hat.detach().unsqueeze(1) + torch.randn_like(wav.unsqueeze(1)) * noise_std

                y_dr_p, y_dg_p, _, _ = mpd(y_r, y_g)
                y_dr_r, y_dg_r, _, _ = mrd(y_r, y_g)
                loss_d = 0.0
                for dr, dg in zip(y_dr_p + y_dr_r, y_dg_p + y_dg_r):
                    loss_d = loss_d + torch.mean(F.relu(1.0 - dr)) + torch.mean(F.relu(1.0 + dg))
                loss_d = loss_d / len(y_dr_p + y_dr_r)
                loss_d_val = float(loss_d.item())

                # Adaptive D-gating in Stage 3 to prevent memorization on 424 utts
                if not (step > stage2_end and loss_d_val < 0.35):
                    opt_d.zero_grad(set_to_none=True)
                    loss_d.backward()
                    torch.nn.utils.clip_grad_norm_(list(mpd.parameters()) + list(mrd.parameters()), 1.0)
                    opt_d.step()

            # 2. Update Generator
            l_mr = mr_stft_fn(wav_hat.unsqueeze(1), wav.unsqueeze(1))
            mel_hat = compute_mel_torch(wav_hat, mel_basis, window)[..., :T]
            l_mel = F.l1_loss(mel_hat, log_mel)
            l_ph = anti_wrapping_phase_loss(
                stft_gt.real, stft_gt.imag, spec_re_hat, spec_im_hat, amp_weighted=True
            )
            # STFT consistency loss
            stft_re = torch.stft(
                wav_hat, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH,
                window=window, center=True, pad_mode="reflect", return_complex=True
            )[..., :T]
            l_con = F.l1_loss(spec_re_hat, stft_re.real) + F.l1_loss(spec_im_hat, stft_re.imag)

            loss_g = w_mr * l_mr + w_mel * l_mel + w_ph * l_ph + w_con * l_con
            l_adv_val, l_fm_val = 0.0, 0.0
            if use_gan:
                _, y_dg_p, fmap_rp, fmap_gp = mpd(wav.unsqueeze(1), wav_hat.unsqueeze(1))
                _, y_dg_r, fmap_rr, fmap_gr = mrd(wav.unsqueeze(1), wav_hat.unsqueeze(1))
                l_adv = sum(torch.mean(-dg) for dg in (y_dg_p + y_dg_r)) / len(y_dg_p + y_dg_r)
                l_fm = 0.0
                n_fm = 0
                for fr_list, fg_list in zip(fmap_rp + fmap_rr, fmap_gp + fmap_gr):
                    for fr, fg in zip(fr_list, fg_list):
                        l_fm = l_fm + F.l1_loss(fg, fr.detach())
                        n_fm += 1
                l_fm = l_fm / max(n_fm, 1)
                loss_g = loss_g + w_gan * l_adv + w_fm * l_fm
                l_adv_val, l_fm_val = float(l_adv.item()), float(l_fm.item())

            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
            opt_g.step()
            sched_g.step()
            sched_d.step()
            update_ema(ema_gen, gen, decay=0.998 if step > 500 else 0.95)

            if step % 500 == 0 or step == total_steps:
                ema_gen.eval()
                val_mr_list, val_mel_list = [], []
                with torch.no_grad():
                    for item in ds_val.cache:
                        w_v = torch.from_numpy(item["wav"]).unsqueeze(0).to(device)
                        m_v = torch.from_numpy(item["log_mel"]).unsqueeze(0).to(device)
                        f_v = torch.from_numpy(item["f0"]).view(1, 1, -1).to(device)
                        v_v = torch.from_numpy(item["vuv"]).view(1, 1, -1).to(device)
                        w_hat, _, _ = ema_gen.synthesize_torch(m_v, f_v, v_v)
                        ml = min(w_v.shape[-1], w_hat.shape[-1])
                        val_mr_list.append(float(mr_stft_fn(w_hat[:, :ml].unsqueeze(1), w_v[:, :ml].unsqueeze(1)).item()))
                        m_hat = compute_mel_torch(w_hat[:, :ml], mel_basis, window)[..., :m_v.shape[-1]]
                        val_mel_list.append(float(F.l1_loss(m_hat, m_v).item()))
                val_mr = float(np.mean(val_mr_list))
                val_mel = float(np.mean(val_mel_list))
                elapsed = time.time() - t_start
                print(
                    f"step {step:5d}/{total_steps} ({elapsed:.0f}s) | "
                    f"tr_mr={l_mr.item():.3f} tr_mel={l_mel.item():.3f} tr_ph={l_ph.item():.3f} "
                    f"D={loss_d_val:.3f} | val_mr={val_mr:.4f} val_mel={val_mel:.4f}"
                )
                history.append({"step": step, "val_mr_stft": val_mr, "val_mel_l1": val_mel})
                if val_mr < best_val_stft:
                    best_val_stft = val_mr
                    torch.save(ema_gen.state_dict(), OUT_ROOT / "vocoder_best.pt")

    # Load best EMA checkpoint, synthesize all 42 val wavs, export ONNX
    ema_gen.load_state_dict(torch.load(OUT_ROOT / "vocoder_best.pt", map_location=device))
    ema_gen.eval()
    wav_out_dir = OUT_ROOT / "val_wavs"
    wav_out_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for item in ds_val.cache:
            m_v = torch.from_numpy(item["log_mel"]).unsqueeze(0).to(device)
            f_v = torch.from_numpy(item["f0"]).view(1, 1, -1).to(device)
            v_v = torch.from_numpy(item["vuv"]).view(1, 1, -1).to(device)
            w_hat, _, _ = ema_gen.synthesize_torch(m_v, f_v, v_v)
            sf.write(wav_out_dir / f"{item['utt_id']}.wav", w_hat.squeeze(0).cpu().numpy(), SR, subtype="PCM_16")

    # Export ONNX (opset 17, dynamic T, zero FFT/atan2)
    ema_cpu = copy.deepcopy(ema_gen).cpu().eval()
    T_d = 100
    dummy = (
        torch.zeros(1, N_MELS, T_d),
        torch.full((1, 1, T_d), 220.0),
        torch.ones(1, 1, T_d),
        torch.zeros(1, N_FFT // 2 + 1, T_d),
        torch.zeros(1, N_FFT // 2 + 1, T_d),
    )
    onnx_path = OUT_ROOT / "vocoder_v1.onnx"
    torch.onnx.export(
        ema_cpu,
        dummy,
        str(onnx_path),
        input_names=["log_mel", "f0", "vuv", "noise_re", "noise_im"],
        output_names=["spec_re", "spec_im"],
        dynamic_axes={
            "log_mel": {0: "B", 2: "T"},
            "f0": {0: "B", 2: "T"},
            "vuv": {0: "B", 2: "T"},
            "noise_re": {0: "B", 2: "T"},
            "noise_im": {0: "B", 2: "T"},
            "spec_re": {0: "B", 2: "T"},
            "spec_im": {0: "B", 2: "T"},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    onnx_mb = onnx_path.stat().st_size / (1024 ** 2)
    summary = {
        "params": n_params,
        "onnx_mb": round(onnx_mb, 3),
        "best_val_mr_stft": round(best_val_stft, 4),
        "history": history,
    }
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"DONE! Best val MR-STFT={best_val_stft:.4f}, ONNX={onnx_mb:.2f} MB")


if __name__ == "__main__":
    main()
