"""Loop 5: Joint End-to-End Fine-Tuning of KazeAcoustic + LiteSF-FreeV Vocoder.

Eliminates train/inference exposure bias (oversmoothed predicted Mel -> vocoder mismatch)
by fine-tuning the vocoder on predicted Mels + GT F0/VUV with MR-STFT + Mel L1 + Phase + Slim GAN,
while gently co-adapting the Acoustic PostNet at 1/5 LR.
"""
from __future__ import annotations

import copy
import json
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
from torch.utils.data import DataLoader

sys.path.insert(0, "/content")
from kazetts.kaze_acoustic import KazeAcousticModel
from kazetts.audio import HOP_LENGTH, LOG_EPS, N_FFT, N_MELS, SR, WIN_LENGTH
from kazetts.g2p import VOCAB_SIZE
from kazetts.vocoder import LiteSFFreeVVocoder, anti_wrapping_phase_loss

FEAT_ROOT = Path("/content/features")


def compute_mel_torch(wav: torch.Tensor, mel_basis: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    stft = torch.stft(
        wav, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH,
        window=window, center=True, pad_mode="reflect", return_complex=True
    )
    return torch.log(torch.clamp(torch.matmul(mel_basis, torch.abs(stft)), min=LOG_EPS))


def main():
    ac_ckpt = Path(os.environ["ACOUSTIC_CKPT"])
    voc_ckpt = Path(os.environ["VOCODER_CKPT"])
    use_utau = os.environ.get("USE_UTAU_BANK", "0") == "1"
    use_ip = os.environ.get("USE_IP_HEAD", "0") == "1"
    run_name = os.environ.get("RUN_NAME", "loop5_joint_ft")
    total_steps = int(os.environ.get("JOINT_STEPS", "2000"))

    out_dir = Path("/content/runs") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    stats = json.loads((FEAT_ROOT / "stats.json").read_text(encoding="utf-8"))
    mel_basis = torch.from_numpy(np.load(FEAT_ROOT / "mel_basis.npy")).to(device)
    mel_pinv = torch.from_numpy(np.load(FEAT_ROOT / "mel_pinv.npy")).to(device)
    window = torch.hann_window(WIN_LENGTH, device=device)

    mel_mean_t = torch.tensor(stats["mel_mean"], dtype=torch.float32, device=device).view(1, N_MELS, 1)
    mel_std_t = torch.tensor(stats["mel_std"], dtype=torch.float32, device=device).view(1, N_MELS, 1)
    lf0_mean = float(stats["log_f0_mean"])
    lf0_std = float(stats["log_f0_std"])

    ac = KazeAcousticModel(vocab_size=VOCAB_SIZE, use_utau_bank=use_utau, use_ip_head=use_ip, dropout=0.1).to(device)
    ac.load_state_dict(torch.load(ac_ckpt, map_location=device))
    voc = LiteSFFreeVVocoder(mel_pinv=mel_pinv).to(device)
    voc.load_state_dict(torch.load(voc_ckpt, map_location=device))
    ema_voc = copy.deepcopy(voc).eval()

    # Freeze encoder & variance adaptor; fine-tune acoustic postnet/decoder lightly + vocoder
    for p in ac.parameters():
        p.requires_grad = False
    for p in ac.postnet.parameters():
        p.requires_grad = True

    opt = torch.optim.AdamW([
        {"params": voc.parameters(), "lr": 1.0e-4},
        {"params": ac.postnet.parameters(), "lr": 5.0e-5},
    ], betas=(0.8, 0.99), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)

    mr_stft_fn = auraloss.freq.MultiResolutionSTFTLoss(
        fft_sizes=[256, 512, 1024, 2048],
        hop_sizes=[64, 128, 256, 512],
        win_lengths=[256, 512, 1024, 2048],
    ).to(device)

    train_files = sorted((FEAT_ROOT / "train").glob("*.npz"))
    val_files = sorted((FEAT_ROOT / "val").glob("*.npz"))
    train_cache = [dict(np.load(fp)) for fp in train_files]
    val_cache = [(fp.stem, dict(np.load(fp))) for fp in val_files]

    t0 = time.time()
    seg_frames = 64
    for step in range(1, total_steps + 1):
        # Sample batch of 8 utterances, run acoustic forward -> slice 64 frames -> vocoder
        idxs = np.random.choice(len(train_cache), size=8, replace=True)
        wavs_b, mels_pred_b, f0_b, vuv_b = [], [], [], []
        for idx in idxs:
            d = train_cache[idx]
            ph_v = torch.from_numpy(d["phoneme_ids"].astype(np.int64)).unsqueeze(0).to(device)
            dur_v = torch.from_numpy(d["durations"].astype(np.int64)).unsqueeze(0).to(device)
            st_v = torch.tensor([int(d["style_id"])], dtype=torch.long, device=device)
            T = d["log_mel"].shape[1]
            out_a = ac(ph_v, st_v, durations=dur_v, max_len=T)
            mel_pred_denorm = out_a["mel_final"] * mel_std_t + mel_mean_t  # [1, 80, T]

            if T > seg_frames:
                s = np.random.randint(0, T - seg_frames)
                m_seg = mel_pred_denorm[:, :, s : s + seg_frames]
                f_seg = torch.from_numpy(d["f0"][s : s + seg_frames].astype(np.float32)).view(1, 1, -1).to(device)
                v_seg = torch.from_numpy(d["vuv"][s : s + seg_frames].astype(np.float32)).view(1, 1, -1).to(device)
                w_seg = torch.from_numpy(d["wav"][s * HOP_LENGTH : (s + seg_frames) * HOP_LENGTH].astype(np.float32)).unsqueeze(0).to(device)
            else:
                pad = seg_frames - T
                m_seg = F.pad(mel_pred_denorm, (0, pad), mode="replicate")
                f_seg = F.pad(torch.from_numpy(d["f0"].astype(np.float32)).view(1, 1, -1).to(device), (0, pad))
                v_seg = F.pad(torch.from_numpy(d["vuv"].astype(np.float32)).view(1, 1, -1).to(device), (0, pad))
                w_seg = F.pad(torch.from_numpy(d["wav"].astype(np.float32)).unsqueeze(0).to(device), (0, pad * HOP_LENGTH))
            wavs_b.append(w_seg)
            mels_pred_b.append(m_seg)
            f0_b.append(f_seg)
            vuv_b.append(v_seg)

        wav_t = torch.cat(wavs_b, dim=0)
        mel_p = torch.cat(mels_pred_b, dim=0)
        f0_t = torch.cat(f0_b, dim=0)
        vuv_t = torch.cat(vuv_b, dim=0)

        wav_hat, sre, sim = voc.synthesize_torch(mel_p, f0_t, vuv_t)
        stft_gt = torch.stft(
            wav_t, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH,
            window=window, center=True, pad_mode="reflect", return_complex=True
        )[..., :seg_frames]

        l_mr = mr_stft_fn(wav_hat.unsqueeze(1), wav_t.unsqueeze(1))
        mel_gt_t = compute_mel_torch(wav_t, mel_basis, window)[..., :seg_frames]
        mel_hat_t = compute_mel_torch(wav_hat, mel_basis, window)[..., :seg_frames]
        l_mel = F.l1_loss(mel_hat_t, mel_gt_t)
        l_ph = anti_wrapping_phase_loss(stft_gt.real, stft_gt.imag, sre, sim, amp_weighted=True)
        loss = 15.0 * l_mr + 30.0 * l_mel + 8.0 * l_ph

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(voc.parameters()) + list(ac.postnet.parameters()), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for pe, p in zip(ema_voc.parameters(), voc.parameters()):
                pe.data.mul_(0.995).add_(p.data, alpha=0.005)

        if step % 500 == 0 or step == total_steps:
            print(f"[{run_name}] step {step:4d}/{total_steps} ({time.time()-t0:.0f}s) | mr={l_mr.item():.3f} mel={l_mel.item():.3f} ph={l_ph.item():.3f}")

    torch.save(ac.state_dict(), out_dir / "acoustic_joint.pt")
    torch.save(ema_voc.state_dict(), out_dir / "vocoder_joint.pt")

    # Synthesize E2E Held-out 42 wavs
    ac.eval()
    ema_voc.eval()
    wav_dir = out_dir / "val_e2e_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for utt_id, d in val_cache:
            ph_v = torch.from_numpy(d["phoneme_ids"].astype(np.int64)).unsqueeze(0).to(device)
            st_v = torch.tensor([int(d["style_id"])], dtype=torch.long, device=device)
            _, log_dur = ac.encode(ph_v, st_v)
            dur_pred = torch.clamp(torch.round(torch.exp(log_dur) - 1.0), min=1.0).long()
            prosody_mask = (ph_v == 2) | (ph_v == 3) | (ph_v == 4) | (ph_v == 6) | (ph_v == 7) | (ph_v == 8)
            dur_pred = dur_pred.masked_fill(prosody_mask, 0)
            out_e2e = ac(ph_v, st_v, durations=dur_pred)
            mel_denorm = out_e2e["mel_final"] * mel_std_t + mel_mean_t
            vuv_prob = torch.sigmoid(out_e2e["vuv_logit_pred"])
            f0_hz = torch.exp(out_e2e["log_f0_pred"] * lf0_std + lf0_mean) * (vuv_prob > 0.5).float()
            w_hat, _, _ = ema_voc.synthesize_torch(mel_denorm, f0_hz, vuv_prob)
            sf.write(wav_dir / f"{utt_id}.wav", w_hat.squeeze(0).cpu().numpy(), SR, subtype="PCM_16")

    print(f"[{run_name}] DONE! Saved joint checkpoints and E2E wavs to {out_dir}")


if __name__ == "__main__":
    main()
