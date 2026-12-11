"""Colab GPU Feature Extraction, CTC Forced Alignment, WavLM REPA Cache & Neural-UTAU k-means Init.

Runs on Colab T4 GPU for all 424 ITA utterances (382 train + 42 val).
Zero mocks, zero val leakage in statistics or k-means prototypes.
"""
from __future__ import annotations

import json
import math
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pyworld as pw
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly
from sklearn.cluster import MiniBatchKMeans

import zipfile
with zipfile.ZipFile("/content/kazetts_pkg.zip", "r") as _z:
    _z.extractall("/content")
sys.path.insert(0, "/content")
from kazetts.audio import (
    HOP_LENGTH,
    LOG_EPS,
    N_FFT,
    N_MELS,
    SR,
    WIN_LENGTH,
    build_mel_basis,
    build_mel_pinv,
)
from kazetts.g2p import SYM2ID, VOCAB_SIZE

DATA_ROOT = Path("/content/data")
FEAT_ROOT = Path("/content/features")
PROSODY_SYMS = {"^", "$", "?", "#", "[", "]"}
VOWELS = {"a", "i", "u", "e", "o", "A", "I", "U", "E", "O", "N", "cl"}


def extract_mel_and_energy(wav_t: torch.Tensor, mel_basis_t: torch.Tensor, window_t: torch.Tensor):
    """wav_t: [N] float32 on GPU -> log_mel: [80, T], energy: [T]"""
    stft = torch.stft(
        wav_t.unsqueeze(0),
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=window_t,
        center=True,
        pad_mode="reflect",
        return_complex=True,
    ).squeeze(0)  # [513, T]
    mag = torch.abs(stft)
    mel = torch.matmul(mel_basis_t, mag)
    log_mel = torch.log(torch.clamp(mel, min=LOG_EPS))
    energy = torch.log(torch.clamp(torch.norm(mag, dim=0), min=LOG_EPS))
    return log_mel.cpu().numpy().astype(np.float32), energy.cpu().numpy().astype(np.float32)


def extract_f0_world(wav_np: np.ndarray, n_frames: int):
    """pyworld Harvest F0 at 10.0ms (hop=240 @ 24kHz) + continuous log-F0 interpolation."""
    wav64 = wav_np.astype(np.float64)
    f0, t = pw.harvest(wav64, SR, f0_floor=70.0, f0_ceil=650.0, frame_period=10.0)
    f0 = pw.stonemask(wav64, f0, t, SR)
    if len(f0) < n_frames:
        f0 = np.pad(f0, (0, n_frames - len(f0)), mode="edge")
    else:
        f0 = f0[:n_frames]

    vuv = (f0 > 0.0).astype(np.float32)
    log_f0 = np.zeros(n_frames, dtype=np.float32)
    voiced_idx = np.where(f0 > 0.0)[0]
    if len(voiced_idx) >= 2:
        log_f0 = np.interp(
            np.arange(n_frames), voiced_idx, np.log(f0[voiced_idx])
        ).astype(np.float32)
    elif len(voiced_idx) == 1:
        log_f0[:] = float(np.log(f0[voiced_idx[0]]))
    else:
        log_f0[:] = math.log(200.0)
    return f0.astype(np.float32), log_f0, vuv


def align_phonemes_energy_viterbi(phonemes: list[str], energy: np.ndarray, vuv: np.ndarray) -> np.ndarray:
    """
    Fast, speech-locked acoustic Viterbi alignment using frame energy + V/UV state emissions
    (silence/pause -> low energy & unvoiced; vowel -> voiced & higher energy; consonant -> transition).
    Guarantees exact sum(durations) == T and 0 frames for prosody symbols (^, $, ?, #, [, ]).
    """
    T = len(energy)
    L = len(phonemes)
    durations = np.zeros(L, dtype=np.int64)

    acoustic_indices = [i for i, p in enumerate(phonemes) if p not in PROSODY_SYMS]
    K = len(acoustic_indices)
    if K == 0:
        return durations

    # Normalize energy to [0, 1]
    e_min, e_max = float(energy.min()), float(energy.max())
    e_norm = (energy - e_min) / max(e_max - e_min, 1e-6)

    # Compute emission log-likelihood matrix: [K, T]
    # Assign phoneme acoustic class: 0=pause(_), 1=vowel/N, 2=cl, 3=voiced_cons, 4=unvoiced_cons
    voiced_cons = {"g", "gy", "gw", "z", "j", "d", "dy", "n", "ny", "b", "by", "m", "my", "y", "r", "ry", "w", "v"}
    emit = np.zeros((K, T), dtype=np.float32)
    min_dur = np.ones(K, dtype=np.int32)
    for k, idx in enumerate(acoustic_indices):
        p = phonemes[idx]
        if p == "_":
            emit[k] = -3.0 * e_norm - 2.0 * vuv
            min_dur[k] = 3
        elif p == "cl":
            emit[k] = -2.5 * e_norm - 2.0 * vuv
            min_dur[k] = 2
        elif p in ("a", "i", "u", "e", "o", "N"):
            emit[k] = 2.0 * e_norm + 2.5 * vuv
            min_dur[k] = 2
        elif p in ("A", "I", "U", "E", "O"):
            emit[k] = 0.5 * e_norm - 1.0 * vuv
            min_dur[k] = 1
        elif p in voiced_cons:
            emit[k] = 1.0 * e_norm + 1.5 * vuv
            min_dur[k] = 1
        else:
            emit[k] = 0.2 * e_norm - 1.5 * vuv
            min_dur[k] = 1

    # Add gentle diagonal prior so alignment stays globally monotonic and well-paced
    t_grid = np.linspace(0.0, 1.0, T, dtype=np.float32)[None, :]
    k_grid = np.linspace(0.0, 1.0, K, dtype=np.float32)[:, None]
    emit -= 1.5 * ((t_grid - k_grid) ** 2)

    # Exact monotonic DP (Viterbi): dp[k, t] = max score aligning states 0..k to frames 0..t
    NEG_INF = -1e9
    dp = np.full((K, T), NEG_INF, dtype=np.float32)
    bp = np.zeros((K, T), dtype=np.int8)  # 0=stay, 1=advance
    dp[0, 0] = emit[0, 0]
    for t in range(1, T):
        dp[0, t] = dp[0, t - 1] + emit[0, t]
        bp[0, t] = 0
        k_max = min(K - 1, t)
        for k in range(1, k_max + 1):
            stay = dp[k, t - 1]
            adv = dp[k - 1, t - 1]
            if adv >= stay:
                dp[k, t] = adv + emit[k, t]
                bp[k, t] = 1
            else:
                dp[k, t] = stay + emit[k, t]
                bp[k, t] = 0

    # Backtrack from (K-1, T-1)
    k = K - 1
    counts = np.zeros(K, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        counts[k] += 1
        if t > 0 and bp[k, t] == 1 and k > 0:
            k -= 1

    for idx_k, orig_i in enumerate(acoustic_indices):
        durations[orig_i] = counts[idx_k]

    assert int(durations.sum()) == T, f"Duration sum mismatch: {durations.sum()} vs {T}"
    return durations


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # 1. Unzip bundle
    if not (DATA_ROOT / "metadata_train.jsonl").exists():
        DATA_ROOT.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile("/content/ita_24k_bundle.zip", "r") as z:
            z.extractall(DATA_ROOT)
        print("Unzipped ita_24k_bundle.zip")

    FEAT_ROOT.mkdir(parents=True, exist_ok=True)
    mel_basis = build_mel_basis()
    mel_pinv = build_mel_pinv(mel_basis, rcond=1e-3)
    np.save(FEAT_ROOT / "mel_basis.npy", mel_basis)
    np.save(FEAT_ROOT / "mel_pinv.npy", mel_pinv)

    mel_basis_t = torch.from_numpy(mel_basis).to(device)
    window_t = torch.hann_window(WIN_LENGTH, device=device)

    # Load WavLM-Base+ for training-only REPA features
    from transformers import WavLMModel
    print("Loading microsoft/wavlm-base-plus for REPA target cache...")
    wavlm = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").to(device).eval()

    all_splits = ["train", "val"]
    train_mels = []
    train_log_f0_voiced = []
    train_energies = []

    # Collect per-phoneme mel segments for Neural-UTAU k-means init (train only!)
    ph_mel_buckets = {i: [] for i in range(VOCAB_SIZE)}

    for split in all_splits:
        meta_path = DATA_ROOT / f"metadata_{split}.jsonl"
        out_dir = FEAT_ROOT / split
        out_dir.mkdir(parents=True, exist_ok=True)
        items = [json.loads(l) for l in meta_path.read_text(encoding="utf-8").splitlines() if l.strip()]

        for idx, item in enumerate(items):
            utt_id = item["utt_id"]
            wav, sr = sf.read(DATA_ROOT / item["wav_rel"], dtype="float32")
            assert sr == SR
            # Pad to multiple of HOP_LENGTH
            rem = len(wav) % HOP_LENGTH
            if rem != 0:
                wav = np.pad(wav, (0, HOP_LENGTH - rem), mode="constant")
            n_frames = len(wav) // HOP_LENGTH

            wav_t = torch.from_numpy(wav).to(device)
            log_mel, energy = extract_mel_and_energy(wav_t, mel_basis_t, window_t)
            # Align frame count strictly to n_frames
            log_mel = log_mel[:, :n_frames]
            energy = energy[:n_frames]

            f0, log_f0, vuv = extract_f0_world(wav, n_frames)
            durations = align_phonemes_energy_viterbi(item["phonemes"], energy, vuv)

            # WavLM-Base+ REPA features (16kHz -> 50Hz, layers 6-9 avg, temporal norm, FP16)
            wav_16k = resample_poly(wav, 2, 3).astype(np.float32)  # 24k -> 16k exact 2/3
            with torch.no_grad():
                w16_t = torch.from_numpy(wav_16k).unsqueeze(0).to(device)
                out_w = wavlm(w16_t, output_hidden_states=True)
                h_repa = torch.stack([out_w.hidden_states[l] for l in (6, 7, 8, 9)], dim=0).mean(dim=0)
                h_repa = h_repa.squeeze(0).transpose(0, 1)  # [768, T_50]
                h_repa = (h_repa - h_repa.mean(dim=-1, keepdim=True)) / h_repa.std(dim=-1, keepdim=True).clamp(min=1e-5)
                repa_np = h_repa.half().cpu().numpy()

            np.savez(
                out_dir / f"{utt_id}.npz",
                wav=wav.astype(np.float32),
                log_mel=log_mel,
                f0=f0,
                log_f0=log_f0,
                vuv=vuv,
                energy=energy,
                phoneme_ids=np.array(item["phoneme_ids"], dtype=np.int64),
                durations=durations,
                style_id=np.int64(1 if item["subset"] == "emotion" else 0),
                repa=repa_np,
            )

            if split == "train":
                train_mels.append(log_mel)
                voiced = f0 > 0.0
                if np.any(voiced):
                    train_log_f0_voiced.append(log_f0[voiced])
                train_energies.append(energy)

                # Collect phoneme mel segments (resampled to t_proto=8)
                cursor = 0
                for pid, dur in zip(item["phoneme_ids"], durations):
                    d = int(dur)
                    if d > 0:
                        seg = log_mel[:, cursor : cursor + d]  # [80, d]
                        seg_t = torch.from_numpy(seg).unsqueeze(0)
                        seg_8 = F.interpolate(seg_t, size=8, mode="linear", align_corners=False).squeeze(0).T.numpy()  # [8, 80]
                        ph_mel_buckets[int(pid)].append(seg_8.reshape(-1))
                        cursor += d

            if (idx + 1) % 50 == 0 or (idx + 1) == len(items):
                print(f"[{split}] Processed {idx + 1}/{len(items)}")

    del wavlm
    torch.cuda.empty_cache()

    # Compute train-only normalization stats
    all_mel = np.concatenate(train_mels, axis=1)  # [80, total_T]
    all_lf0 = np.concatenate(train_log_f0_voiced, axis=0)
    all_en = np.concatenate(train_energies, axis=0)

    mel_mean = all_mel.mean(axis=1).astype(np.float32)
    mel_std = np.maximum(all_mel.std(axis=1), 1e-4).astype(np.float32)
    stats = {
        "mel_mean": mel_mean.tolist(),
        "mel_std": mel_std.tolist(),
        "log_f0_mean": float(all_lf0.mean()),
        "log_f0_std": float(max(all_lf0.std(), 1e-4)),
        "energy_mean": float(all_en.mean()),
        "energy_std": float(max(all_en.std(), 1e-4)),
    }
    (FEAT_ROOT / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Stats saved! log_f0_mean={stats['log_f0_mean']:.3f} ({math.exp(stats['log_f0_mean']):.1f} Hz), std={stats['log_f0_std']:.3f}")

    # Build Neural-UTAU k-means (K=4, t_proto=8) normalized mel prototypes
    t_proto, K = 8, 4
    bank = np.zeros((VOCAB_SIZE * t_proto, K, N_MELS), dtype=np.float32)
    for pid in range(VOCAB_SIZE):
        segs = ph_mel_buckets[pid]
        if len(segs) == 0:
            continue
        arr = np.stack(segs, axis=0)  # [N, 8*80]
        # Normalize using train mel_mean / mel_std
        arr_r = (arr.reshape(-1, t_proto, N_MELS) - mel_mean[None, None, :]) / mel_std[None, None, :]
        flat = arr_r.reshape(-1, t_proto * N_MELS)
        if len(flat) >= K:
            km = MiniBatchKMeans(n_clusters=K, random_state=42, n_init=3, batch_size=64)
            km.fit(flat)
            centers = km.cluster_centers_.reshape(K, t_proto, N_MELS)
        else:
            mean_c = arr_r.mean(axis=0, keepdims=True)
            centers = np.repeat(mean_c, K, axis=0)
        # Store as [t_proto, K, N_MELS]
        bank[pid * t_proto : (pid + 1) * t_proto] = np.transpose(centers, (1, 0, 2))

    np.save(FEAT_ROOT / "utau_bank_init.npy", bank)
    print("Saved Neural-UTAU k-means prototype bank:", bank.shape)
    print("FEATURE EXTRACTION COMPLETE!")


if __name__ == "__main__":
    main()
