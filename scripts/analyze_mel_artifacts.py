"""Quantitative & Visual Mel/STFT Electronic-Artifact Analyzer: GT Real Voice vs KazeTTS final_v3."""
from __future__ import annotations

import json
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, stft

from kazetts.audio import HOP_LENGTH, N_FFT, SR, build_mel_basis


def load_24k(path: Path) -> np.ndarray:
    w, sr = sf.read(path)
    if w.ndim > 1:
        w = w.mean(axis=1)
    if sr != SR:
        g = gcd(sr, SR)
        w = resample_poly(w, SR // g, sr // g)
    return w.astype(np.float32)


def analyze_one(w: np.ndarray, mel_fb: np.ndarray):
    f, t, Z = stft(w, fs=SR, nperseg=N_FFT, noverlap=N_FFT - HOP_LENGTH, nfft=N_FFT)
    mag = np.abs(Z)
    log_mag = np.log(np.maximum(mag, 1e-5))
    mel = np.log(np.maximum(mel_fb @ mag, 1e-5))

    # Active speech frames (top 70% energy)
    frame_e = np.mean(mag ** 2, axis=0)
    act = frame_e > np.percentile(frame_e, 30)
    if not np.any(act):
        act = np.ones_like(frame_e, dtype=bool)

    bands = [(0, 2000), (2000, 4000), (4000, 8000), (8000, 12000)]
    band_stats = {}
    for lo, hi in bands:
        m = (f >= lo) & (f < hi)
        p = (mag[m][:, act] ** 2) + 1e-12
        gmean = np.exp(np.mean(np.log(p), axis=0))
        amean = np.mean(p, axis=0)
        sfm = float(np.median(gmean / amean))
        e_db = float(10.0 * np.log10(np.mean(p) + 1e-12))
        f_std = float(np.mean(np.std(log_mag[m][:, act], axis=0)))
        t_flux = float(np.mean(np.abs(np.diff(log_mag[m][:, act], axis=1)))) if int(act.sum()) > 2 else 0.0
        band_stats[f"{lo//1000}-{hi//1000}k"] = {
            "e_db": round(e_db, 2),
            "sfm": round(sfm, 4),
            "f_std": round(f_std, 3),
            "t_flux": round(t_flux, 3),
        }

    # Mel temporal smoothness & frequency sharpness
    mel_act = mel[:, act]
    mel_f_std = float(np.mean(np.std(mel_act, axis=0)))
    mel_t_flux = float(np.mean(np.abs(np.diff(mel_act, axis=1)))) if mel_act.shape[1] > 2 else 0.0
    # Instantaneous phase coherence / group delay jitter in 0.5-4kHz vs 4-8kHz
    phase = np.angle(Z)
    gd = np.angle(np.exp(1j * np.diff(phase, axis=0)))  # wrapped group delay
    m_low = (f[:-1] >= 300) & (f[:-1] < 3500)
    m_hi = (f[:-1] >= 4000) & (f[:-1] < 8000)
    gd_std_low = float(np.std(gd[m_low][:, act]))
    gd_std_hi = float(np.std(gd[m_hi][:, act]))

    return {
        "bands": band_stats,
        "mel_f_std": round(mel_f_std, 3),
        "mel_t_flux": round(mel_t_flux, 3),
        "gd_std_low": round(gd_std_low, 3),
        "gd_std_hi": round(gd_std_hi, 3),
    }, mel, log_mag


def main() -> None:
    mel_fb = build_mel_basis()
    val_items = [json.loads(l) for l in Path("data/manifest_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    gt_list, v3_list = [], []
    for it in val_items:
        uid = it["utt_id"]
        gt_w = load_24k(Path(it["wav_path"]))
        v3_w = load_24k(Path(f"runs/final_v3_val42/wavs/{uid}.wav"))
        s_gt, m_gt, lm_gt = analyze_one(gt_w, mel_fb)
        s_v3, m_v3, lm_v3 = analyze_one(v3_w, mel_fb)
        gt_list.append(s_gt)
        v3_list.append(s_v3)
        if uid in ("RECITATION324_010", "EMOTION100_010"):
            np.savez_compressed(
                f"runs/final_v3_val42/spec_{uid}.npz",
                mel_gt=m_gt.astype(np.float16),
                mel_v3=m_v3.astype(np.float16),
                lm_gt=lm_gt[::2, :].astype(np.float16),
                lm_v3=lm_v3[::2, :].astype(np.float16),
            )

    # Also save Demo 3 specs
    for stem in ("01_tokyo_tokkyo_kyokakyoku", "02_sensei_ano_ne", "03_adabana_ga_saku_ne"):
        w = load_24k(Path(f"runs/user_demo/{stem}.wav"))
        _, m, lm = analyze_one(w, mel_fb)
        np.savez_compressed(
            f"runs/user_demo/spec_{stem}.npz",
            mel=m.astype(np.float16),
            lm=lm[::2, :].astype(np.float16),
        )

    def agg(lst):
        out = {
            "mel_f_std": round(float(np.mean([x["mel_f_std"] for x in lst])), 3),
            "mel_t_flux": round(float(np.mean([x["mel_t_flux"] for x in lst])), 3),
            "gd_std_low": round(float(np.mean([x["gd_std_low"] for x in lst])), 3),
            "gd_std_hi": round(float(np.mean([x["gd_std_hi"] for x in lst])), 3),
            "bands": {},
        }
        for bk in ("0-2k", "2-4k", "4-8k", "8-12k"):
            out["bands"][bk] = {
                k: round(float(np.mean([x["bands"][bk][k] for x in lst])), 4)
                for k in ("e_db", "sfm", "f_std", "t_flux")
            }
        return out

    summary = {"GT_Val42_mean": agg(gt_list), "V3_Val42_mean": agg(v3_list)}
    Path("runs/final_v3_val42/mel_artifact_diag.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
