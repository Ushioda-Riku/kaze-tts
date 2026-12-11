"""Side-by-side OOD 30 & Demo 3 Prosody/Intonation/RTF Audit: final_v2 vs final_v3 on Windows 1-thread CPU."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import soundfile as sf

from kazetts.audio import SR, fast_istft_np
from kazetts.ood_benchmark import OOD_30_SENTENCES
from kazetts.prosody import text_to_phonemes_and_prosody_openjtalk
from scripts.bench_e2e_win import PROSODY_IDS, create_ort_session, length_regulate_np, pin_to_pcore_win11
from scripts.bench_e2e_win_v3 import KazeTTSv3Engine


def expand_prosody_local(pros: np.ndarray, durs: np.ndarray, T: int) -> np.ndarray:
    out = np.zeros((pros.shape[0], T), dtype=np.float32)
    pos = 0
    for i, d in enumerate(durs):
        d = int(d)
        if d <= 0:
            continue
        end = min(pos + d, T)
        if end > pos:
            out[:, pos:end] = pros[:, i : i + 1]
        pos = end
    return out


def compute_nuc_drop_stats(f0_hz: np.ndarray, vuv: np.ndarray, pros_frame: np.ndarray):
    T = len(f0_hz)
    lf0 = np.log(np.maximum(f0_hz, 30.0))
    gv = vuv > 0.5
    nuc_arr = pros_frame[1] > 0.5
    post_arr = pros_frame[2] > 0.5
    total = ok = 0
    drops_st = []
    idx = 0
    while idx < T:
        if nuc_arr[idx]:
            s0 = idx
            while idx < T and nuc_arr[idx]:
                idx += 1
            e0 = idx
            s1 = idx
            while s1 < min(T, e0 + 15) and not post_arr[s1]:
                s1 += 1
            e1 = s1
            while e1 < T and post_arr[e1]:
                e1 += 1
            m0 = gv[s0:e0]
            m1 = gv[s1:e1]
            if int(m0.sum()) >= 2 and int(m1.sum()) >= 2:
                diff_np = float(np.mean(lf0[s0:e0][m0]) - np.mean(lf0[s1:e1][m1]))
                total += 1
                drops_st.append(diff_np * 12.0 / np.log(2.0))
                if diff_np > 0.05:
                    ok += 1
        else:
            idx += 1
    return total, ok, drops_st


def main():
    pin_to_pcore_win11(0)
    out_dir = Path("runs/ood_audit_v3")
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    # Load v2 baseline
    v2_dir = Path("checkpoints/final_v2")
    s2_enc = create_ort_session(v2_dir / "acoustic_enc_fp32.onnx")
    s2_dec = create_ort_session(v2_dir / "acoustic_dec_fp32.onnx")

    # Load v3
    eng3 = KazeTTSv3Engine(Path("checkpoints/final_v3"), vocoder_name="vocoder_micro_fp32.onnx")
    _ = eng3.synthesize("テスト", style_id=1)

    v2_nuc_tot = v2_nuc_ok = 0
    v3_nuc_tot = v3_nuc_ok = 0
    v2_drops, v3_drops = [], []
    v2_ranges, v3_ranges = [], []
    v3_rtfs = []

    for uid, text in OOD_30_SENTENCES:
        ids, phs, pros = text_to_phonemes_and_prosody_openjtalk(text)
        ph = np.array([ids], dtype=np.int64)

        # v2 F0
        h2, ld2 = s2_enc.run(None, {"phoneme_ids": ph})
        h2e, rp2, ld2e = length_regulate_np(h2, ld2, ph)
        T2 = h2e.shape[2]
        p2 = T2 % 2
        if p2:
            h2e = np.pad(h2e, ((0, 0), (0, 0), (0, 1)), mode="edge")
            rp2 = np.pad(rp2, ((0, 0), (0, 0), (0, 1)), mode="edge")
            ld2e = np.pad(ld2e, ((0, 0), (0, 0), (0, 1)), mode="edge")
        _, f0_2, vuv_2 = s2_dec.run(None, {"h_exp": h2e, "rel_pos": rp2, "log_dur_exp": ld2e})
        f0_2, vuv_2 = f0_2[0, 0, :T2], vuv_2[0, 0, :T2]
        d2 = np.maximum(1, np.round(np.expm1(ld2[0]))).astype(np.int64)
        for i, pid in enumerate(ids):
            if int(pid) in PROSODY_IDS:
                d2[i] = 0
        pf2 = expand_prosody_local(pros, d2, T2)
        t2, o2, dr2 = compute_nuc_drop_stats(f0_2, vuv_2, pf2)
        v2_nuc_tot += t2; v2_nuc_ok += o2; v2_drops.extend(dr2)
        vf2 = f0_2[vuv_2 > 0.5]
        if len(vf2) > 0:
            v2_ranges.append(float(vf2.max() - vf2.min()))

        # v3 E2E
        t0 = time.perf_counter()
        wav3, _, d3, f0_3, vuv_3 = eng3.synthesize(text, style_id=1)
        t1 = time.perf_counter()
        sf.write(wav_dir / f"{uid}.wav", wav3, SR, subtype="PCM_16")
        v3_rtfs.append((t1 - t0) / max(len(wav3) / float(SR), 1e-6))
        pf3 = expand_prosody_local(pros, d3, len(f0_3))
        t3, o3, dr3 = compute_nuc_drop_stats(f0_3, vuv_3, pf3)
        v3_nuc_tot += t3; v3_nuc_ok += o3; v3_drops.extend(dr3)
        vf3 = f0_3[vuv_3 > 0.5]
        if len(vf3) > 0:
            v3_ranges.append(float(vf3.max() - vf3.min()))

    report = {
        "ood_30_count": len(OOD_30_SENTENCES),
        "v2_nuc_drop_acc": round(v2_nuc_ok / max(v2_nuc_tot, 1), 4),
        "v2_nuc_drop_mean_st": round(float(np.mean(v2_drops)), 2) if v2_drops else 0.0,
        "v2_f0_range_mean_hz": round(float(np.mean(v2_ranges)), 1),
        "v3_nuc_drop_acc": round(v3_nuc_ok / max(v3_nuc_tot, 1), 4),
        "v3_nuc_drop_mean_st": round(float(np.mean(v3_drops)), 2) if v3_drops else 0.0,
        "v3_f0_range_mean_hz": round(float(np.mean(v3_ranges)), 1),
        "v3_ood30_rtf_p50": round(float(np.percentile(v3_rtfs, 50)), 5),
        "v3_ood30_x_realtime_p50": round(1.0 / max(float(np.percentile(v3_rtfs, 50)), 1e-9), 1),
    }
    (out_dir / "ood30_prosody_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
