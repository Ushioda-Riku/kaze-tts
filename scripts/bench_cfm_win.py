"""Windows Single-Thread CPU Benchmark for NanoConv-CFM-1M + KazeVocoderMicro ONNX."""
from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import onnxruntime as ort
import psutil
import soundfile as sf

from kazetts.audio import SR, fast_istft_np
from kazetts.g2p import text_to_ids_openjtalk
from scripts.bench_e2e_win import create_ort_session, length_regulate_np, pin_to_pcore_win11


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", type=Path, default=Path("checkpoints/loop20_cfm"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest_val.jsonl"))
    parser.add_argument("--out_dir", type=Path, default=Path("runs/loop20_cfm_win"))
    parser.add_argument("--vocoder_name", type=str, default="vocoder_micro_fp32.onnx")
    parser.add_argument("--n_steps", type=int, default=4)
    args = parser.parse_args()

    pin_to_pcore_win11(0)
    proc = psutil.Process(os.getpid())

    enc_p = args.ckpt_dir / "cfm_enc_fp32.onnx"
    adp_p = args.ckpt_dir / "cfm_adp_fp32.onnx"
    vel_p = args.ckpt_dir / "cfm_vel_fp32.onnx"
    voc_p = args.ckpt_dir / args.vocoder_name

    s_enc = create_ort_session(enc_p)
    s_adp = create_ort_session(adp_p)
    s_vel = create_ort_session(vel_p)
    s_voc = create_ort_session(voc_p)

    stats = json.loads((args.ckpt_dir / "stats.json").read_text(encoding="utf-8"))
    mel_mean = np.array(stats["mel_mean"], dtype=np.float32).reshape(1, 80, 1)
    mel_std = np.array(stats["mel_std"], dtype=np.float32).reshape(1, 80, 1)

    items = [json.loads(l) for l in args.manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    wav_dir = args.out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    dt = np.float32(1.0 / float(args.n_steps))

    def synthesize(text: str, style_id: int = 0):
        ids, _ = text_to_ids_openjtalk(text)
        ph = np.array([ids], dtype=np.int64)
        st = np.array([style_id], dtype=np.int64)
        h_enc, log_dur = s_enc.run(None, {"phoneme_ids": ph, "style_ids": st})
        h_exp, rel_pos, log_dur_exp = length_regulate_np(h_enc, log_dur, ph)
        T = h_exp.shape[2]
        pad_t = T % 2
        mu_mel, h_cond, f0_hz, vuv = s_adp.run(None, {"h_exp": h_exp, "rel_pos": rel_pos, "log_dur_exp": log_dur_exp})
        if pad_t:
            mu_p = np.pad(mu_mel, ((0, 0), (0, 0), (0, 1)), mode="edge")
            hc_p = np.pad(h_cond, ((0, 0), (0, 0), (0, 1)), mode="edge")
        else:
            mu_p, hc_p = mu_mel, h_cond
        x = mu_p + np.float32(0.667) * rng.standard_normal(mu_p.shape, dtype=np.float32)
        for step_i in range(args.n_steps):
            t_arr = np.array([step_i * dt], dtype=np.float32)
            vel = s_vel.run(None, {"x_t": x, "t": t_arr, "mu_mel": mu_p, "h_cond": hc_p})[0]
            x = x + dt * vel
        if pad_t:
            x = x[:, :, :T]
        log_mel = x * mel_std + mel_mean
        n_re = rng.standard_normal((1, 513, T), dtype=np.float32)
        n_im = rng.standard_normal((1, 513, T), dtype=np.float32)
        spec_re, spec_im = s_voc.run(None, {"log_mel": log_mel, "f0": f0_hz, "vuv": vuv, "noise_re": n_re, "noise_im": n_im})
        mag = np.sqrt(spec_re[0] ** 2 + spec_im[0] ** 2 + 1e-8)
        return fast_istft_np(np.log(np.maximum(mag, 1e-5)), spec_re[0] / np.maximum(mag, 1e-8), spec_im[0] / np.maximum(mag, 1e-8))

    for it in items[:3]:
        _ = synthesize(it["text"], 1 if it.get("subset") == "emotion" else 0)

    rtfs = []
    for it in items:
        t0 = time.perf_counter()
        wav = synthesize(it["text"], 1 if it.get("subset") == "emotion" else 0)
        infer_sec = time.perf_counter() - t0
        audio_sec = len(wav) / float(SR)
        sf.write(wav_dir / f"{it['utt_id']}.wav", wav, SR, subtype="PCM_16")
        rtfs.append(infer_sec / max(audio_sec, 1e-6))

    peak_rss = proc.memory_info().peak_wset / (1024 ** 2)
    total_mb = sum(p.stat().st_size for p in (enc_p, adp_p, vel_p, voc_p)) / (1024 ** 2)
    p50 = float(np.percentile(rtfs, 50))
    print(f"CFM-{args.n_steps} E2E 1-Thread CPU: ONNX={total_mb:.2f}MB | RTF_p50={p50:.5f} ({1/p50:.1f}x) | RTF_p95={np.percentile(rtfs,95):.5f} | PeakRSS={peak_rss:.1f}MB")


if __name__ == "__main__":
    main()
