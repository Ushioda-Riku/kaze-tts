"""Windows Local Single-Thread CPU Benchmark & E2E Synthesis for KazeTTS v3 (Prosody Pitch-First ONNX)."""
from __future__ import annotations

import argparse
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
from kazetts.prosody import compute_fujisaki_prior_np, text_to_phonemes_and_prosody_openjtalk
from scripts.bench_e2e_win import PROSODY_IDS, create_ort_session, pin_to_pcore_win11


def length_regulate_prosody_np(
    h_enc: np.ndarray,      # [1, C, L]
    pros_feat: np.ndarray,  # [1, 16, L]
    log_dur: np.ndarray,    # [1, L]
    ph_ids: np.ndarray,     # [1, L]
    dur_scale: float = 1.0,
):
    durs = np.maximum(1, np.round(np.expm1(log_dur[0]) * dur_scale)).astype(np.int64)
    for i, pid in enumerate(ph_ids[0]):
        if int(pid) in PROSODY_IDS:
            durs[i] = 0
    T = max(1, int(durs.sum()))
    C = h_enc.shape[1]
    P = pros_feat.shape[1]
    h_exp = np.empty((1, C, T), dtype=np.float32)
    pros_exp = np.empty((1, P, T), dtype=np.float32)
    rel_pos = np.empty((1, 1, T), dtype=np.float32)
    log_dur_exp = np.empty((1, 1, T), dtype=np.float32)
    pos = 0
    for i, d in enumerate(durs):
        if d <= 0:
            continue
        end = pos + int(d)
        h_exp[0, :, pos:end] = h_enc[0, :, i : i + 1]
        pros_exp[0, :, pos:end] = pros_feat[0, :, i : i + 1]
        rel_pos[0, 0, pos:end] = 0.0 if d == 1 else np.linspace(0.0, 1.0, int(d), dtype=np.float32)
        log_dur_exp[0, 0, pos:end] = np.log1p(float(d))
        pos = end
    return h_exp, pros_exp, rel_pos, log_dur_exp, durs


class KazeTTSv3Engine:
    """Single-thread Windows CPU E2E Engine for KazeTTS v3 (Dense Prosody + Fujisaki Prior + Pitch-First)."""

    def __init__(self, ckpt_dir: Path, vocoder_name: str = "vocoder_micro_fp32.onnx"):
        self.ckpt_dir = Path(ckpt_dir)
        self.cfg = json.loads((self.ckpt_dir / "prosody_runtime_config.json").read_text(encoding="utf-8"))
        self.sess_enc = create_ort_session(self.ckpt_dir / "acoustic_enc_fp32.onnx")
        self.sess_dec = create_ort_session(self.ckpt_dir / "acoustic_dec_fp32.onnx")
        self.sess_voc = create_ort_session(self.ckpt_dir / vocoder_name)
        self.f0_mean = float(self.cfg["log_f0_mean"])
        self.f0_std = float(self.cfg["log_f0_std"])
        self.fujisaki_params = self.cfg["fujisaki_params"]

    def synthesize(self, text: str, style_id: int = 1, seed: int = 42, dur_scale: float = 1.0):
        rng = np.random.default_rng(seed)
        ids, phs, pros = text_to_phonemes_and_prosody_openjtalk(text)
        ph = np.array([ids], dtype=np.int64)
        pros_b = pros[None, :, :].astype(np.float32)
        sid = np.array([style_id], dtype=np.int64)

        h_enc, log_dur = self.sess_enc.run(None, {
            "phoneme_ids": ph,
            "pros_feat": pros_b,
            "style_id": sid,
        })
        h_exp, pros_exp, rel_pos, log_dur_exp, durs = length_regulate_prosody_np(
            h_enc, pros_b, log_dur, ph, dur_scale=dur_scale
        )
        T = h_exp.shape[2]
        p_sub = self.fujisaki_params["recitation"] if style_id == 1 else self.fujisaki_params["emotion"]
        y_prior_raw = compute_fujisaki_prior_np(pros_exp[0], p_sub, lead_frames=3)
        y_prior_norm = ((y_prior_raw - self.f0_mean) / self.f0_std).astype(np.float32)[None, None, :]

        pad_t = T % 2
        if pad_t:
            h_exp = np.pad(h_exp, ((0, 0), (0, 0), (0, 1)), mode="edge")
            pros_exp = np.pad(pros_exp, ((0, 0), (0, 0), (0, 1)), mode="edge")
            rel_pos = np.pad(rel_pos, ((0, 0), (0, 0), (0, 1)), mode="edge")
            log_dur_exp = np.pad(log_dur_exp, ((0, 0), (0, 0), (0, 1)), mode="edge")
            y_prior_norm = np.pad(y_prior_norm, ((0, 0), (0, 0), (0, 1)), mode="edge")

        log_mel, f0_hz, vuv = self.sess_dec.run(None, {
            "h_exp": h_exp,
            "pros_exp": pros_exp,
            "rel_pos": rel_pos,
            "log_dur_exp": log_dur_exp,
            "y_prior_norm": y_prior_norm,
            "style_id": sid,
        })
        if pad_t:
            log_mel = log_mel[:, :, :T]
            f0_hz = f0_hz[:, :, :T]
            vuv = vuv[:, :, :T]

        n_re = rng.standard_normal((1, 513, T), dtype=np.float32)
        n_im = rng.standard_normal((1, 513, T), dtype=np.float32)
        spec_re, spec_im = self.sess_voc.run(None, {
            "log_mel": log_mel,
            "f0": f0_hz,
            "vuv": vuv,
            "noise_re": n_re,
            "noise_im": n_im,
        })
        mag = np.sqrt(spec_re[0] ** 2 + spec_im[0] ** 2 + 1e-8)
        log_mag = np.log(np.maximum(mag, 1e-5))
        cos_p = spec_re[0] / np.maximum(mag, 1e-8)
        sin_p = spec_im[0] / np.maximum(mag, 1e-8)
        wav = np.clip(fast_istft_np(log_mag, cos_p, sin_p), -1.0, 1.0)
        return wav, phs, durs, f0_hz[0, 0], vuv[0, 0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", type=Path, default=Path("checkpoints/final_v3"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest_val.jsonl"))
    parser.add_argument("--out_dir", type=Path, default=Path("runs/final_v3_val42"))
    parser.add_argument("--vocoder_name", type=str, default="vocoder_micro_fp32.onnx")
    args = parser.parse_args()

    pin_to_pcore_win11(0)
    proc = psutil.Process(os.getpid())
    engine = KazeTTSv3Engine(args.ckpt_dir, vocoder_name=args.vocoder_name)

    items = [json.loads(l) for l in args.manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    wav_dir = args.out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    # Warmup
    for it in items[:3]:
        sid = 1 if it["subset"] == "recitation" else 2
        _ = engine.synthesize(it["text"], style_id=sid)

    per_utt = []
    for it in items:
        sid = 1 if it["subset"] == "recitation" else 2
        t0 = time.perf_counter()
        wav, _, _, _, _ = engine.synthesize(it["text"], style_id=sid)
        t1 = time.perf_counter()
        infer_sec = t1 - t0
        audio_sec = len(wav) / float(SR)
        sf.write(wav_dir / f"{it['utt_id']}.wav", wav, SR, subtype="PCM_16")
        per_utt.append({
            "utt_id": it["utt_id"],
            "subset": it["subset"],
            "audio_sec": round(audio_sec, 4),
            "infer_sec": round(infer_sec, 4),
            "rtf": round(infer_sec / max(audio_sec, 1e-6), 5),
        })

    peak_rss_mb = proc.memory_info().peak_wset / (1024 ** 2)
    total_mb = sum(
        (args.ckpt_dir / f).stat().st_size
        for f in ("acoustic_enc_fp32.onnx", "acoustic_dec_fp32.onnx", args.vocoder_name)
    ) / (1024 ** 2)
    rtfs = [u["rtf"] for u in per_utt]
    summary = {
        "onnx_total_mb": round(total_mb, 3),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "rtf_mean": round(float(np.mean(rtfs)), 5),
        "rtf_p50": round(float(np.percentile(rtfs, 50)), 5),
        "rtf_p95": round(float(np.percentile(rtfs, 95)), 5),
        "x_realtime_p50": round(1.0 / max(float(np.percentile(rtfs, 50)), 1e-9), 1),
        "env": {"os": platform.platform(), "ort": ort.__version__, "threads": 1},
        "utterances": per_utt,
    }
    (args.out_dir / "efficiency_win_cpu.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"CPU 1-thread E2E v3 Benchmark: ONNX={total_mb:.2f}MB | "
        f"RTF_p50={summary['rtf_p50']:.5f} ({summary['x_realtime_p50']:.1f}x) | "
        f"RTF_p95={summary['rtf_p95']:.5f} | PeakRSS={peak_rss_mb:.1f}MB"
    )


if __name__ == "__main__":
    main()
