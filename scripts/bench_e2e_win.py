"""Windows Local Single-Thread CPU Benchmark & E2E Synthesis for KazeTTS ONNX models."""
from __future__ import annotations

import ctypes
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


def pin_to_pcore_win11(core_id: int = 0) -> None:
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.SetThreadAffinityMask(kernel32.GetCurrentThread(), 1 << core_id)
    except Exception:
        pass


def create_ort_session(onnx_path: Path) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.add_session_config_entry("session.inter_op.allow_spinning", "0")
    so.add_session_config_entry("session.set_denormal_as_zero", "1")
    so.enable_mem_pattern = True
    so.enable_cpu_mem_arena = True
    return ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])


PROSODY_IDS = {0, 2, 3, 4, 6, 7, 8}


def length_regulate_np(h_enc: np.ndarray, log_dur: np.ndarray, ph_ids: np.ndarray, dur_scale: float = 1.0):
    durs = np.maximum(1, np.round(np.expm1(log_dur[0]) * dur_scale)).astype(np.int64)
    for i, pid in enumerate(ph_ids[0]):
        if int(pid) in PROSODY_IDS:
            durs[i] = 0
    T = max(1, int(durs.sum()))
    C = h_enc.shape[1]
    h_exp = np.empty((1, C, T), dtype=np.float32)
    rel_pos = np.empty((1, 1, T), dtype=np.float32)
    log_dur_exp = np.empty((1, 1, T), dtype=np.float32)
    pos = 0
    for i, d in enumerate(durs):
        if d <= 0:
            continue
        end = pos + int(d)
        h_exp[0, :, pos:end] = h_enc[0, :, i : i + 1]
        rel_pos[0, 0, pos:end] = 0.0 if d == 1 else np.linspace(0.0, 1.0, int(d), dtype=np.float32)
        log_dur_exp[0, 0, pos:end] = np.log1p(float(d))
        pos = end
    return h_exp, rel_pos, log_dur_exp


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", type=Path, default=Path("checkpoints/loop3"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest_val.jsonl"))
    parser.add_argument("--out_dir", type=Path, default=Path("runs/loop3_baseline"))
    parser.add_argument("--vocoder_name", type=str, default="vocoder_fp32.onnx")
    args = parser.parse_args()

    pin_to_pcore_win11(0)
    proc = psutil.Process(os.getpid())

    enc_path = args.ckpt_dir / "acoustic_enc_fp32.onnx"
    dec_path = args.ckpt_dir / "acoustic_dec_fp32.onnx"
    voc_path = args.ckpt_dir / args.vocoder_name

    sess_enc = create_ort_session(enc_path)
    sess_dec = create_ort_session(dec_path)
    sess_voc = create_ort_session(voc_path)

    items = [json.loads(l) for l in args.manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    wav_dir = args.out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    def synthesize(text: str):
        ids, _ = text_to_ids_openjtalk(text)
        ph = np.array([ids], dtype=np.int64)
        h_enc, log_dur = sess_enc.run(None, {"phoneme_ids": ph})
        h_exp, rel_pos, log_dur_exp = length_regulate_np(h_enc, log_dur, ph)
        T = h_exp.shape[2]
        pad_t = T % 2
        if pad_t:
            h_exp = np.pad(h_exp, ((0, 0), (0, 0), (0, 1)), mode="edge")
            rel_pos = np.pad(rel_pos, ((0, 0), (0, 0), (0, 1)), mode="edge")
            log_dur_exp = np.pad(log_dur_exp, ((0, 0), (0, 0), (0, 1)), mode="edge")
        log_mel, f0_hz, vuv = sess_dec.run(None, {
            "h_exp": h_exp,
            "rel_pos": rel_pos,
            "log_dur_exp": log_dur_exp,
        })
        if pad_t:
            log_mel = log_mel[:, :, :T]
            f0_hz = f0_hz[:, :, :T]
            vuv = vuv[:, :, :T]
        n_re = rng.standard_normal((1, 513, T), dtype=np.float32)
        n_im = rng.standard_normal((1, 513, T), dtype=np.float32)
        spec_re, spec_im = sess_voc.run(None, {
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
        return fast_istft_np(log_mag, cos_p, sin_p)

    for it in items[:3]:
        _ = synthesize(it["text"])

    per_utt = []
    for it in items:
        t0 = time.perf_counter()
        wav = synthesize(it["text"])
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
    total_mb = sum(p.stat().st_size for p in (enc_path, dec_path, voc_path)) / (1024 ** 2)
    rtfs = [u["rtf"] for u in per_utt]
    summary = {
        "onnx_total_mb": round(total_mb, 3),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "rtf_mean": round(float(np.mean(rtfs)), 5),
        "rtf_p50": round(float(np.percentile(rtfs, 50)), 5),
        "rtf_p95": round(float(np.percentile(rtfs, 95)), 5),
        "env": {"os": platform.platform(), "ort": ort.__version__, "threads": 1},
        "utterances": per_utt,
    }
    (args.out_dir / "efficiency_win_cpu.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"CPU 1-thread E2E Benchmark: ONNX={total_mb:.2f}MB | RTF_p50={summary['rtf_p50']:.5f} ({1/summary['rtf_p50']:.1f}x) | RTF_p95={summary['rtf_p95']:.5f} | PeakRSS={peak_rss_mb:.1f}MB")


if __name__ == "__main__":
    main()
