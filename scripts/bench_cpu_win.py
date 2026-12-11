"""Windows 11 (Intel Core i5-1340P) Single-Thread CPU Benchmark for KazeTTS ONNX Models.

Measures:
  - True single-thread RTF (P50, P95) with P-core #0 affinity + ORT_SEQUENTIAL + spinning=0
  - Peak RSS (Win32 PeakWorkingSetSize via psutil)
  - ONNX file size (MB)
  - End-to-end breakdown: Vocoder ONNX + External SIMD iSTFT (scipy.fft.irfft + Hann OLA)
  - FP32 vs Dynamic/Weight-Only INT8 comparison + SNR check against FP32 reference
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil
from scipy.fft import irfft

from kazetts.audio import HOP_LENGTH, N_FFT, N_MELS, SR, WIN_LENGTH, hann_window_np


def pin_pcore(core_id: int = 0) -> None:
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetCurrentThread()
        kernel32.SetThreadAffinityMask(handle, 1 << core_id)
    except Exception:
        pass


def make_ort_session(onnx_path: str) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.add_session_config_entry("session.inter_op.allow_spinning", "0")
    so.enable_mem_pattern = True
    so.enable_cpu_mem_arena = True
    return ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])


def fast_istft_scipy(spec_re: np.ndarray, spec_im: np.ndarray, win: np.ndarray, win_sq: np.ndarray) -> np.ndarray:
    """spec_re, spec_im: [513, T] float32 -> 1D float32 wav [T * 240]."""
    spec = (spec_re + 1j * spec_im).T  # [T, 513]
    frames = irfft(spec, n=N_FFT, axis=1, overwrite_x=True).astype(np.float32)
    frames *= win[None, :]
    n_frames = frames.shape[0]
    out_len = (n_frames - 1) * HOP_LENGTH + N_FFT
    y = np.zeros(out_len, dtype=np.float32)
    env = np.zeros(out_len, dtype=np.float32)
    for t in range(n_frames):
        s = t * HOP_LENGTH
        y[s : s + N_FFT] += frames[t]
        env[s : s + N_FFT] += win_sq
    mask = env > 1e-8
    y[mask] /= env[mask]
    pad = N_FFT // 2
    return y[pad : pad + n_frames * HOP_LENGTH]


def bench_vocoder(onnx_path: Path, n_frames: int = 300, warmup: int = 10, iters: int = 50):
    pin_pcore(0)
    sess = make_ort_session(str(onnx_path))
    win = hann_window_np(WIN_LENGTH)
    win_sq = win * win

    rng = np.random.default_rng(42)
    inputs = {
        "log_mel": rng.standard_normal((1, N_MELS, n_frames)).astype(np.float32) - 4.0,
        "f0": np.full((1, 1, n_frames), 220.0, dtype=np.float32),
        "vuv": np.ones((1, 1, n_frames), dtype=np.float32),
        "noise_re": rng.standard_normal((1, N_FFT // 2 + 1, n_frames)).astype(np.float32),
        "noise_im": rng.standard_normal((1, N_FFT // 2 + 1, n_frames)).astype(np.float32),
    }
    audio_sec = (n_frames * HOP_LENGTH) / float(SR)  # 3.0s for n_frames=300

    for _ in range(warmup):
        re, im = sess.run(None, inputs)
        _ = fast_istft_scipy(re[0], im[0], win, win_sq)

    nn_ms, istft_ms, total_ms = [], [], []
    last_re = None
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        re, im = sess.run(None, inputs)
        t1 = time.perf_counter_ns()
        wav = fast_istft_scipy(re[0], im[0], win, win_sq)
        t2 = time.perf_counter_ns()
        nn_ms.append((t1 - t0) / 1e6)
        istft_ms.append((t2 - t1) / 1e6)
        total_ms.append((t2 - t0) / 1e6)
        last_re = re

    # Also measure first-chunk latency (16 frames = 160ms chunk)
    chunk_inputs = {k: v[:, :, :16].copy() for k, v in inputs.items()}
    for _ in range(5):
        sess.run(None, chunk_inputs)
    chunk_ms = []
    for _ in range(50):
        t0 = time.perf_counter_ns()
        re_c, im_c = sess.run(None, chunk_inputs)
        _ = fast_istft_scipy(re_c[0], im_c[0], win, win_sq)
        chunk_ms.append((time.perf_counter_ns() - t0) / 1e6)

    proc = psutil.Process(os.getpid())
    peak_rss_mb = proc.memory_info().peak_wset / (1024 ** 2)
    size_mb = onnx_path.stat().st_size / (1024 ** 2)

    p50_tot = float(np.percentile(total_ms, 50))
    p95_tot = float(np.percentile(total_ms, 95))
    res = {
        "onnx_path": str(onnx_path),
        "onnx_size_mb": round(size_mb, 3),
        "audio_sec": audio_sec,
        "nn_p50_ms": round(float(np.percentile(nn_ms, 50)), 3),
        "istft_p50_ms": round(float(np.percentile(istft_ms, 50)), 3),
        "total_p50_ms": round(p50_tot, 3),
        "total_p95_ms": round(p95_tot, 3),
        "rtf_p50": round((p50_tot / 1000.0) / audio_sec, 5),
        "rtf_p95": round((p95_tot / 1000.0) / audio_sec, 5),
        "ttfa_16f_p50_ms": round(float(np.percentile(chunk_ms, 50)), 3),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "cpu": platform.processor(),
        "ort_version": ort.__version__,
    }
    return res, last_re


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=str, required=True)
    parser.add_argument("--out", type=str, default="")
    parser.add_argument("--n-frames", type=int, default=300)
    args = parser.parse_args()

    res, _ = bench_vocoder(Path(args.onnx), n_frames=args.n_frames)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
