"""End-to-End Single-Thread Windows CPU Inference & Quantization Benchmark for KazeTTS.

Runs the complete pipeline on P-core #0 with ORT_SEQUENTIAL (1 thread, zero spinning):
  Japanese Text -> G2P (OpenJTalk or CompactAccentTCN) -> Acoustic Encoder ONNX
  -> NumPy Length Regulator -> Acoustic Decoder ONNX -> LiteSF-FreeV Vocoder ONNX
  -> External SciPy SIMD IRFFT + Hann Overlap-Add -> 24kHz PCM WAV!
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil
import soundfile as sf
from scipy.fft import irfft

from kazetts.audio import HOP_LENGTH, N_FFT, SR, WIN_LENGTH, hann_window_np
from kazetts.g2p import text_to_ids_openjtalk


def pin_pcore(core_id: int = 0) -> None:
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.SetThreadAffinityMask(kernel32.GetCurrentThread(), 1 << core_id)
    except Exception:
        pass


def make_session(onnx_path: str) -> ort.InferenceSession:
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


def length_regulate_np(h_enc: np.ndarray, ph_ids: np.ndarray, durations: np.ndarray):
    """Pure NumPy Length Regulator (zero PyTorch dependency)."""
    C, L = h_enc.shape[1], h_enc.shape[2]
    T = max(1, int(durations.sum()))
    h_out = np.zeros((1, C, T), dtype=np.float32)
    ph_out = np.zeros((1, T), dtype=np.int64)
    rel_pos = np.zeros((1, T), dtype=np.float32)
    log_dur_f = np.zeros((1, T), dtype=np.float32)
    b_prox = np.zeros((1, 1, T), dtype=np.float32)

    cursor = 0
    for i in range(L):
        d = int(durations[i])
        if d <= 0:
            continue
        end = cursor + d
        h_out[0, :, cursor:end] = h_enc[0, :, i : i + 1]
        ph_out[0, cursor:end] = ph_ids[i]
        u = np.array([0.5], dtype=np.float32) if d == 1 else np.linspace(0.0, 1.0, d, dtype=np.float32)
        rel_pos[0, cursor:end] = u
        log_dur_f[0, cursor:end] = math.log(float(d) + 1.0)
        b_prox[0, 0, cursor:end] = 1.0 - np.sin(math.pi * u)
        cursor = end
    return h_out, ph_out, rel_pos, log_dur_f, b_prox


def istft_ola_np(spec_re: np.ndarray, spec_im: np.ndarray, win: np.ndarray, win_sq: np.ndarray) -> np.ndarray:
    spec = (spec_re + 1j * spec_im).T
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


class KazeTTSCPUEngine:
    def __init__(self, enc_onnx: str, dec_onnx: str, voc_onnx: str):
        self.enc_sess = make_session(enc_onnx)
        self.dec_sess = make_session(dec_onnx)
        self.voc_sess = make_session(voc_onnx)
        self.win = hann_window_np(WIN_LENGTH)
        self.win_sq = self.win * self.win
        self.rng = np.random.default_rng(42)

    def synthesize(self, text: str, style_id: int = 0, precomputed_ids=None):
        t0 = time.perf_counter_ns()
        if precomputed_ids is None:
            ids, _ = text_to_ids_openjtalk(text)
        else:
            ids = precomputed_ids
        t_g2p = time.perf_counter_ns()

        ph_np = np.array([ids], dtype=np.int64)
        st_np = np.array([style_id], dtype=np.int64)
        h_enc, log_dur = self.enc_sess.run(None, {"phoneme_ids": ph_np, "style_id": st_np})

        dur = np.maximum(1, np.rint(np.exp(log_dur[0]) - 1.0)).astype(np.int64)
        prosody_ids = {2, 3, 4, 6, 7, 8}
        for i, pid in enumerate(ids):
            if pid in prosody_ids:
                dur[i] = 0

        h_exp, ph_exp, rel_pos, log_dur_f, b_prox = length_regulate_np(h_enc, ph_np[0], dur)
        T_orig = h_exp.shape[2]
        if T_orig % 2 == 1:
            h_exp = np.pad(h_exp, ((0, 0), (0, 0), (0, 1)), mode="edge")
            ph_exp = np.pad(ph_exp, ((0, 0), (0, 1)), mode="edge")
            rel_pos = np.pad(rel_pos, ((0, 0), (0, 1)), mode="edge")
            log_dur_f = np.pad(log_dur_f, ((0, 0), (0, 1)), mode="edge")
            b_prox = np.pad(b_prox, ((0, 0), (0, 0), (0, 1)), mode="edge")
        log_mel, f0_hz, vuv_prob = self.dec_sess.run(None, {
            "h_exp": h_exp, "ph_exp": ph_exp, "rel_pos": rel_pos,
            "log_dur_f": log_dur_f, "b_prox": b_prox,
        })
        log_mel = log_mel[:, :, :T_orig]
        f0_hz = f0_hz[:, :, :T_orig]
        vuv_prob = vuv_prob[:, :, :T_orig]
        t_ac = time.perf_counter_ns()

        T = log_mel.shape[2]
        nre = self.rng.standard_normal((1, N_FFT // 2 + 1, T)).astype(np.float32)
        nim = self.rng.standard_normal((1, N_FFT // 2 + 1, T)).astype(np.float32)
        spec_re, spec_im = self.voc_sess.run(None, {
            "log_mel": log_mel, "f0": f0_hz, "vuv": vuv_prob,
            "noise_re": nre, "noise_im": nim,
        })
        t_voc = time.perf_counter_ns()

        wav = istft_ola_np(spec_re[0], spec_im[0], self.win, self.win_sq)
        t_end = time.perf_counter_ns()

        timings = {
            "g2p_ms": (t_g2p - t0) / 1e6,
            "acoustic_ms": (t_ac - t_g2p) / 1e6,
            "vocoder_nn_ms": (t_voc - t_ac) / 1e6,
            "istft_ms": (t_end - t_voc) / 1e6,
            "total_ms": (t_end - t0) / 1e6,
            "audio_sec": len(wav) / float(SR),
        }
        return wav, timings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--enc", required=True)
    parser.add_argument("--dec", required=True)
    parser.add_argument("--voc", required=True)
    parser.add_argument("--manifest", default="data/processed_24k/metadata_val.jsonl")
    parser.add_argument("--out-json", default="")
    parser.add_argument("--out-wav-dir", default="")
    args = parser.parse_args()

    pin_pcore(0)
    engine = KazeTTSCPUEngine(args.enc, args.dec, args.voc)
    items = [json.loads(l) for l in Path(args.manifest).read_text(encoding="utf-8").splitlines() if l.strip()]

    # Warmup 3 utterances
    for it in items[:3]:
        engine.synthesize(it["text"], style_id=1 if it["subset"] == "emotion" else 0, precomputed_ids=it["phoneme_ids"])

    if args.out_wav_dir:
        Path(args.out_wav_dir).mkdir(parents=True, exist_ok=True)

    rtfs_no_g2p, rtfs_full, tot_ms_list, ac_ms_list, voc_ms_list, istft_ms_list = [], [], [], [], [], []
    for it in items:
        wav, tm = engine.synthesize(it["text"], style_id=1 if it["subset"] == "emotion" else 0)
        if args.out_wav_dir:
            sf.write(Path(args.out_wav_dir) / f"{it['utt_id']}.wav", wav, SR, subtype="PCM_16")
        a_sec = max(tm["audio_sec"], 1e-6)
        rtfs_full.append((tm["total_ms"] / 1000.0) / a_sec)
        rtfs_no_g2p.append(((tm["total_ms"] - tm["g2p_ms"]) / 1000.0) / a_sec)
        tot_ms_list.append(tm["total_ms"])
        ac_ms_list.append(tm["acoustic_ms"])
        voc_ms_list.append(tm["vocoder_nn_ms"])
        istft_ms_list.append(tm["istft_ms"])

    total_onnx_mb = sum(Path(p).stat().st_size for p in (args.enc, args.dec, args.voc)) / (1024 ** 2)
    peak_rss_mb = psutil.Process(os.getpid()).memory_info().peak_wset / (1024 ** 2)

    report = {
        "models": {"enc": args.enc, "dec": args.dec, "voc": args.voc},
        "total_onnx_mb": round(total_onnx_mb, 3),
        "enc_mb": round(Path(args.enc).stat().st_size / (1024 ** 2), 3),
        "dec_mb": round(Path(args.dec).stat().st_size / (1024 ** 2), 3),
        "voc_mb": round(Path(args.voc).stat().st_size / (1024 ** 2), 3),
        "rtf_nn_plus_istft_p50": round(float(np.percentile(rtfs_no_g2p, 50)), 5),
        "rtf_nn_plus_istft_p95": round(float(np.percentile(rtfs_no_g2p, 95)), 5),
        "rtf_full_with_g2p_p50": round(float(np.percentile(rtfs_full, 50)), 5),
        "acoustic_p50_ms": round(float(np.percentile(ac_ms_list, 50)), 2),
        "vocoder_nn_p50_ms": round(float(np.percentile(voc_ms_list, 50)), 2),
        "istft_p50_ms": round(float(np.percentile(istft_ms_list, 50)), 2),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "cpu": platform.processor(),
        "ort_version": ort.__version__,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
