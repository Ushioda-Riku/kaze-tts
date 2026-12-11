"""Quantize ONNX models (Weight-Only MatMulNBits INT8 block=32 & Dynamic Per-Channel INT8) and benchmark on i5-1340P."""
from __future__ import annotations

import os
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import (
    QuantType,
    quantize_dynamic,
    matmul_nbits_quantizer,
    quant_utils,
)


def quantize_model(fp32_path: Path, exclude_nodes: list[str] | None = None) -> dict[str, Path]:
    exclude_nodes = exclude_nodes or []
    out = {"fp32": fp32_path}

    # 1. Dynamic Per-Channel INT8 (keep output projections in FP32)
    dyn_path = fp32_path.with_name(fp32_path.stem.replace("_fp32", "") + "_dyn_int8.onnx")
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(dyn_path),
        per_channel=True,
        weight_type=QuantType.QInt8,
        nodes_to_exclude=exclude_nodes,
    )
    out["dyn_int8"] = dyn_path

    # 2. Weight-Only MatMulNBits (8-bit, block_size=32)
    try:
        wo_path = fp32_path.with_name(fp32_path.stem.replace("_fp32", "") + "_wo_int8.onnx")
        cfg = matmul_nbits_quantizer.DefaultWeightOnlyQuantConfig(
            block_size=32,
            is_symmetric=True,
            accuracy_level=4,
            quant_format=quant_utils.QuantFormat.QOperator,
            op_types_to_quantize=("MatMul",),
            bits=8,
        )
        m = quant_utils.load_model_with_shape_infer(fp32_path)
        q = matmul_nbits_quantizer.MatMulNBitsQuantizer(model=m, algo_config=cfg, nodes_to_exclude=exclude_nodes)
        q.process()
        q.model.save_model_to_file(str(wo_path))
        out["wo_int8"] = wo_path
    except Exception as e:
        print(f"Weight-Only quant skipped for {fp32_path.name}: {e}")

    return out


def bench_onnx_variants(variants: dict[str, Path], feeds: dict[str, np.ndarray], audio_sec: float = 1.0):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")

    ref = None
    for name, path in variants.items():
        sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
        for _ in range(10):
            sess.run(None, feeds)
        times = []
        for _ in range(50):
            t0 = time.perf_counter()
            outs = sess.run(None, feeds)
            times.append((time.perf_counter() - t0) * 1000.0)
        if ref is None:
            ref = outs[0]
            snr = float("inf")
        else:
            err = ref - outs[0]
            snr = float(10.0 * np.log10(np.mean(ref ** 2) / (np.mean(err ** 2) + 1e-12)))
        p50 = float(np.percentile(times, 50))
        rtf = (p50 / 1000.0) / audio_sec
        mb = path.stat().st_size / (1024 ** 2)
        print(f"  [{name:10s}] {mb:.2f} MB | P50={p50:.2f} ms | RTF={rtf:.5f} ({1/rtf:.1f}x) | SNR={snr:.1f} dB")


if __name__ == "__main__":
    import sys
    ckpt_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("checkpoints")
    if (ckpt_dir / "vocoder_fp32.onnx").exists():
        print("=== Vocoder Quantization Benchmark (1.0s audio, 1 CPU thread) ===")
        v_vars = quantize_model(ckpt_dir / "vocoder_fp32.onnx")
        bench_onnx_variants(v_vars, {
            "log_mel": np.random.randn(1, 80, 100).astype(np.float32),
            "f0": np.full((1, 1, 100), 220.0, dtype=np.float32),
            "vuv": np.ones((1, 1, 100), dtype=np.float32),
            "noise_re": np.random.randn(1, 513, 100).astype(np.float32),
            "noise_im": np.random.randn(1, 513, 100).astype(np.float32),
        })
    if (ckpt_dir / "vocoder_ultra_fp32.onnx").exists():
        print("=== Vocoder Ultra (0.491M) Quantization Benchmark (1.0s audio, 1 CPU thread) ===")
        vu_vars = quantize_model(ckpt_dir / "vocoder_ultra_fp32.onnx")
        bench_onnx_variants(vu_vars, {
            "log_mel": np.random.randn(1, 80, 100).astype(np.float32),
            "f0": np.full((1, 1, 100), 220.0, dtype=np.float32),
            "vuv": np.ones((1, 1, 100), dtype=np.float32),
            "noise_re": np.random.randn(1, 513, 100).astype(np.float32),
            "noise_im": np.random.randn(1, 513, 100).astype(np.float32),
        })
    if (ckpt_dir / "vocoder_micro_fp32.onnx").exists():
        print("=== KazeVocoderMicro (0.348M) Quantization Benchmark (1.0s audio, 1 CPU thread) ===")
        vm_vars = quantize_model(ckpt_dir / "vocoder_micro_fp32.onnx")
        bench_onnx_variants(vm_vars, {
            "log_mel": np.random.randn(1, 80, 100).astype(np.float32),
            "f0": np.full((1, 1, 100), 220.0, dtype=np.float32),
            "vuv": np.ones((1, 1, 100), dtype=np.float32),
            "noise_re": np.random.randn(1, 513, 100).astype(np.float32),
            "noise_im": np.random.randn(1, 513, 100).astype(np.float32),
        })
    if (ckpt_dir / "acoustic_dec_fp32.onnx").exists():
        print("=== Acoustic Decoder Quantization Benchmark (1.0s audio, 1 CPU thread) ===")
        a_vars = quantize_model(ckpt_dir / "acoustic_dec_fp32.onnx")
        bench_onnx_variants(a_vars, {
            "h_exp": np.random.randn(1, 128, 100).astype(np.float32),
            "rel_pos": np.linspace(0, 1, 100, dtype=np.float32).reshape(1, 1, 100),
            "log_dur_exp": np.full((1, 1, 100), 1.8, dtype=np.float32),
        })
