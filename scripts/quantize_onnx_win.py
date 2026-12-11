"""Windows 11 (Intel Core i5-1340P) ONNX Quantization & FP32 vs INT8 Benchmark Suite.

Generates:
  - FP32 (baseline)
  - Dynamic Per-Channel INT8 (excluding sensitive final output projections)
  - Weight-Only Blockwise INT8 (MatMulNBits bits=8, block_size=32) if available in ORT
Benchmarks each on P-core #0 single thread and measures SNR vs FP32 reference!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic

from bench_cpu_win import bench_vocoder


def quantize_model(fp32_path: Path, exclude_substrings=("amp_out", "phase_out", "mel_head", "postnet")):
    model = onnx.load(str(fp32_path))
    exclude_nodes = []
    for node in model.graph.node:
        if any(s in node.name for s in exclude_substrings):
            exclude_nodes.append(node.name)

    dyn_int8 = fp32_path.with_name(fp32_path.stem + "_dyn_int8.onnx")
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(dyn_int8),
        per_channel=True,
        weight_type=QuantType.QInt8,
        nodes_to_exclude=exclude_nodes,
    )
    variants = {"fp32": fp32_path, "dyn_pc_int8": dyn_int8}

    # Try MatMulNBits weight-only INT8 (block_size=32)
    try:
        from onnxruntime.quantization import matmul_nbits_quantizer, quant_utils

        wo_int8 = fp32_path.with_name(fp32_path.stem + "_wo_int8_b32.onnx")
        cfg = matmul_nbits_quantizer.DefaultWeightOnlyQuantConfig(
            block_size=32,
            is_symmetric=True,
            accuracy_level=4,
            quant_format=quant_utils.QuantFormat.QOperator,
            op_types_to_quantize=("MatMul",),
            bits=8,
        )
        m = quant_utils.load_model_with_shape_infer(str(fp32_path))
        q = matmul_nbits_quantizer.MatMulNBitsQuantizer(model=m, algo_config=cfg, nodes_to_exclude=exclude_nodes)
        q.process()
        q.model.save_model_to_file(str(wo_int8))
        variants["wo_int8_b32"] = wo_int8
    except Exception as e:
        print(f"MatMulNBits skipped: {e}")

    return variants


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    fp32 = Path(args.onnx)
    variants = quantize_model(fp32)
    results = {}
    ref_re = None
    for name, path in variants.items():
        res, out_re = bench_vocoder(path, n_frames=300, warmup=10, iters=40)
        if ref_re is None:
            ref_re = out_re
            res["snr_vs_fp32_db"] = None
        else:
            err = ref_re - out_re
            snr = 10.0 * np.log10(np.mean(ref_re ** 2) / (np.mean(err ** 2) + 1e-12))
            res["snr_vs_fp32_db"] = round(float(snr), 2)
        results[name] = res
        print(
            f"[{name:12s}] size={res['onnx_size_mb']:.2f}MB | "
            f"RTF_p50={res['rtf_p50']:.5f} ({1.0/res['rtf_p50']:.1f}x) | "
            f"TTFA_16f={res['ttfa_16f_p50_ms']:.2f}ms | SNR={res['snr_vs_fp32_db']}"
        )

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
