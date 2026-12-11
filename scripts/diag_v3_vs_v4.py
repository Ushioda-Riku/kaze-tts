"""A/B Electronic-Artifact & Speed Audit: GT Real Voice vs KazeTTS final_v3 vs final_v4 (Val 42)."""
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

from kazetts.audio import SR, build_mel_basis
from scripts.analyze_mel_artifacts import analyze_one, load_24k
from scripts.bench_e2e_win import pin_to_pcore_win11
from scripts.bench_e2e_win_v3 import KazeTTSv3Engine


def main() -> None:
    pin_to_pcore_win11(0)
    mel_fb = build_mel_basis()
    val_items = [json.loads(l) for l in Path("data/manifest_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    eng_v3 = KazeTTSv3Engine(Path("checkpoints/final_v3"), vocoder_name="vocoder_micro_fp32.onnx")
    eng_v4 = KazeTTSv3Engine(Path("checkpoints/final_v4"), vocoder_name="vocoder_micro_fp32.onnx")
    _ = eng_v3.synthesize("テスト", style_id=1)
    _ = eng_v4.synthesize("テスト", style_id=1)

    v4_wav_dir = Path("runs/final_v4_val42/wavs")
    v4_wav_dir.mkdir(parents=True, exist_ok=True)

    buckets = {"GT_Real": [], "final_v3": [], "final_v4": []}
    v4_rtfs = []
    for it in val_items:
        uid = it["utt_id"]
        sid = 1 if it["subset"] == "recitation" else 2
        gt_w = load_24k(Path(it["wav_path"]))
        v3_w = load_24k(Path(f"runs/final_v3_val42/wavs/{uid}.wav"))

        t0 = time.perf_counter()
        v4_w, _, _, _, _ = eng_v4.synthesize(it["text"], style_id=sid)
        t1 = time.perf_counter()
        sf.write(v4_wav_dir / f"{uid}.wav", v4_w, SR, subtype="PCM_16")
        v4_rtfs.append((t1 - t0) / max(len(v4_w) / float(SR), 1e-6))

        buckets["GT_Real"].append(analyze_one(gt_w, mel_fb)[0])
        buckets["final_v3"].append(analyze_one(v3_w, mel_fb)[0])
        buckets["final_v4"].append(analyze_one(v4_w, mel_fb)[0])

    def avg(lst, keys):
        vals = []
        for x in lst:
            v = x
            for k in keys:
                v = v[k]
            vals.append(v)
        return float(np.mean(vals))

    print(f"{'System':12s} | {'melFlux':>7s} | {'0-2k sfm/fStd':>13s} | {'2-4k sfm/fStd':>13s} | {'4-8k sfm/fStd':>13s} | {'8-12k sfm/eDB':>14s} | {'gd_lo':>5s}")
    summary = {}
    for name, lst in buckets.items():
        row = {
            "mel_t_flux": round(avg(lst, ["mel_t_flux"]), 4),
            "0-2k_sfm": round(avg(lst, ["bands", "0-2k", "sfm"]), 4),
            "0-2k_fStd": round(avg(lst, ["bands", "0-2k", "f_std"]), 3),
            "2-4k_sfm": round(avg(lst, ["bands", "2-4k", "sfm"]), 4),
            "2-4k_fStd": round(avg(lst, ["bands", "2-4k", "f_std"]), 3),
            "4-8k_sfm": round(avg(lst, ["bands", "4-8k", "sfm"]), 4),
            "4-8k_fStd": round(avg(lst, ["bands", "4-8k", "f_std"]), 3),
            "8-12k_sfm": round(avg(lst, ["bands", "8-12k", "sfm"]), 4),
            "8-12k_eDB": round(avg(lst, ["bands", "8-12k", "e_db"]), 2),
            "gd_lo": round(avg(lst, ["gd_std_low"]), 3),
        }
        summary[name] = row
        print(
            f"{name:12s} | {row['mel_t_flux']:7.3f} | "
            f"{row['0-2k_sfm']:.4f}/{row['0-2k_fStd']:.3f} | "
            f"{row['2-4k_sfm']:.4f}/{row['2-4k_fStd']:.3f} | "
            f"{row['4-8k_sfm']:.4f}/{row['4-8k_fStd']:.3f} | "
            f"{row['8-12k_sfm']:.4f}/{row['8-12k_eDB']:+6.1f} | "
            f"{row['gd_lo']:5.3f}"
        )

    v4_mb = sum((Path("checkpoints/final_v4") / f).stat().st_size for f in ("acoustic_enc_fp32.onnx", "acoustic_dec_fp32.onnx", "vocoder_micro_fp32.onnx")) / 1048576
    rtf_p50 = float(np.percentile(v4_rtfs, 50))
    summary["v4_efficiency"] = {
        "onnx_total_mb": round(v4_mb, 3),
        "val42_rtf_p50": round(rtf_p50, 5),
        "val42_x_realtime_p50": round(1.0 / max(rtf_p50, 1e-9), 1),
    }
    Path("runs/final_v4_val42/v3_vs_v4_artifact_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"V4 Efficiency: ONNX={v4_mb:.3f}MB | Val42 RTF_p50={rtf_p50:.5f} ({1.0/max(rtf_p50,1e-9):.1f}x)")


if __name__ == "__main__":
    main()
