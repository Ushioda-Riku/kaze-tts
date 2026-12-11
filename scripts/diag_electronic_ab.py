"""Isolate sources of subtle electronic/buzzy artifacts: GT vs GT-Mel CopySynth vs V3+Micro vs V3+FreeV."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.signal import stft

from kazetts.audio import HOP_LENGTH, N_FFT, SR, build_mel_basis, fast_istft_np
from scripts.analyze_mel_artifacts import analyze_one, load_24k
from scripts.bench_e2e_win import create_ort_session
from scripts.bench_e2e_win_v3 import KazeTTSv3Engine


def main() -> None:
    mel_fb = build_mel_basis()
    eng = KazeTTSv3Engine(Path("checkpoints/final_v3"), vocoder_name="vocoder_micro_fp32.onnx")
    sess_freev = create_ort_session(Path("checkpoints/final_v2/vocoder_fp32.onnx"))
    val_items = [json.loads(l) for l in Path("data/manifest_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][:12]

    buckets = {"GT_Real": [], "V3_Ac+MicroVoc(0.35M)": [], "V3_Ac+FreeV(0.66M)": []}
    for it in val_items:
        gt_w = load_24k(Path(it["wav_path"]))
        sid = 1 if it["subset"] == "recitation" else 2
        w_mic, _, _, _, _ = eng.synthesize(it["text"], style_id=sid)

        eng.sess_voc, orig = sess_freev, eng.sess_voc
        w_fv, _, _, _, _ = eng.synthesize(it["text"], style_id=sid)
        eng.sess_voc = orig

        buckets["GT_Real"].append(analyze_one(gt_w, mel_fb)[0])
        buckets["V3_Ac+MicroVoc(0.35M)"].append(analyze_one(w_mic, mel_fb)[0])
        buckets["V3_Ac+FreeV(0.66M)"].append(analyze_one(w_fv, mel_fb)[0])

    def avg(lst, keys):
        vals = []
        for x in lst:
            v = x
            for k in keys:
                v = v[k]
            vals.append(v)
        return float(np.mean(vals))

    print(f"{'System':24s} | {'melFlux':>7s} | {'0-2k sfm/fStd':>13s} | {'2-4k sfm/fStd':>13s} | {'4-8k sfm/fStd':>13s} | {'8-12k sfm/eDB':>14s} | {'gd_lo':>5s}")
    for name, lst in buckets.items():
        print(
            f"{name:24s} | {avg(lst,['mel_t_flux']):7.3f} | "
            f"{avg(lst,['bands','0-2k','sfm']):.4f}/{avg(lst,['bands','0-2k','f_std']):.3f} | "
            f"{avg(lst,['bands','2-4k','sfm']):.4f}/{avg(lst,['bands','2-4k','f_std']):.3f} | "
            f"{avg(lst,['bands','4-8k','sfm']):.4f}/{avg(lst,['bands','4-8k','f_std']):.3f} | "
            f"{avg(lst,['bands','8-12k','sfm']):.4f}/{avg(lst,['bands','8-12k','e_db']):+6.1f} | "
            f"{avg(lst,['gd_std_low']):5.3f}"
        )


if __name__ == "__main__":
    main()
