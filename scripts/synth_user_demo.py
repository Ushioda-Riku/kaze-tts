"""Synthesize user demo phrases with KazeTTS final_v3 Prosody Pitch-First Micro ONNX."""
from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import pyopenjtalk
import soundfile as sf

from kazetts.audio import SR
from scripts.bench_e2e_win import pin_to_pcore_win11
from scripts.bench_e2e_win_v3 import KazeTTSv3Engine


def main() -> None:
    pin_to_pcore_win11(0)
    ckpt_dir = Path("checkpoints/final_v4")
    out_dir = Path("runs/user_demo")
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = KazeTTSv3Engine(ckpt_dir, vocoder_name="vocoder_micro_fp32.onnx")

    # Warmup
    _ = engine.synthesize("テスト", style_id=1)

    phrases = [
        ("01_tokyo_tokkyo_kyokakyoku", "東京特許許可局", 1),
        ("02_sensei_ano_ne", "せんせいあのね", 2),
        ("03_adabana_ga_saku_ne", "徒花がさくね", 2),
    ]

    results = []
    for stem, text, style_id in phrases:
        kana = pyopenjtalk.g2p(text, kana=True)
        t0 = time.perf_counter()
        wav, phs, durs, f0_hz, vuv = engine.synthesize(text, style_id=style_id)
        t1 = time.perf_counter()
        infer_ms = (t1 - t0) * 1000.0
        audio_sec = len(wav) / float(SR)
        rtf = (t1 - t0) / max(audio_sec, 1e-6)

        wav_path = out_dir / f"{stem}.wav"
        sf.write(wav_path, wav, SR, subtype="PCM_16")
        b64 = base64.b64encode(wav_path.read_bytes()).decode("ascii")
        (out_dir / f"{stem}.wav.b64").write_text(b64, encoding="ascii")

        vf0 = f0_hz[vuv > 0.5] if np.any(vuv > 0.5) else f0_hz
        pos = 0
        segs = []
        for p, d in zip(phs, durs):
            if d <= 0:
                continue
            sf0 = f0_hz[pos : pos + int(d)]
            sv = vuv[pos : pos + int(d)]
            m = float(sf0[sv > 0.5].mean()) if np.any(sv > 0.5) else 0.0
            segs.append(f"{p}:{m:.0f}")
            pos += int(d)

        info = {
            "file": str(wav_path),
            "text": text,
            "kana": kana,
            "style_id": style_id,
            "phonemes": " ".join(phs),
            "per_ph_f0_hz": " ".join(segs),
            "f0_mean_hz": round(float(vf0.mean()), 1),
            "f0_std_hz": round(float(vf0.std()), 1),
            "f0_range_hz": round(float(vf0.max() - vf0.min()), 1),
            "audio_sec": round(audio_sec, 3),
            "infer_ms": round(infer_ms, 2),
            "rtf": round(rtf, 5),
            "x_realtime": round(1.0 / max(rtf, 1e-9), 1),
            "wav_bytes": wav_path.stat().st_size,
            "b64_chars": len(b64),
        }
        results.append(info)
        print(json.dumps(info, ensure_ascii=False))

    (out_dir / "demo_v3_metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
