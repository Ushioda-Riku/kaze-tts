"""Preprocess ITA 424 wavs locally: 44.1kHz -> 24kHz, silence trim, RMS norm, G2P+accent extraction.

Produces:
  data/processed_24k/wavs/<utt_id>.wav  (24kHz PCM_16 mono)
  data/processed_24k/metadata_train.jsonl
  data/processed_24k/metadata_val.jsonl
  data/ita_24k_bundle.zip               (ready to upload to Colab GPU)
"""
from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from kazetts.audio import SR, trim_silence_and_normalize
from kazetts.g2p import text_to_ids_openjtalk

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
OUT = DATA / "processed_24k"
WAV_OUT = OUT / "wavs"


def process_split(in_manifest: Path, out_manifest: Path):
    WAV_OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    total_sec = 0.0
    for line in in_manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        wav, sr = sf.read(item["wav_path"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != SR:
            # 44100 -> 24000: gcd(44100, 24000) = 300 -> up=80, down=147
            g = int(np.gcd(sr, SR))
            wav = resample_poly(wav, SR // g, sr // g).astype(np.float32)

        wav = trim_silence_and_normalize(wav, sr=SR, top_db=38.0, margin_sec=0.05, target_rms_db=-20.0)
        out_wav = WAV_OUT / f"{item['utt_id']}.wav"
        sf.write(out_wav, wav, SR, subtype="PCM_16")

        ids, ph = text_to_ids_openjtalk(item["text"])
        dur = len(wav) / float(SR)
        total_sec += dur
        rows.append({
            "utt_id": item["utt_id"],
            "subset": item["subset"],
            "wav_rel": f"wavs/{item['utt_id']}.wav",
            "duration_sec": round(dur, 4),
            "n_samples": int(len(wav)),
            "text": item["text"],
            "kana": item["kana"],
            "phonemes": ph,
            "phoneme_ids": ids,
        })

    with open(out_manifest, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows), total_sec


def main():
    n_tr, dur_tr = process_split(DATA / "manifest_train.jsonl", OUT / "metadata_train.jsonl")
    n_va, dur_va = process_split(DATA / "manifest_val.jsonl", OUT / "metadata_val.jsonl")
    print(f"Processed Train: {n_tr} ({dur_tr/60:.2f} min), Val: {n_va} ({dur_va/60:.2f} min)")

    bundle = DATA / "ita_24k_bundle.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for fn in ["metadata_train.jsonl", "metadata_val.jsonl"]:
            z.write(OUT / fn, fn)
        for wf in sorted(WAV_OUT.glob("*.wav")):
            z.write(wf, f"wavs/{wf.name}")
    print(f"Created bundle: {bundle} ({bundle.stat().st_size / (1024**2):.2f} MB)")


if __name__ == "__main__":
    main()
