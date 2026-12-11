"""Precompute 16-dim dense per-phoneme prosody features for ITA 424 + OOD 30 + User Demo 3.

Verifies 100% 1-to-1 phoneme_ids alignment with kazetts.g2p.text_to_ids_openjtalk
and zero NaN/Inf values before saving to data/prosody_pack_424_ood30.npz.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from kazetts.g2p import text_to_ids_openjtalk
from kazetts.ood_benchmark import OOD_30_SENTENCES
from kazetts.prosody import text_to_phonemes_and_prosody_openjtalk

DEMO_3 = [
    ("demo_01_tokyo", "東京特許許可局"),
    ("demo_02_sensei", "せんせいあのね"),
    ("demo_03_adabana", "徒花がさくね"),
]


def main() -> None:
    out_arrays = {}
    mismatch = 0

    for split in ("train", "val"):
        lines = Path(f"data/manifest_{split}.jsonl").read_text(encoding="utf-8").splitlines()
        for line in lines:
            if not line.strip():
                continue
            r = json.loads(line)
            uid = r["utt_id"]
            text = r["text"]
            ids_ref, phs_ref = text_to_ids_openjtalk(text)
            ids_new, phs_new, pros = text_to_phonemes_and_prosody_openjtalk(text)
            if ids_ref != ids_new:
                mismatch += 1
                print(f"MISMATCH {uid}: {phs_ref} != {phs_new}")
            assert np.all(np.isfinite(pros)), f"Non-finite prosody in {uid}"
            out_arrays[f"pros_{uid}"] = pros.astype(np.float32)
            out_arrays[f"ids_{uid}"] = np.array(ids_new, dtype=np.int64)

    for uid, text in OOD_30_SENTENCES + DEMO_3:
        ids_ref, _ = text_to_ids_openjtalk(text)
        ids_new, phs_new, pros = text_to_phonemes_and_prosody_openjtalk(text)
        assert ids_ref == ids_new, f"Mismatch on {uid}"
        assert np.all(np.isfinite(pros)), f"Non-finite prosody in {uid}"
        out_arrays[f"pros_{uid}"] = pros.astype(np.float32)
        out_arrays[f"ids_{uid}"] = np.array(ids_new, dtype=np.int64)
        if uid.startswith("demo_"):
            print(f"=== {uid}: {text} (L={len(phs_new)}) ===")
            segs = []
            for idx, p in enumerate(phs_new):
                h = int(round(pros[7, idx]))
                nuc = "*" if pros[1, idx] > 0.5 else ""
                bpm = f"({pros[15, idx]:+.1f})" if abs(pros[15, idx]) > 0.05 else ""
                segs.append(f"{p}:{h}{nuc}{bpm}")
            print("  ", " ".join(segs))

    assert mismatch == 0, f"Found {mismatch} phoneme_ids mismatches!"
    out_path = Path("data/prosody_pack_424_ood30.npz")
    np.savez_compressed(out_path, **out_arrays)
    print(f"OK: Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB, {len(out_arrays)//2} utterances, 0 mismatches)")


if __name__ == "__main__":
    main()
