"""Synthesize 10 completely unseen OOD Japanese sentences using Windows ONNX (checkpoints/final_v2) for ASR & human-legibility audit."""
import json
import os
from pathlib import Path
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import soundfile as sf
from kazetts.audio import SR, fast_istft_np
from kazetts.g2p import text_to_ids_openjtalk
from scripts.bench_e2e_win import create_ort_session, length_regulate_np

from kazetts.ood_benchmark import OOD_30_SENTENCES as OOD_TEXTS


def main():
    ckpt_dir = Path("checkpoints/final_v2")
    sess_enc = create_ort_session(ckpt_dir / "acoustic_enc_fp32.onnx")
    sess_dec = create_ort_session(ckpt_dir / "acoustic_dec_fp32.onnx")
    sess_voc = create_ort_session(ckpt_dir / "vocoder_micro_fp32.onnx")

    out_dir = Path("runs/ood_audit_wavs")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    meta = []

    for uid, text in OOD_TEXTS:
        ids, phs = text_to_ids_openjtalk(text)
        ph = np.array([ids], dtype=np.int64)
        h_enc, log_dur = sess_enc.run(None, {"phoneme_ids": ph})
        h_exp, rel_pos, log_dur_exp = length_regulate_np(h_enc, log_dur, ph)
        T = h_exp.shape[2]
        pad_t = T % 2
        if pad_t:
            h_exp = np.pad(h_exp, ((0, 0), (0, 0), (0, 1)), mode="edge")
            rel_pos = np.pad(rel_pos, ((0, 0), (0, 0), (0, 1)), mode="edge")
            log_dur_exp = np.pad(log_dur_exp, ((0, 0), (0, 0), (0, 1)), mode="edge")
        log_mel, f0_hz, vuv = sess_dec.run(None, {"h_exp": h_exp, "rel_pos": rel_pos, "log_dur_exp": log_dur_exp})
        if pad_t:
            log_mel, f0_hz, vuv = log_mel[:, :, :T], f0_hz[:, :, :T], vuv[:, :, :T]
        n_re = rng.standard_normal((1, 513, T), dtype=np.float32)
        n_im = rng.standard_normal((1, 513, T), dtype=np.float32)
        spec_re, spec_im = sess_voc.run(None, {"log_mel": log_mel, "f0": f0_hz, "vuv": vuv, "noise_re": n_re, "noise_im": n_im})
        mag = np.sqrt(spec_re[0] ** 2 + spec_im[0] ** 2 + 1e-8)
        wav = fast_istft_np(np.log(np.maximum(mag, 1e-5)), spec_re[0] / np.maximum(mag, 1e-8), spec_im[0] / np.maximum(mag, 1e-8))
        sf.write(out_dir / f"{uid}.wav", wav, SR, subtype="PCM_16")
        meta.append({"utt_id": uid, "text": text})
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Synthesized {len(meta)} OOD wavs in {out_dir}")


if __name__ == "__main__":
    main()
