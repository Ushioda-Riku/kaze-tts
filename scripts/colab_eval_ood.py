"""Evaluate 10 completely unseen OOD Japanese sentences with SpeechMOS UTMOS + Kotoba-Whisper-v2.0 full transcription."""
import json
import re
import unicodedata
import zipfile
from pathlib import Path

import jiwer
import librosa
import numpy as np
import pyopenjtalk
import torch
from transformers import pipeline as hf_pipeline


def to_kana(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"[^ァ-ヴー]", "", pyopenjtalk.g2p(text, kana=True))


def main():
    d = Path("/content/ood_audit")
    d.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile("/content/ood_audit.zip", "r") as zf:
        zf.extractall(d)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))

    utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).cuda().eval()
    asr = hf_pipeline(
        "automatic-speech-recognition",
        model="kotoba-tech/kotoba-whisper-v2.0",
        device="cuda",
        dtype=torch.float16,
        generate_kwargs={"language": "japanese", "task": "transcribe"},
    )

    tot_e = tot_r = 0
    utmos_l = []
    for it in meta:
        uid, text = it["utt_id"], it["text"]
        w16, _ = librosa.load(d / f"{uid}.wav", sr=16000, mono=True)
        with torch.no_grad():
            u = float(utmos(torch.from_numpy(w16).unsqueeze(0).cuda(), 16000).item())
        hyp = asr({"array": w16.astype(np.float32), "sampling_rate": 16000})["text"].strip()
        ref_k = to_kana(text)
        hyp_k = to_kana(hyp)
        res = jiwer.process_characters(ref_k, hyp_k)
        tot_e += res.substitutions + res.deletions + res.insertions
        tot_r += max(1, len(ref_k))
        utmos_l.append(u)
        print(f"[{uid}] UTMOS={u:.3f} CER={res.cer:.3f} | REF={text} -> HYP={hyp}", flush=True)

    print(f"\nOOD 10-Sentence Summary: Mean UTMOS={np.mean(utmos_l):.4f} | Micro Kana CER={tot_e/max(1, tot_r):.4f}", flush=True)


if __name__ == "__main__":
    main()
