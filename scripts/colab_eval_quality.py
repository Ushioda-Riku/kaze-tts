"""Fast Automated Quality Evaluation Harness on Colab GPU (ITA Held-out 42 utterances).

Caches reference WORLD features on first call so subsequent loop evaluations finish in ~25-35s!
"""
from __future__ import annotations

import gc
import json
import os
import re
import unicodedata
from pathlib import Path

import auraloss
import jiwer
import librosa
import numpy as np
import pyopenjtalk
import pysptk
import pyworld as pw
import torch
from sklearn.metrics import f1_score
from transformers import pipeline as hf_pipeline

DATA_ROOT = Path("/content/data")
REF_CACHE = Path("/content/features/val_world_cache.pt")
SR_EVAL = 24000


def to_kana(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    kana = pyopenjtalk.g2p(text, kana=True)
    return re.sub(r"[^ァ-ヴー]", "", kana)


def extract_world_fast(x: np.ndarray):
    x64 = x.astype(np.float64)
    f0, t = pw.dio(x64, SR_EVAL, frame_period=10.0)
    f0 = pw.stonemask(x64, f0, t, SR_EVAL)
    sp = pw.cheaptrick(x64, f0, t, SR_EVAL)
    mcep = pysptk.sp2mc(sp, order=24, alpha=0.466)[:, 1:]
    return f0.astype(np.float32), mcep.astype(np.float32)


def get_ref_cache(items):
    if REF_CACHE.exists():
        return torch.load(REF_CACHE, weights_only=False)
    cache = {}
    for it in items:
        ref, _ = librosa.load(DATA_ROOT / it["wav_rel"], sr=SR_EVAL, mono=True)
        f0_r, mc_r = extract_world_fast(ref)
        cache[it["utt_id"]] = {"wav": ref.astype(np.float32), "f0": f0_r, "mcep": mc_r}
    torch.save(cache, REF_CACHE)
    return cache


def evaluate_dir(eval_dir: Path, eval_out: Path, is_vocoder_only: bool = False, skip_asr: bool = False, asr_pipe=None, utmos_model=None):
    items = [json.loads(l) for l in (DATA_ROOT / "metadata_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ref_cache = get_ref_cache(items)
    per_utt = {it["utt_id"]: {"utt_id": it["utt_id"], "subset": it["subset"]} for it in items}

    # 1. UTMOS
    own_utmos = utmos_model is None
    if own_utmos:
        utmos_model = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).cuda().eval()
    with torch.no_grad():
        for it in items:
            w, _ = librosa.load(eval_dir / f"{it['utt_id']}.wav", sr=16000, mono=True)
            s = utmos_model(torch.from_numpy(w).unsqueeze(0).cuda(), 16000).item()
            per_utt[it["utt_id"]]["utmos"] = round(float(s), 4)
    if own_utmos:
        del utmos_model
        gc.collect()
        torch.cuda.empty_cache()

    # 2. Japanese Kana CER via kotoba-whisper-v2.0
    if not skip_asr:
        own_asr = asr_pipe is None
        if own_asr:
            asr_pipe = hf_pipeline(
                "automatic-speech-recognition",
                model="kotoba-tech/kotoba-whisper-v2.0",
                device="cuda",
                dtype=torch.float16,
                generate_kwargs={"language": "japanese", "task": "transcribe"},
            )
        tot_edits, tot_ref = 0, 0
        for it in items:
            w16, _ = librosa.load(eval_dir / f"{it['utt_id']}.wav", sr=16000, mono=True)
            res = asr_pipe({"array": w16.astype(np.float32), "sampling_rate": 16000})
            hyp_kana = to_kana(res["text"].strip())
            ref_kana = re.sub(r"[^ァ-ヴー]", "", it["kana"])
            out = jiwer.process_characters(ref_kana, hyp_kana)
            per_utt[it["utt_id"]]["kana_cer"] = round(float(out.cer), 4)
            tot_edits += out.substitutions + out.deletions + out.insertions
            tot_ref += max(1, len(ref_kana))
        micro_cer = tot_edits / max(1, tot_ref)
        if own_asr:
            del asr_pipe
            gc.collect()
            torch.cuda.empty_cache()
    else:
        micro_cer = None

    # 3. Acoustic Fidelity
    mrstft_fn = auraloss.freq.MultiResolutionSTFTLoss(
        fft_sizes=[512, 1024, 2048], hop_sizes=[128, 256, 512], win_lengths=[512, 1024, 2048]
    ).cuda()
    for it in items:
        uid = it["utt_id"]
        rc = ref_cache[uid]
        hyp, _ = librosa.load(eval_dir / f"{uid}.wav", sr=SR_EVAL, mono=True)
        f0_h, mc_h = extract_world_fast(hyp)
        _, wp = librosa.sequence.dtw(rc["mcep"].T, mc_h.T, metric="euclidean")
        wp = wp[::-1]
        ir, ih = wp[:, 0], wp[:, 1]
        diff = rc["mcep"][ir] - mc_h[ih]
        mcd = float((10.0 * np.sqrt(2.0) / np.log(10.0)) * np.mean(np.linalg.norm(diff, axis=1)))
        vr = (rc["f0"][ir] > 0).astype(int)
        vh = (f0_h[ih] > 0).astype(int)
        vuv_f1 = float(f1_score(vr, vh, zero_division=0))
        both = (vr == 1) & (vh == 1)
        lf0_rmse = float(np.sqrt(np.mean((np.log(rc["f0"][ir][both]) - np.log(f0_h[ih][both])) ** 2))) if np.any(both) else float("nan")
        mr = None
        if is_vocoder_only:
            ml = min(len(rc["wav"]), len(hyp))
            with torch.no_grad():
                mr = float(mrstft_fn(
                    torch.from_numpy(hyp[:ml]).view(1, 1, -1).cuda(),
                    torch.from_numpy(rc["wav"][:ml]).view(1, 1, -1).cuda(),
                ).item())
        per_utt[uid].update({
            "mcd_db": round(mcd, 3),
            "log_f0_rmse": round(lf0_rmse, 4),
            "vuv_f1": round(vuv_f1, 4),
            "mr_stft": round(mr, 4) if mr is not None else None,
        })

    rows = list(per_utt.values())
    summary = {
        "eval_dir": str(eval_dir),
        "utmos_mean": round(float(np.mean([r["utmos"] for r in rows])), 4),
        "kana_cer_micro": round(float(micro_cer), 4) if micro_cer is not None else None,
        "mcd_db_mean": round(float(np.mean([r["mcd_db"] for r in rows])), 3),
        "log_f0_rmse_mean": round(float(np.nanmean([r["log_f0_rmse"] for r in rows])), 4),
        "vuv_f1_mean": round(float(np.mean([r["vuv_f1"] for r in rows])), 4),
        "mr_stft_mean": round(float(np.mean([r["mr_stft"] for r in rows])), 4) if is_vocoder_only else None,
    }
    eval_out.parent.mkdir(parents=True, exist_ok=True)
    eval_out.write_text(json.dumps({"summary": summary, "utterances": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"EVAL [{eval_out.parent.name}]: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


if __name__ == "__main__":
    evaluate_dir(
        Path(os.environ["EVAL_DIR"]),
        Path(os.environ["EVAL_OUT"]),
        is_vocoder_only=os.environ.get("IS_VOCODER_ONLY", "0") == "1",
        skip_asr=os.environ.get("SKIP_ASR", "0") == "1",
    )
