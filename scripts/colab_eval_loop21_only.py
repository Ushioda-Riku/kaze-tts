"""Evaluate & export already-trained Loop 21 WavLM-E2E checkpoints (Val 42 d=1.00/1.15 + OOD 30 d=1.10)."""
from __future__ import annotations

import json
import re
import sys
import unicodedata
import zipfile
from pathlib import Path

import jiwer
import librosa
import numpy as np
import pyopenjtalk
import soundfile as sf
import torch
from transformers import pipeline as hf_pipeline

sys.path.insert(0, "/content")
from kazetts.acoustic import NanoConvAcousticModel
from kazetts.audio import N_MELS, SR, build_mel_basis, build_mel_pinv
from kazetts.g2p import VOCAB_SIZE, text_to_ids_openjtalk
from kazetts.ood_benchmark import OOD_30_SENTENCES
from kazetts.vocoder import LiteSFFreeVVocoder
from scripts.colab_eval_quality import evaluate_dir
from scripts.colab_export_e2e import AcousticDecoderONNX, AcousticEncoderONNX


def to_kana(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"[^ァ-ヴー]", "", pyopenjtalk.g2p(text, kana=True))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path("/content/ita_24k")
    stats = json.loads((data_dir / "stats.json").read_text(encoding="utf-8"))
    mel_m_t = torch.tensor(stats["mel_mean"], device=device).view(1, N_MELS, 1)
    mel_s_t = torch.tensor(stats["mel_std"], device=device).view(1, N_MELS, 1)
    f0_m, f0_s = float(stats["log_f0_mean"]), float(stats["log_f0_std"])
    mel_pinv = torch.from_numpy(build_mel_pinv(build_mel_basis(), rcond=1e-4)).to(device)

    ema_ac = NanoConvAcousticModel(vocab_size=VOCAB_SIZE, dropout=0.20).to(device).eval()
    ema_ac.load_state_dict(torch.load("/content/acoustic_loop21_wavlm.pt", map_location=device))
    ema_voc = LiteSFFreeVVocoder(mel_pinv=mel_pinv).to(device).eval()
    ema_voc.load_state_dict(torch.load("/content/vocoder_loop21_wavlm.pt", map_location=device))

    va_rows = [json.loads(l) for l in (data_dir / "metadata_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    for dscale, tag in [(1.0, "loop21_wavlm_e2e_d100"), (1.15, "loop21_wavlm_e2e_d115")]:
        wdir = Path(f"/content/eval_{tag}")
        wdir.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            for r in va_rows:
                ph = torch.tensor([r["phoneme_ids"]], dtype=torch.long, device=device)
                out = ema_ac(ph, duration_scale=dscale)
                lm = out["mel_final"] * mel_s_t + mel_m_t
                vb = (out["vuv_prob"] > 0.5).float()
                f0h = torch.exp(out["log_f0_pred"] * f0_s + f0_m) * vb
                wh, _, _ = ema_voc.synthesize_torch(lm, f0h, vb)
                sf.write(wdir / f"{r['utt_id']}.wav", wh.squeeze(0).cpu().numpy(), SR, subtype="PCM_16")

    ood_dir = Path("/content/eval_loop21_ood30")
    ood_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for uid, text in OOD_30_SENTENCES:
            ids, _ = text_to_ids_openjtalk(text)
            ph = torch.tensor([ids], dtype=torch.long, device=device)
            out = ema_ac(ph, duration_scale=1.10)
            lm = out["mel_final"] * mel_s_t + mel_m_t
            vb = (out["vuv_prob"] > 0.5).float()
            f0h = torch.exp(out["log_f0_pred"] * f0_s + f0_m) * vb
            wh, _, _ = ema_voc.synthesize_torch(lm, f0h, vb)
            sf.write(ood_dir / f"{uid}.wav", wh.squeeze(0).cpu().numpy(), SR, subtype="PCM_16")

    utmos_m = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).cuda().eval()
    asr_p = hf_pipeline(
        "automatic-speech-recognition",
        model="kotoba-tech/kotoba-whisper-v2.0",
        device="cuda",
        dtype=torch.float16,
        generate_kwargs={"language": "japanese", "task": "transcribe"},
    )

    sums = {}
    for tag in ["loop21_wavlm_e2e_d100", "loop21_wavlm_e2e_d115"]:
        sums[tag] = evaluate_dir(Path(f"/content/eval_{tag}"), Path(f"/content/quality_{tag}.json"), is_vocoder_only=False, skip_asr=False, asr_pipe=asr_p, utmos_model=utmos_m)

    tot_e = tot_r = 0
    ood_u = []
    for uid, text in OOD_30_SENTENCES:
        w16, _ = librosa.load(ood_dir / f"{uid}.wav", sr=16000, mono=True)
        with torch.no_grad():
            u = float(utmos_m(torch.from_numpy(w16).unsqueeze(0).cuda(), 16000).item())
        hyp = asr_p({"array": w16.astype(np.float32), "sampling_rate": 16000})["text"].strip()
        rk, hk = to_kana(text), to_kana(hyp)
        res = jiwer.process_characters(rk, hk)
        tot_e += res.substitutions + res.deletions + res.insertions
        tot_r += max(1, len(rk))
        ood_u.append(u)
        print(f"[{uid}] UTMOS={u:.3f} CER={res.cer:.3f} | {text} -> {hyp}", flush=True)
    sums["loop21_ood30_d110"] = {"utmos_mean": round(float(np.mean(ood_u)), 4), "kana_cer_micro": round(tot_e / max(1, tot_r), 4)}
    Path("/content/loop21_summary.json").write_text(json.dumps(sums, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== LOOP 21 SUMMARY ===", flush=True)
    print(json.dumps(sums, ensure_ascii=False, indent=2), flush=True)

    out_onnx = Path("/content/loop21_onnx")
    out_onnx.mkdir(parents=True, exist_ok=True)
    enc = AcousticEncoderONNX(ema_ac.cpu()).eval()
    dec = AcousticDecoderONNX(ema_ac.cpu(), stats).eval()
    torch.onnx.export(enc, (torch.randint(1, VOCAB_SIZE, (1, 32), dtype=torch.long),), str(out_onnx / "acoustic_enc_fp32.onnx"), input_names=["phoneme_ids"], output_names=["h_enc", "log_dur"], dynamic_axes={"phoneme_ids": {1: "T_p"}, "h_enc": {2: "T_p"}, "log_dur": {1: "T_p"}}, opset_version=17, do_constant_folding=True, dynamo=False)
    torch.onnx.export(dec, (torch.randn(1, 128, 100), torch.rand(1, 1, 100), torch.rand(1, 1, 100)), str(out_onnx / "acoustic_dec_fp32.onnx"), input_names=["h_exp", "rel_pos", "log_dur_exp"], output_names=["log_mel", "f0_hz", "vuv"], dynamic_axes={"h_exp": {2: "T"}, "rel_pos": {2: "T"}, "log_dur_exp": {2: "T"}, "log_mel": {2: "T"}, "f0_hz": {2: "T"}, "vuv": {2: "T"}}, opset_version=17, do_constant_folding=True, dynamo=False)
    dummy_v = (torch.randn(1, 80, 100), torch.full((1, 1, 100), 220.0), torch.ones(1, 1, 100), torch.randn(1, 513, 100), torch.randn(1, 513, 100))
    dyn_v = {"log_mel": {2: "T"}, "f0": {2: "T"}, "vuv": {2: "T"}, "noise_re": {2: "T"}, "noise_im": {2: "T"}, "spec_re": {2: "T"}, "spec_im": {2: "T"}}
    torch.onnx.export(ema_voc.cpu(), dummy_v, str(out_onnx / "vocoder_fp32.onnx"), input_names=["log_mel", "f0", "vuv", "noise_re", "noise_im"], output_names=["spec_re", "spec_im"], dynamic_axes=dyn_v, opset_version=17, do_constant_folding=True, dynamo=False)
    pkg = Path("/content/loop21_final.zip")
    with zipfile.ZipFile(pkg, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in list(out_onnx.glob("*.onnx")) + [Path("/content/loop21_summary.json")]:
            zf.write(p, p.name)
    print(f"Packed {pkg} ({pkg.stat().st_size/(1024**2):.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
