"""Loop 20: Evaluate Loop 19 CFM (4-NFE & 2-NFE) + WavLM-GAN Vocoders on Held-out 42 + 10 Unseen OOD Sentences."""
from __future__ import annotations

import gc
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
from kazetts.acoustic_cfm import NanoConvCFMModel
from kazetts.audio import N_MELS, SR, build_mel_basis, build_mel_pinv
from kazetts.g2p import VOCAB_SIZE, text_to_ids_openjtalk
from kazetts.vocoder import LiteSFFreeVVocoder
from kazetts.vocoder_micro import KazeVocoderMicro
from scripts.colab_eval_quality import evaluate_dir

from kazetts.ood_benchmark import OOD_30_SENTENCES as OOD_TEXTS


def to_kana(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"[^ァ-ヴー]", "", pyopenjtalk.g2p(text, kana=True))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = Path("/content/loop20_eval")
    out_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile("/content/loop19_cfm_out.zip", "r") as zf:
        zf.extractall(out_root)
    if Path("/content/loop20_joint_out.zip").exists():
        with zipfile.ZipFile("/content/loop20_joint_out.zip", "r") as zf:
            zf.extractall(out_root)

    stats = json.loads(Path("/content/ita_24k/stats.json").read_text(encoding="utf-8"))
    mel_mean_t = torch.tensor(stats["mel_mean"], device=device).view(1, N_MELS, 1)
    mel_std_t = torch.tensor(stats["mel_std"], device=device).view(1, N_MELS, 1)
    f0_mean, f0_std = float(stats["log_f0_mean"]), float(stats["log_f0_std"])
    mel_pinv = torch.from_numpy(build_mel_pinv(build_mel_basis(), rcond=1e-4)).to(device)

    cfm = NanoConvCFMModel(vocab_size=VOCAB_SIZE, dropout=0.20).to(device).eval()
    cfm.load_state_dict(torch.load(out_root / "checkpoints/acoustic_cfm_loop19_best.pt", map_location=device))

    voc_wf = LiteSFFreeVVocoder(mel_pinv=mel_pinv).to(device).eval()
    voc_wf.load_state_dict(torch.load("/content/vocoder_wavlm_freev.pt", map_location=device))

    voc_wm = KazeVocoderMicro(mel_pinv=mel_pinv, dim=112, n_layers=4, amp_rank=40, phase_rank=48).to(device).eval()
    voc_wm.reparameterize()
    voc_wm.load_state_dict(torch.load("/content/vocoder_wavlm_micro.pt", map_location=device))

    val_rows = [json.loads(l) for l in Path("/content/ita_24k/metadata_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # Synthesize Held-out 42 for CFM-4 + WavLM-FreeV and CFM-4 + WavLM-Micro
    for tag, vm, nfe in [
        ("loop20_cfm4_wavlm_freev", voc_wf, 4),
        ("loop20_cfm4_wavlm_micro", voc_wm, 4),
    ]:
        wdir = out_root / "eval_wavs" / tag
        wdir.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(42)
        with torch.no_grad():
            for r in val_rows:
                ph = torch.tensor([r["phoneme_ids"]], dtype=torch.long, device=device)
                st = torch.tensor([1 if r["subset"] == "emotion" else 0], dtype=torch.long, device=device)
                out = cfm.sample_euler(ph, style_ids=st, n_steps=nfe, noise_scale=0.667)
                log_mel = out["mel_final"] * mel_std_t + mel_mean_t
                vuv_bin = (out["vuv_prob"] > 0.5).float()
                f0_hz = torch.exp(out["log_f0_pred"] * f0_std + f0_mean) * vuv_bin
                wav, _, _ = vm.synthesize_torch(log_mel, f0_hz, vuv_bin)
                sf.write(wdir / f"{r['utt_id']}.wav", wav.squeeze(0).cpu().numpy(), SR, subtype="PCM_16")

    # Synthesize 10 OOD sentences with CFM4 + WavLM-Micro
    ood_dir = out_root / "ood_cfm4_micro"
    ood_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    with torch.no_grad():
        for uid, text in OOD_TEXTS:
            ids, _ = text_to_ids_openjtalk(text)
            ph = torch.tensor([ids], dtype=torch.long, device=device)
            st = torch.tensor([0], dtype=torch.long, device=device)
            out = cfm.sample_euler(ph, style_ids=st, n_steps=4, noise_scale=0.667)
            log_mel = out["mel_final"] * mel_std_t + mel_mean_t
            vuv_bin = (out["vuv_prob"] > 0.5).float()
            f0_hz = torch.exp(out["log_f0_pred"] * f0_std + f0_mean) * vuv_bin
            wav, _, _ = voc_wf.synthesize_torch(log_mel, f0_hz, vuv_bin)
            sf.write(ood_dir / f"{uid}.wav", wav.squeeze(0).cpu().numpy(), SR, subtype="PCM_16")

    utmos_model = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).cuda().eval()
    asr_pipe = hf_pipeline(
        "automatic-speech-recognition",
        model="kotoba-tech/kotoba-whisper-v2.0",
        device="cuda",
        dtype=torch.float16,
        generate_kwargs={"language": "japanese", "task": "transcribe"},
    )

    summaries = {}
    for tag in ["loop19_cfm4_freev", "loop19_cfm4_micro", "loop20_joint_cfm2_micro", "loop20_cfm4_wavlm_freev", "loop20_cfm4_wavlm_micro"]:
        wdir = out_root / "eval_wavs" / tag
        if wdir.exists():
            summaries[tag] = evaluate_dir(wdir, out_root / f"quality_{tag}.json", is_vocoder_only=False, skip_asr=False, asr_pipe=asr_pipe, utmos_model=utmos_model)

    print("\n=== OOD 10-SENTENCE AUDIT (CFM4 + WavLM-Micro) ===", flush=True)
    tot_e = tot_r = 0
    ood_u = []
    for uid, text in OOD_TEXTS:
        w16, _ = librosa.load(ood_dir / f"{uid}.wav", sr=16000, mono=True)
        with torch.no_grad():
            u = float(utmos_model(torch.from_numpy(w16).unsqueeze(0).cuda(), 16000).item())
        hyp = asr_pipe({"array": w16.astype(np.float32), "sampling_rate": 16000})["text"].strip()
        rk, hk = to_kana(text), to_kana(hyp)
        res = jiwer.process_characters(rk, hk)
        tot_e += res.substitutions + res.deletions + res.insertions
        tot_r += max(1, len(rk))
        ood_u.append(u)
        print(f"[{uid}] UTMOS={u:.3f} CER={res.cer:.3f} | {text} -> {hyp}", flush=True)
    summaries["ood_30_cfm4_wavlm_freev"] = {"utmos_mean": round(float(np.mean(ood_u)), 4), "kana_cer_micro": round(tot_e / max(1, tot_r), 4)}

    # Also evaluate Loop 18 Windows ONNX OOD 30-sentence benchmark
    if Path("/content/ood_audit.zip").exists():
        ood18_dir = out_root / "ood18_win_onnx"
        ood18_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile("/content/ood_audit.zip", "r") as zf:
            zf.extractall(ood18_dir)
        e18 = r18 = 0
        u18 = []
        for uid, text in OOD_TEXTS:
            w16, _ = librosa.load(ood18_dir / f"{uid}.wav", sr=16000, mono=True)
            with torch.no_grad():
                u = float(utmos_model(torch.from_numpy(w16).unsqueeze(0).cuda(), 16000).item())
            hyp = asr_pipe({"array": w16.astype(np.float32), "sampling_rate": 16000})["text"].strip()
            rk, hk = to_kana(text), to_kana(hyp)
            res = jiwer.process_characters(rk, hk)
            e18 += res.substitutions + res.deletions + res.insertions
            r18 += max(1, len(rk))
            u18.append(u)
        summaries["ood_30_loop18_win_onnx_micro"] = {"utmos_mean": round(float(np.mean(u18)), 4), "kana_cer_micro": round(e18 / max(1, r18), 4)}

    (out_root / "loop20_summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== LOOP 20 SUMMARY ===", flush=True)
    print(json.dumps(summaries, ensure_ascii=False, indent=2), flush=True)

    # Export CFM ONNX + WavLM-Micro ONNX
    from scripts.export_cfm_onnx import export_cfm_onnx
    export_cfm_onnx(out_root / "checkpoints/acoustic_cfm_loop19_best.pt", Path("/content/ita_24k/stats.json"), out_root)
    dummy_v = (torch.randn(1, 80, 100), torch.full((1, 1, 100), 220.0), torch.ones(1, 1, 100), torch.randn(1, 513, 100), torch.randn(1, 513, 100))
    dyn_v = {"log_mel": {2: "T"}, "f0": {2: "T"}, "vuv": {2: "T"}, "noise_re": {2: "T"}, "noise_im": {2: "T"}, "spec_re": {2: "T"}, "spec_im": {2: "T"}}
    voc_wm_cpu = voc_wm.cpu().eval()
    torch.onnx.export(
        voc_wm_cpu, dummy_v, str(out_root / "vocoder_micro_fp32.onnx"),
        input_names=["log_mel", "f0", "vuv", "noise_re", "noise_im"], output_names=["spec_re", "spec_im"],
        dynamic_axes=dyn_v, opset_version=17, do_constant_folding=True, dynamo=False,
    )
    pkg = Path("/content/loop20_cfm_final.zip")
    with zipfile.ZipFile(pkg, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn in ["cfm_enc_fp32.onnx", "cfm_adp_fp32.onnx", "cfm_vel_fp32.onnx", "vocoder_micro_fp32.onnx", "loop20_summary.json"]:
            p = out_root / fn
            if p.exists():
                zf.write(p, fn)
        zf.write("/content/ita_24k/stats.json", "stats.json")
    print(f"Packed {pkg} ({pkg.stat().st_size/(1024**2):.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
