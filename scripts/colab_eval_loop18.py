"""Evaluate Loop 18 Master (HuBERT-CTC Acoustic + Joint E2E GAN FreeV 0.662M & KazeVocoderMicro 0.348M) and export all final ONNX models."""
from __future__ import annotations

import gc
import json
import sys
import zipfile
from pathlib import Path

import torch
from transformers import pipeline as hf_pipeline

sys.path.insert(0, "/content")
from kazetts.acoustic import NanoConvAcousticModel
from kazetts.audio import build_mel_basis, build_mel_pinv
from kazetts.g2p import VOCAB_SIZE
from kazetts.vocoder import LiteSFFreeVVocoder
from kazetts.vocoder_micro import KazeVocoderMicro
from scripts.colab_eval_quality import evaluate_dir
from scripts.colab_export_e2e import AcousticDecoderONNX, AcousticEncoderONNX


def main():
    out_root = Path("/content/loop18_eval")
    out_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile("/content/loop18_out.zip", "r") as zf:
        zf.extractall(out_root)

    utmos_model = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).cuda().eval()
    asr_pipe = hf_pipeline(
        "automatic-speech-recognition",
        model="kotoba-tech/kotoba-whisper-v2.0",
        device="cuda",
        dtype=torch.float16,
        generate_kwargs={"language": "japanese", "task": "transcribe"},
    )

    tags = [
        "loop18_ctc_ac_basevoc",
        "loop18_ctc_joint_gan_freev",
        "loop18_ctc_joint_gan_micro",
    ]
    summaries = {}
    for tag in tags:
        wdir = out_root / "eval_wavs" / tag
        if wdir.exists():
            summaries[tag] = evaluate_dir(wdir, out_root / f"quality_{tag}.json", is_vocoder_only=False, skip_asr=False, asr_pipe=asr_pipe, utmos_model=utmos_model)

    del utmos_model, asr_pipe
    gc.collect()
    torch.cuda.empty_cache()

    sum_p = out_root / "loop18_summary.json"
    sum_p.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== LOOP 18 MASTER SUMMARY ===", flush=True)
    print(json.dumps(summaries, ensure_ascii=False, indent=2), flush=True)

    # Export Final Best ONNX models (Joint-GAN FreeV + Joint-GAN Micro)
    stats = json.loads(Path("/content/ita_24k/stats.json").read_text(encoding="utf-8"))
    mel_pinv = torch.from_numpy(build_mel_pinv(build_mel_basis(), rcond=1e-4))

    ac_m = NanoConvAcousticModel(vocab_size=VOCAB_SIZE, dropout=0.20)
    ac_m.load_state_dict(torch.load(out_root / "checkpoints/acoustic_loop18_joint_freev.pt", map_location="cpu"))
    ac_m.eval()
    enc = AcousticEncoderONNX(ac_m).eval()
    dec = AcousticDecoderONNX(ac_m, stats).eval()

    enc_onnx = out_root / "acoustic_enc_fp32.onnx"
    dec_onnx = out_root / "acoustic_dec_fp32.onnx"
    torch.onnx.export(
        enc, (torch.randint(1, VOCAB_SIZE, (1, 32), dtype=torch.long),), str(enc_onnx),
        input_names=["phoneme_ids"], output_names=["h_enc", "log_dur"],
        dynamic_axes={"phoneme_ids": {1: "T_p"}, "h_enc": {2: "T_p"}, "log_dur": {1: "T_p"}},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    torch.onnx.export(
        dec, (torch.randn(1, 128, 100), torch.rand(1, 1, 100), torch.rand(1, 1, 100)), str(dec_onnx),
        input_names=["h_exp", "rel_pos", "log_dur_exp"], output_names=["log_mel", "f0_hz", "vuv"],
        dynamic_axes={
            "h_exp": {2: "T"}, "rel_pos": {2: "T"}, "log_dur_exp": {2: "T"},
            "log_mel": {2: "T"}, "f0_hz": {2: "T"}, "vuv": {2: "T"},
        },
        opset_version=17, do_constant_folding=True, dynamo=False,
    )

    dummy_v = (torch.randn(1, 80, 100), torch.full((1, 1, 100), 220.0), torch.ones(1, 1, 100), torch.randn(1, 513, 100), torch.randn(1, 513, 100))
    dyn_v = {"log_mel": {2: "T"}, "f0": {2: "T"}, "vuv": {2: "T"}, "noise_re": {2: "T"}, "noise_im": {2: "T"}, "spec_re": {2: "T"}, "spec_im": {2: "T"}}

    voc_f = LiteSFFreeVVocoder(mel_pinv=mel_pinv)
    voc_f.load_state_dict(torch.load(out_root / "checkpoints/vocoder_loop18_joint_freev.pt", map_location="cpu"))
    voc_f.eval()
    voc_f_onnx = out_root / "vocoder_fp32.onnx"
    torch.onnx.export(
        voc_f, dummy_v, str(voc_f_onnx),
        input_names=["log_mel", "f0", "vuv", "noise_re", "noise_im"], output_names=["spec_re", "spec_im"],
        dynamic_axes=dyn_v, opset_version=17, do_constant_folding=True, dynamo=False,
    )

    voc_m = KazeVocoderMicro(mel_pinv=mel_pinv, dim=112, n_layers=4, amp_rank=40, phase_rank=48)
    voc_m.reparameterize()
    voc_m.load_state_dict(torch.load(out_root / "checkpoints/vocoder_loop18_joint_micro.pt", map_location="cpu"))
    voc_m.eval()
    voc_m_onnx = out_root / "vocoder_micro_fp32.onnx"
    torch.onnx.export(
        voc_m, dummy_v, str(voc_m_onnx),
        input_names=["log_mel", "f0", "vuv", "noise_re", "noise_im"], output_names=["spec_re", "spec_im"],
        dynamic_axes=dyn_v, opset_version=17, do_constant_folding=True, dynamo=False,
    )

    pkg = Path("/content/loop18_final_bundle.zip")
    with zipfile.ZipFile(pkg, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in [enc_onnx, dec_onnx, voc_f_onnx, voc_m_onnx, sum_p] + [out_root / f"quality_{t}.json" for t in tags]:
            if p.exists():
                zf.write(p, p.name)
    print(f"Packed {pkg} ({pkg.stat().st_size/(1024**2):.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
