"""Loop 11 Quality Evaluation on Colab GPU (SpeechMOS UTMOS + Kotoba-Whisper-v2.0 Kana CER + WORLD/DTW) & ONNX Export."""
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
from kazetts.g2p import VOCAB_SIZE
from scripts.colab_eval_quality import evaluate_dir
from scripts.colab_export_e2e import AcousticDecoderONNX, AcousticEncoderONNX


def main():
    out_root = Path("/content/loop11_eval")
    out_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile("/content/loop11_out.zip", "r") as zf:
        zf.extractall(out_root)

    # Load UTMOS & Kotoba-Whisper-v2.0 once and reuse across all 4 configs
    utmos_model = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).cuda().eval()
    asr_pipe = hf_pipeline(
        "automatic-speech-recognition",
        model="kotoba-tech/kotoba-whisper-v2.0",
        device="cuda",
        dtype=torch.float16,
        generate_kwargs={"language": "japanese", "task": "transcribe"},
    )

    tags = [
        "loop11_model_a_freev",
        "loop11_model_a_ultra",
        "loop11_model_b_utau_freev",
        "loop11_model_b_utau_ultra",
    ]
    all_summaries = {}
    for tag in tags:
        wdir = out_root / "eval_wavs" / tag
        if not wdir.exists():
            continue
        out_json = out_root / f"quality_{tag}.json"
        all_summaries[tag] = evaluate_dir(wdir, out_json, is_vocoder_only=False, skip_asr=False, asr_pipe=asr_pipe, utmos_model=utmos_model)

    del utmos_model, asr_pipe
    gc.collect()
    torch.cuda.empty_cache()

    summary_path = out_root / "loop11_summary.json"
    summary_path.write_text(json.dumps(all_summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== LOOP 11 SUMMARY ===", flush=True)
    print(json.dumps(all_summaries, ensure_ascii=False, indent=2), flush=True)

    # Export Loop 11 Model A (NanoConv-JA-1M) to ONNX
    stats = json.loads(Path("/content/ita_24k/stats.json").read_text(encoding="utf-8"))
    model = NanoConvAcousticModel(vocab_size=VOCAB_SIZE, dropout=0.15)
    model.load_state_dict(torch.load(out_root / "checkpoints/acoustic_loop11_best.pt", map_location="cpu"))
    model.eval()
    enc = AcousticEncoderONNX(model).eval()
    dec = AcousticDecoderONNX(model, stats).eval()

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

    pkg = Path("/content/loop11_onnx_and_eval.zip")
    with zipfile.ZipFile(pkg, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in [enc_onnx, dec_onnx, summary_path] + [out_root / f"quality_{t}.json" for t in tags]:
            if p.exists():
                zf.write(p, p.name)
    print(f"Packed {pkg} ({pkg.stat().st_size / (1024**2):.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
