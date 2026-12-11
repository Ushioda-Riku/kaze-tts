"""Evaluate Loop 13 (KazeVocoderMicro 0.348M & GTA-FreeV 0.662M) on Held-out 42 and export KazeVocoderMicro ONNX."""
from __future__ import annotations

import gc
import json
import sys
import zipfile
from pathlib import Path

import torch
from transformers import pipeline as hf_pipeline

sys.path.insert(0, "/content")
from kazetts.audio import build_mel_basis, build_mel_pinv
from kazetts.vocoder_micro import KazeVocoderMicro
from scripts.colab_eval_quality import evaluate_dir


def main():
    out_root = Path("/content/loop13_eval")
    out_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile("/content/loop13_out.zip", "r") as zf:
        zf.extractall(out_root)

    utmos_model = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).cuda().eval()
    asr_pipe = hf_pipeline(
        "automatic-speech-recognition",
        model="kotoba-tech/kotoba-whisper-v2.0",
        device="cuda",
        dtype=torch.float16,
        generate_kwargs={"language": "japanese", "task": "transcribe"},
    )

    summaries = {}
    for tag, is_voc in [
        ("loop13_micro_gtmel", True),
        ("loop13_model_a_gta_freev", False),
        ("loop13_model_a_micro", False),
    ]:
        wdir = out_root / "eval_wavs" / tag
        if wdir.exists():
            summaries[tag] = evaluate_dir(wdir, out_root / f"quality_{tag}.json", is_vocoder_only=is_voc, skip_asr=False, asr_pipe=asr_pipe, utmos_model=utmos_model)

    del utmos_model, asr_pipe
    gc.collect()
    torch.cuda.empty_cache()

    sum_p = out_root / "loop13_summary.json"
    sum_p.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== LOOP 13 SUMMARY ===", flush=True)
    print(json.dumps(summaries, ensure_ascii=False, indent=2), flush=True)

    # Export KazeVocoderMicro (0.348M) to ONNX
    mel_pinv = torch.from_numpy(build_mel_pinv(build_mel_basis(), rcond=1e-4))
    micro = KazeVocoderMicro(mel_pinv=mel_pinv, dim=112, n_layers=4, amp_rank=40, phase_rank=48)
    micro.load_state_dict(torch.load(out_root / "checkpoints/vocoder_micro_best.pt", map_location="cpu"))
    micro.eval()
    micro.reparameterize()
    onnx_p = out_root / "vocoder_micro_fp32.onnx"
    dummy = (torch.randn(1, 80, 100), torch.full((1, 1, 100), 220.0), torch.ones(1, 1, 100), torch.randn(1, 513, 100), torch.randn(1, 513, 100))
    torch.onnx.export(
        micro, dummy, str(onnx_p),
        input_names=["log_mel", "f0", "vuv", "noise_re", "noise_im"],
        output_names=["spec_re", "spec_im"],
        dynamic_axes={"log_mel": {2: "T"}, "f0": {2: "T"}, "vuv": {2: "T"}, "noise_re": {2: "T"}, "noise_im": {2: "T"}, "spec_re": {2: "T"}, "spec_im": {2: "T"}},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    print(f"Exported {onnx_p} ({onnx_p.stat().st_size/(1024**2):.2f} MB)", flush=True)

    pkg = Path("/content/loop13_onnx_and_eval.zip")
    with zipfile.ZipFile(pkg, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in [onnx_p, sum_p]:
            zf.write(p, p.name)
    print(f"Packed {pkg} ({pkg.stat().st_size/(1024**2):.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
