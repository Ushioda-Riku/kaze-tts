import sys, zipfile
from pathlib import Path
sys.path.insert(0, "/content")
from scripts.colab_run_loop4_to_8 import run_loop8_eval

run_loop8_eval()

ckpt_zip = Path("/content/all_artifacts.zip")
with zipfile.ZipFile(ckpt_zip, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for p in [
        Path("/content/checkpoints/vocoder/vocoder_fp32.onnx"),
        Path("/content/checkpoints/vocoder_ultra/vocoder_ultra_fp32.onnx"),
        Path("/content/checkpoints/acoustic/acoustic_enc_fp32.onnx"),
        Path("/content/checkpoints/acoustic/acoustic_dec_fp32.onnx"),
        Path("/content/checkpoints/g2p/sandhi_tcn_fp32.onnx"),
        Path("/content/checkpoints/g2p/mora_vocab.json"),
        Path("/content/quality_baseline_e2e.json"),
        Path("/content/quality_improved_utau_ultra_e2e.json"),
        Path("/content/ita_24k/stats.json"),
    ]:
        if p.exists():
            z.write(p, p.name)
print(f"Packed {ckpt_zip} ({ckpt_zip.stat().st_size / (1024**2):.2f} MB)")
