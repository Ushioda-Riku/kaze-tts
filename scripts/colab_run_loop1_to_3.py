"""Master Colab runner for Loop 1 (Features) -> Loop 2 (Vocoder) -> Loop 3 (Acoustic Model)."""
import json
import subprocess
import sys
import zipfile
from pathlib import Path

with zipfile.ZipFile("/content/code_bundle.zip", "r") as z:
    z.extractall("/content")
print("Extracted code_bundle.zip")

def run_step(cmd):
    print(f"\n=== RUNNING: {' '.join(cmd)} ===", flush=True)
    subprocess.check_call(cmd)

# Loop 1: Feature extraction
run_step([sys.executable, "/content/scripts/colab_extract_features.py"])

# Loop 2: Train LiteSF-FreeV Vocoder (0.662M)
run_step([sys.executable, "/content/scripts/colab_train_vocoder.py", "--steps", "6000", "--batch_size", "16"])

# Loop 3: Train NanoConv-JA-1M Acoustic Model (~1.00M) + Export ONNX
run_step([sys.executable, "/content/scripts/colab_train_acoustic.py", "--steps", "4500", "--batch_size", "16"])
run_step([sys.executable, "/content/scripts/colab_export_e2e.py"])

# Pack ONNX artifacts for Windows CPU benchmark
ckpt_zip = Path("/content/checkpoints_loop3.zip")
with zipfile.ZipFile(ckpt_zip, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for p in [
        Path("/content/checkpoints/vocoder/vocoder_fp32.onnx"),
        Path("/content/checkpoints/vocoder/vocoder_best.pt"),
        Path("/content/checkpoints/acoustic/acoustic_enc_fp32.onnx"),
        Path("/content/checkpoints/acoustic/acoustic_dec_fp32.onnx"),
        Path("/content/checkpoints/acoustic/acoustic_best.pt"),
        Path("/content/ita_24k/stats.json"),
    ]:
        if p.exists():
            z.write(p, p.name)
print(f"Packed {ckpt_zip} ({ckpt_zip.stat().st_size / (1024**2):.2f} MB)")
