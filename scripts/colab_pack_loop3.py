import zipfile
from pathlib import Path

p_zip = Path("/content/checkpoints_loop3.zip")
with zipfile.ZipFile(p_zip, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for p in [
        Path("/content/checkpoints/vocoder/vocoder_fp32.onnx"),
        Path("/content/checkpoints/acoustic/acoustic_enc_fp32.onnx"),
        Path("/content/checkpoints/acoustic/acoustic_dec_fp32.onnx"),
        Path("/content/ita_24k/stats.json"),
    ]:
        z.write(p, p.name)
print(f"Packed {p_zip}: {p_zip.stat().st_size / (1024**2):.2f} MB")
