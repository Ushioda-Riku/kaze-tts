import subprocess, sys, zipfile, os, torch

print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
print("Torch:", torch.__version__)

pkgs = [
    "pyworld", "pysptk", "jiwer", "faster-whisper", "soundfile",
    "onnx", "onnxruntime", "auraloss", "pyopenjtalk-plus", "scikit-learn",
    "transformers", "librosa"
]
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + pkgs)
print("Pip install done.")

os.makedirs("/content/ita_24k", exist_ok=True)
if os.path.exists("/content/ita_24k_bundle.zip"):
    with zipfile.ZipFile("/content/ita_24k_bundle.zip", "r") as z:
        z.extractall("/content/ita_24k")
    print("Extracted /content/ita_24k:", len(os.listdir("/content/ita_24k/wavs")), "wavs")
