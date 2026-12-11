import copy, os, sys, zipfile
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "/content")
from kazetts.audio import N_FFT, N_MELS
from kazetts.vocoder import LiteSFFreeVVocoder

OUT_ROOT = Path("/content/runs/loop2_vocoder_v1")
mel_pinv = torch.from_numpy(np.load("/content/features/mel_pinv.npy"))
voc = LiteSFFreeVVocoder(mel_pinv=mel_pinv).eval()
voc.load_state_dict(torch.load(OUT_ROOT / "vocoder_best.pt", map_location="cpu"))

T_d = 100
dummy = (
    torch.zeros(1, N_MELS, T_d),
    torch.full((1, 1, T_d), 220.0),
    torch.ones(1, 1, T_d),
    torch.zeros(1, N_FFT // 2 + 1, T_d),
    torch.zeros(1, N_FFT // 2 + 1, T_d),
)
onnx_path = OUT_ROOT / "vocoder_v1.onnx"
torch.onnx.export(
    voc, dummy, str(onnx_path),
    input_names=["log_mel", "f0", "vuv", "noise_re", "noise_im"],
    output_names=["spec_re", "spec_im"],
    dynamic_axes={k: {0: "B", 2: "T"} for k in ["log_mel", "f0", "vuv", "noise_re", "noise_im", "spec_re", "spec_im"]},
    opset_version=17, do_constant_folding=True, dynamo=False,
)
print(f"Re-exported self-contained ONNX: {onnx_path.stat().st_size / (1024**2):.3f} MB")

# Unzip OpenJTalk baseline
ojt_dir = Path("/content/runs/baseline_openjtalk/val_wavs")
ojt_dir.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile("/content/openjtalk_val42.zip", "r") as z:
    z.extractall(ojt_dir)
print("Unzipped OpenJTalk val42 wavs.")
