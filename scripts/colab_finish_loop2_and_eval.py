"""Finish Loop 2: Export vocoder_v1.onnx from vocoder_best.pt, synth val 42, and evaluate OpenJTalk vs Loop 2."""
import copy
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, "/content")
from kazetts.audio import N_FFT, N_MELS, SR
from kazetts.vocoder import LiteSFFreeVVocoder

FEAT_ROOT = Path("/content/features")
OUT_ROOT = Path("/content/runs/loop2_vocoder_v1")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

mel_pinv = torch.from_numpy(np.load(FEAT_ROOT / "mel_pinv.npy")).to(device)
voc = LiteSFFreeVVocoder(mel_pinv=mel_pinv).to(device).eval()
voc.load_state_dict(torch.load(OUT_ROOT / "vocoder_best.pt", map_location=device))
n_params = sum(p.numel() for p in voc.parameters() if p.requires_grad)

# 1. Synth Held-out 42 val wavs
wav_dir = OUT_ROOT / "val_wavs"
wav_dir.mkdir(parents=True, exist_ok=True)
with torch.no_grad():
    for fp in sorted((FEAT_ROOT / "val").glob("*.npz")):
        d = np.load(fp)
        m_v = torch.from_numpy(d["log_mel"]).unsqueeze(0).to(device)
        f_v = torch.from_numpy(d["f0"]).view(1, 1, -1).to(device)
        v_v = torch.from_numpy(d["vuv"]).view(1, 1, -1).to(device)
        w_hat, _, _ = voc.synthesize_torch(m_v, f_v, v_v)
        sf.write(wav_dir / f"{fp.stem}.wav", w_hat.squeeze(0).cpu().numpy(), SR, subtype="PCM_16")

# 2. Export ONNX (opset 17, dynamic T, zero FFT/atan2)
voc_cpu = copy.deepcopy(voc).cpu().eval()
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
    voc_cpu, dummy, str(onnx_path),
    input_names=["log_mel", "f0", "vuv", "noise_re", "noise_im"],
    output_names=["spec_re", "spec_im"],
    dynamic_axes={k: {0: "B", 2: "T"} for k in ["log_mel", "f0", "vuv", "noise_re", "noise_im", "spec_re", "spec_im"]},
    opset_version=17, do_constant_folding=True,
)
print(f"Loop 2 Vocoder params={n_params:,} ({n_params/1e6:.3f}M), ONNX={onnx_path.stat().st_size/(1024**2):.3f} MB", flush=True)

# 3. Evaluate Loop 2 Vocoder on Held-out 42
env = os.environ.copy()
env["EVAL_DIR"] = str(wav_dir)
env["EVAL_OUT"] = str(OUT_ROOT / "eval_quality.json")
env["IS_VOCODER_ONLY"] = "1"
subprocess.check_call([sys.executable, "/content/colab_eval_quality.py"], env=env)

# 4. Unzip and evaluate Open JTalk baseline on Held-out 42
ojt_dir = Path("/content/runs/baseline_openjtalk/val_wavs")
ojt_dir.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile("/content/openjtalk_val42.zip", "r") as z:
    z.extractall(ojt_dir)
env["EVAL_DIR"] = str(ojt_dir)
env["EVAL_OUT"] = "/content/runs/baseline_openjtalk/eval_quality.json"
env["IS_VOCODER_ONLY"] = "0"
subprocess.check_call([sys.executable, "/content/colab_eval_quality.py"], env=env)
print("LOOP 2 + OPENJTALK EVAL COMPLETE!", flush=True)
