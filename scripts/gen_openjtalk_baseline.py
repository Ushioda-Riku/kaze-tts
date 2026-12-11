import json
import zipfile
from pathlib import Path

import numpy as np
import pyopenjtalk
import soundfile as sf
from scipy.signal import resample_poly

out = Path("data/openjtalk_val42_wavs")
out.mkdir(parents=True, exist_ok=True)
items = [json.loads(l) for l in Path("data/processed_24k/metadata_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

for it in items:
    x, sr = pyopenjtalk.tts(it["text"])
    x = (x / 32768.0).astype(np.float32)
    if sr != 24000:
        x = resample_poly(x, 24000, sr).astype(np.float32)
    sf.write(out / (it["utt_id"] + ".wav"), x, 24000, subtype="PCM_16")

with zipfile.ZipFile("data/openjtalk_val42.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
    for wf in sorted(out.glob("*.wav")):
        z.write(wf, wf.name)

print("Generated 42 Open JTalk baseline wavs -> data/openjtalk_val42.zip")
