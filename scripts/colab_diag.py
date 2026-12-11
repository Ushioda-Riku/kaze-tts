import json, sys, numpy as np, soundfile as sf, torch
from pathlib import Path
sys.path.insert(0, "/content")
from kazetts.kaze_acoustic import KazeAcousticModel
from kazetts.vocoder import LiteSFFreeVVocoder
from kazetts.g2p import VOCAB_SIZE, ID2SYM
from kazetts.audio import N_MELS

FEAT = Path("/content/features")
stats = json.loads((FEAT / "stats.json").read_text())
f0 = sorted((FEAT / "val").glob("*.npz"))[0]
d = np.load(f0)
ph = d["phoneme_ids"]
dur = d["durations"]
print("UTT:", f0.stem, "T:", d["log_mel"].shape[1], "L:", len(ph), "sum(dur):", dur.sum())
pairs = [(ID2SYM[int(p)], int(du)) for p, du in zip(ph, dur)]
print("First 25 (ph, dur):", pairs[:25])
print("Top 10 durations:", sorted(pairs, key=lambda x: -x[1])[:10])
print("GT vuv mean:", d["vuv"].mean(), "GT f0 voiced mean:", d["f0"][d["f0"]>0].mean())
print("GT log_mel mean/std/min/max:", d["log_mel"].mean(), d["log_mel"].std(), d["log_mel"].min(), d["log_mel"].max())

wav_pred, sr = sf.read(f"/content/runs/loop4_repa_reg/val_e2e_wavs/{f0.stem}.wav")
print("Pred wav len:", len(wav_pred), "GT wav len:", len(d["wav"]), "Pred rms:", np.sqrt(np.mean(wav_pred**2)), "peak:", np.abs(wav_pred).max())

device = torch.device("cuda")
ac = KazeAcousticModel(vocab_size=VOCAB_SIZE, dropout=0.0).to(device).eval()
ac.load_state_dict(torch.load("/content/runs/loop4_repa_reg/acoustic_best.pt", map_location=device))
ph_t = torch.from_numpy(ph).unsqueeze(0).to(device)
st_t = torch.tensor([int(d["style_id"])], device=device)
with torch.no_grad():
    _, log_dur = ac.encode(ph_t, st_t)
    dur_p = torch.clamp(torch.round(torch.exp(log_dur) - 1.0), min=1.0).long()
    pm = (ph_t==2)|(ph_t==3)|(ph_t==4)|(ph_t==6)|(ph_t==7)|(ph_t==8)
    dur_p = dur_p.masked_fill(pm, 0)
    out = ac(ph_t, st_t, durations=dur_p)
    vuv_p = torch.sigmoid(out["vuv_logit_pred"])
    lf0_p = out["log_f0_pred"] * stats["log_f0_std"] + stats["log_f0_mean"]
    f0_p = torch.exp(lf0_p) * (vuv_p > 0.5).float()
    mel_m = torch.tensor(stats["mel_mean"], device=device).view(1, N_MELS, 1)
    mel_s = torch.tensor(stats["mel_std"], device=device).view(1, N_MELS, 1)
    lm_p = out["mel_final"] * mel_s + mel_m
print("Pred sum(dur):", int(dur_p.sum()), "vuv_p mean/min/max:", float(vuv_p.mean()), float(vuv_p.min()), float(vuv_p.max()))
print("Pred f0_p > 0 ratio:", float((f0_p > 0).float().mean()), "f0_p voiced mean:", float(f0_p[f0_p>0].mean()) if (f0_p>0).any() else 0.0)
print("Pred log_mel mean/std/min/max:", float(lm_p.mean()), float(lm_p.std()), float(lm_p.min()), float(lm_p.max()))
