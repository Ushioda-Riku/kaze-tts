"""Deep Audio Audit: PT vs ONNX consistency, spectral distribution vs GT, and OOD text synthesis."""
import json
from pathlib import Path
import numpy as np
import soundfile as sf


def spec_stats(w: np.ndarray, sr: int = 24000) -> str:
    S = np.abs(np.fft.rfft(w))
    freqs = np.fft.rfftfreq(len(w), 1.0 / sr)
    e_tot = float(np.sum(S ** 2)) + 1e-12
    e_hi = float(np.sum(S[freqs > 4000] ** 2))
    e_mid = float(np.sum(S[(freqs >= 500) & (freqs <= 4000)] ** 2))
    e_lo = float(np.sum(S[freqs < 300] ** 2))
    rms = float(np.sqrt(np.mean(w ** 2)))
    peak = float(np.max(np.abs(w)))
    return f"len={len(w)/sr:.2f}s rms={rms:.3f} peak={peak:.3f} <300Hz={100*e_lo/e_tot:.1f}% 0.5-4k={100*e_mid/e_tot:.1f}% >4k={100*e_hi/e_tot:.1f}%"


def main():
    val_rows = {json.loads(l)["utt_id"]: json.loads(l) for l in Path("data/manifest_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    for uid in ["RECITATION324_020", "RECITATION324_180", "EMOTION100_080", "EMOTION100_090", "EMOTION100_100"]:
        r = val_rows[uid]
        w_pt, _ = sf.read(f"runs/loop18_wavs/eval_wavs/loop18_ctc_joint_gan_micro/{uid}.wav")
        w_ox, _ = sf.read(f"runs/final_v2_micro/wavs/{uid}.wav")
        gt_p = Path(f"data/processed_24k/{r['subset']}/{uid}.wav")
        if not gt_p.exists():
            gt_p = Path(f"data/processed_24k/{uid}.wav")
        print(f"=== {uid} [{r['subset']}]: {r['text']} ({r['kana']}) ===")
        if gt_p.exists():
            w_gt, _ = sf.read(gt_p)
            print("  GT  :", spec_stats(w_gt))
        print("  PT  :", spec_stats(w_pt))
        print("  ONNX:", spec_stats(w_ox))


if __name__ == "__main__":
    main()
