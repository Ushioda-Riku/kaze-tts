"""Generate high-resolution Mel & Linear STFT comparison PNGs (GT vs final_v3, plus 3 Demo WAVs)
using pure NumPy + zlib (zero matplotlib dependency) for visual artifact inspection.
"""
from __future__ import annotations

import struct
import zlib
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, stft

from kazetts.audio import HOP_LENGTH, N_FFT, SR, build_mel_basis


def write_png_rgb(path: Path, img: np.ndarray) -> None:
    """Write HxWx3 uint8 RGB array to PNG."""
    H, W, C = img.shape
    assert C == 3
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(H))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def magma_colormap(x: np.ndarray) -> np.ndarray:
    """Smooth perceptually uniform magma-like RGB colormap for x in [0, 1]."""
    x = np.clip(x, 0.0, 1.0)
    pts = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
    r = np.interp(x, pts, [0.00, 0.25, 0.72, 0.98, 0.99])
    g = np.interp(x, pts, [0.00, 0.06, 0.21, 0.55, 0.99])
    b = np.interp(x, pts, [0.02, 0.42, 0.48, 0.38, 0.75])
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def load_24k(path: Path) -> np.ndarray:
    w, sr = sf.read(path)
    if w.ndim > 1:
        w = w.mean(axis=1)
    if sr != SR:
        g = gcd(sr, SR)
        w = resample_poly(w, SR // g, sr // g)
    return w.astype(np.float32)


def spec_to_rgb(arr: np.ndarray, vmin: float, vmax: float, scale_y: int = 2, scale_x: int = 2) -> np.ndarray:
    norm = (arr[::-1, :] - vmin) / max(vmax - vmin, 1e-6)
    rgb = magma_colormap(norm)
    rgb = np.repeat(np.repeat(rgb, scale_y, axis=0), scale_x, axis=1)
    return rgb


def stack_panels(panels: list[np.ndarray], pad: int = 8) -> np.ndarray:
    W = max(p.shape[1] for p in panels)
    out = []
    for i, p in enumerate(panels):
        if p.shape[1] < W:
            p = np.pad(p, ((0, 0), (0, W - p.shape[1]), (0, 0)), constant_values=24)
        out.append(p)
        if i + 1 < len(panels):
            out.append(np.full((pad, W, 3), 240, dtype=np.uint8))
    return np.concatenate(out, axis=0)


def main() -> None:
    mel_fb = build_mel_basis()

    # 1. GT vs V3 on RECITATION324_010 (Mel 80-bin + Linear STFT 0-8kHz)
    w_gt = load_24k(Path("data/raw_wavs/RECITATION324_010.wav"))
    w_v3 = load_24k(Path("runs/final_v3_val42/wavs/RECITATION324_010.wav"))
    _, _, Z_gt = stft(w_gt, fs=SR, nperseg=N_FFT, noverlap=N_FFT - HOP_LENGTH, nfft=N_FFT)
    _, _, Z_v3 = stft(w_v3, fs=SR, nperseg=N_FFT, noverlap=N_FFT - HOP_LENGTH, nfft=N_FFT)
    mag_gt, mag_v3 = np.abs(Z_gt), np.abs(Z_v3)
    mel_gt = np.log(np.maximum(mel_fb @ mag_gt, 1e-5))
    mel_v3 = np.log(np.maximum(mel_fb @ mag_v3, 1e-5))
    # 0-8kHz linear STFT (bins 0..342)
    lm_gt = np.log(np.maximum(mag_gt[:342, :], 1e-5))
    lm_v3 = np.log(np.maximum(mag_v3[:342, :], 1e-5))

    p_mel_gt = spec_to_rgb(mel_gt, -11.0, 2.0, scale_y=3, scale_x=2)
    p_mel_v3 = spec_to_rgb(mel_v3, -11.0, 2.0, scale_y=3, scale_x=2)
    p_lm_gt = spec_to_rgb(lm_gt, -11.0, 1.5, scale_y=1, scale_x=2)
    p_lm_v3 = spec_to_rgb(lm_v3, -11.0, 1.5, scale_y=1, scale_x=2)

    img1 = stack_panels([p_mel_gt, p_mel_v3, p_lm_gt, p_lm_v3], pad=10)
    out1 = Path("runs/final_v3_val42/mel_gt_vs_v3_REC324_010.png")
    write_png_rgb(out1, img1)

    # 2. 3 Demo WAVs Mel + 0-6kHz Linear STFT
    demo_panels = []
    for stem in ("01_tokyo_tokkyo_kyokakyoku", "02_sensei_ano_ne", "03_adabana_ga_saku_ne"):
        w = load_24k(Path(f"runs/user_demo/{stem}.wav"))
        _, _, Z = stft(w, fs=SR, nperseg=N_FFT, noverlap=N_FFT - HOP_LENGTH, nfft=N_FFT)
        mag = np.abs(Z)
        mel = np.log(np.maximum(mel_fb @ mag, 1e-5))
        lm = np.log(np.maximum(mag[:256, :], 1e-5))
        demo_panels.append(spec_to_rgb(mel, -11.0, 2.0, scale_y=3, scale_x=3))
        demo_panels.append(spec_to_rgb(lm, -11.0, 1.5, scale_y=1, scale_x=3))
    img2 = stack_panels(demo_panels, pad=10)
    out2 = Path("runs/user_demo/mel_demo3_v3.png")
    write_png_rgb(out2, img2)

    # Also save a compact base64-friendly version (width ~520px) for direct inspection
    print(f"Saved: {out1} ({img1.shape}, {out1.stat().st_size/1024:.1f} KB)")
    print(f"Saved: {out2} ({img2.shape}, {out2.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
