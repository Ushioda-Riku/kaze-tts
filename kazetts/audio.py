"""Audio signal processing, Mel filterbank, FreeV pseudo-inverse, and fast SIMD iSTFT."""
from __future__ import annotations

import math
import numpy as np

SR = 24000
N_FFT = 1024
HOP_LENGTH = 240
WIN_LENGTH = 1024
N_MELS = 80
FMIN = 0.0
FMAX = 12000.0
LOG_EPS = 1e-5


def hz_to_mel_slaney(freqs: np.ndarray) -> np.ndarray:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    mels = (freqs - f_min) / f_sp
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    if freqs.ndim:
        log_t = freqs >= min_log_hz
        mels[log_t] = min_log_mel + np.log(freqs[log_t] / min_log_hz) / logstep
    elif freqs >= min_log_hz:
        mels = min_log_mel + np.log(freqs / min_log_hz) / logstep
    return mels


def mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    freqs = f_min + f_sp * mels
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    if mels.ndim:
        log_t = mels >= min_log_mel
        freqs[log_t] = min_log_hz * np.exp(logstep * (mels[log_t] - min_log_mel))
    elif mels >= min_log_mel:
        freqs = min_log_hz * np.exp(logstep * (mels - min_log_mel))
    return freqs


def build_mel_basis(
    sr: int = SR,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    fmin: float = FMIN,
    fmax: float = FMAX,
) -> np.ndarray:
    """Slaney-normalized Mel filterbank of shape (n_mels, n_fft // 2 + 1)."""
    n_freqs = n_fft // 2 + 1
    all_freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)
    m_min = hz_to_mel_slaney(np.array([fmin]))[0]
    m_max = hz_to_mel_slaney(np.array([fmax]))[0]
    m_pts = np.linspace(m_min, m_max, n_mels + 2)
    f_pts = mel_to_hz_slaney(m_pts)

    f_diff = np.diff(f_pts)
    ramps = f_pts[:, None] - all_freqs[None, :]
    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / f_diff[i]
        upper = ramps[i + 2] / f_diff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels])
    weights *= enorm[:, None]
    return weights.astype(np.float32)


def build_mel_pinv(mel_basis: np.ndarray, rcond: float = 1e-3) -> np.ndarray:
    """Moore-Penrose pseudo-inverse of Mel basis (n_freqs, n_mels) for FreeV amplitude prior."""
    pinv = np.linalg.pinv(mel_basis.astype(np.float64), rcond=rcond)
    return pinv.astype(np.float32)


def hann_window_np(win_length: int = WIN_LENGTH) -> np.ndarray:
    return np.hanning(win_length + 1)[:-1].astype(np.float32)


def fast_istft_np(
    log_mag: np.ndarray,
    cos_phase: np.ndarray,
    sin_phase: np.ndarray,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    win_length: int = WIN_LENGTH,
) -> np.ndarray:
    """
    Ultra-fast CPU iSTFT via real IFFT + Hann Overlap-Add (outside ONNX graph).
    Inputs: (n_freqs, T) float32 arrays.
    Returns: 1D float32 waveform of length (T - 1) * hop_length + n_fft (center-trimmed to T * hop_length).
    """
    mag = np.exp(np.clip(log_mag, -11.5, 6.0))
    # Normalize unit circle to prevent numerical drift
    norm = np.sqrt(cos_phase * cos_phase + sin_phase * sin_phase + 1e-8)
    re = mag * (cos_phase / norm)
    im = mag * (sin_phase / norm)
    spec = re + 1j * im  # (n_freqs, T)

    frames = np.fft.irfft(spec, n=n_fft, axis=0).astype(np.float32)  # (n_fft, T)
    window = hann_window_np(win_length)
    frames *= window[:, None]

    n_frames = frames.shape[1]
    out_len = (n_frames - 1) * hop_length + n_fft
    y = np.zeros(out_len, dtype=np.float32)
    win_sq = window * window
    env = np.zeros(out_len, dtype=np.float32)

    for t in range(n_frames):
        s = t * hop_length
        y[s : s + n_fft] += frames[:, t]
        env[s : s + n_fft] += win_sq

    mask = env > 1e-8
    y[mask] /= env[mask]

    # Center-trim matching torch.stft(..., center=True)
    pad = n_fft // 2
    end = pad + n_frames * hop_length
    return y[pad : min(end, out_len)]


def trim_silence_and_normalize(
    wav: np.ndarray,
    sr: int = SR,
    top_db: float = 38.0,
    margin_sec: float = 0.05,
    target_rms_db: float = -20.0,
) -> np.ndarray:
    """Energy-based silence trimming with safe margin + RMS loudness normalization."""
    wav = wav.astype(np.float32)
    wav = wav - np.mean(wav)
    frame_len = int(0.02 * sr)
    hop = int(0.01 * sr)
    if len(wav) < frame_len:
        return wav

    n_frames = 1 + (len(wav) - frame_len) // hop
    energies = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = wav[i * hop : i * hop + frame_len]
        energies[i] = np.sqrt(np.mean(seg * seg) + 1e-12)

    peak_e = float(np.max(energies))
    if peak_e > 1e-8:
        thresh = peak_e * (10.0 ** (-top_db / 20.0))
        active = np.where(energies >= thresh)[0]
        if len(active) > 0:
            margin = int(margin_sec * sr)
            start = max(0, int(active[0]) * hop - margin)
            end = min(len(wav), int(active[-1]) * hop + frame_len + margin)
            wav = wav[start:end]

    rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))
    target_rms = 10.0 ** (target_rms_db / 20.0)
    if rms > 1e-6:
        wav = wav * (target_rms / rms)
    peak = float(np.max(np.abs(wav)))
    if peak > 0.98:
        wav = wav * (0.98 / peak)
    return wav
