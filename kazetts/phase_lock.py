"""Zero-parameter Phase-Locking Filter + 1-step Beta-Blended STFT Consistency post-processing."""
from __future__ import annotations

import numpy as np
from .audio import HOP_LENGTH, N_FFT, SR, hann_window_np


def phase_lock_and_istft_np(
    spec_re: np.ndarray,
    spec_im: np.ndarray,
    alpha_0: float = 0.25,
    fc_hz: float = 4500.0,
    df_hz: float = 500.0,
    beta: float = 0.35,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    sr: int = SR,
) -> np.ndarray:
    """
    Zero-parameter DSP post-filter:
      1. Band-limited harmonic peak phase-locking (only below ~4.5kHz so fricatives stay natural)
      2. 1-step beta-blended STFT consistency projection
      3. Final Hann OLA iSTFT
    Inputs: spec_re, spec_im of shape (513, T)
    """
    n_freqs, T = spec_re.shape
    amp = np.sqrt(spec_re * spec_re + spec_im * spec_im + 1e-12)
    phase = np.arctan2(spec_im, spec_re)

    # 1. Band-limited peak phase-locking
    freqs_hz = np.linspace(0.0, sr * 0.5, n_freqs, dtype=np.float32)
    alpha_f = alpha_0 / (1.0 + np.exp((freqs_hz - fc_hz) / df_hz))  # (513,)

    # Find local spectral peaks per frame
    is_peak = np.zeros_like(amp, dtype=bool)
    is_peak[1:-1, :] = (amp[1:-1, :] > amp[:-2, :]) & (amp[1:-1, :] > amp[2:, :])
    tau = np.max(amp, axis=0, keepdims=True) * 0.02
    is_peak &= (amp > tau)

    locked_re = np.cos(phase)
    locked_im = np.sin(phase)
    k_idx = np.arange(n_freqs)

    for t in range(T):
        peaks = np.where(is_peak[:, t])[0]
        if len(peaks) == 0:
            continue
        # Nearest peak per bin
        pos = np.searchsorted(peaks, k_idx)
        pos_l = np.clip(pos - 1, 0, len(peaks) - 1)
        pos_r = np.clip(pos, 0, len(peaks) - 1)
        d_l = np.abs(k_idx - peaks[pos_l])
        d_r = np.abs(k_idx - peaks[pos_r])
        nearest = np.where(d_l <= d_r, peaks[pos_l], peaks[pos_r])
        # Hann main-lobe phase alternation: pi * (k - p)
        target_phi = phase[nearest, t] + np.pi * (k_idx - nearest)
        u_re = (1.0 - alpha_f) * locked_re[:, t] + alpha_f * np.cos(target_phi)
        u_im = (1.0 - alpha_f) * locked_im[:, t] + alpha_f * np.sin(target_phi)
        norm = np.sqrt(u_re * u_re + u_im * u_im + 1e-8)
        locked_re[:, t] = u_re / norm
        locked_im[:, t] = u_im / norm

    spec = amp * (locked_re + 1j * locked_im)

    def _istft(s):
        frames = np.fft.irfft(s, n=n_fft, axis=0).astype(np.float32)
        win = hann_window_np(n_fft)
        frames *= win[:, None]
        out_len = (T - 1) * hop_length + n_fft
        y = np.zeros(out_len, dtype=np.float32)
        env = np.zeros(out_len, dtype=np.float32)
        w2 = win * win
        for idx in range(T):
            st = idx * hop_length
            y[st : st + n_fft] += frames[:, idx]
            env[st : st + n_fft] += w2
        m = env > 1e-8
        y[m] /= env[m]
        pad = n_fft // 2
        return y[pad : pad + T * hop_length]

    y0 = _istft(spec)

    if beta > 0.0:
        # 2. 1-step STFT consistency projection
        pad = n_fft // 2
        y_pad = np.pad(y0, (pad, pad), mode="reflect")
        win = hann_window_np(n_fft)
        stride = y_pad.strides[0]
        frames_re = np.lib.stride_tricks.as_strided(y_pad, shape=(T, n_fft), strides=(hop_length * stride, stride)) * win[None, :]
        s_proj = np.fft.rfft(frames_re, n=n_fft, axis=1).T  # (513, T)
        s_proj_unit = s_proj / (np.abs(s_proj) + 1e-8)
        blended = (1.0 - beta) * spec + beta * amp * s_proj_unit
        phase_out = np.angle(blended)
        spec_final = amp * (np.cos(phase_out) + 1j * np.sin(phase_out))
        return _istft(spec_final)

    return y0
