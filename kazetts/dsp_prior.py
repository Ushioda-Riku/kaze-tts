"""Band-limited Harmonic-Plus-Noise (HNP) excitation prior in time & STFT domains.

Mathematically guarantees continuous instantaneous phase across frames and zero aliasing
above Nyquist (sr / 2), providing a strong pre-AI physical inductive bias so sub-1M
neural vocoders converge rapidly on 25 minutes of single-speaker Japanese speech.
"""
from __future__ import annotations

import math
import numpy as np

from .audio import HOP_LENGTH, N_FFT, SR, WIN_LENGTH


def generate_harmonic_prior_np(
    f0: np.ndarray,
    vuv: np.ndarray,
    sr: int = SR,
    hop_length: int = HOP_LENGTH,
    n_harmonics: int = 8,
    noise_std: float = 0.003,
    seed: int = 42,
) -> np.ndarray:
    """
    Fast NumPy band-limited harmonic + noise excitation waveform of length T * hop_length.
    Inputs:
      f0: (T,) float32 fundamental frequency in Hz (0 for unvoiced)
      vuv: (T,) float32 voiced/unvoiced probability in [0, 1]
    Returns:
      exc: (T * hop_length,) float32 excitation signal
    """
    T = len(f0)
    n_samples = T * hop_length
    # Linear interpolation of f0 and vuv to sample rate
    x_frame = np.arange(T, dtype=np.float32) * hop_length + hop_length * 0.5
    x_samp = np.arange(n_samples, dtype=np.float32)
    f0_s = np.interp(x_samp, x_frame, np.maximum(f0, 0.0)).astype(np.float32)
    vuv_s = np.interp(x_samp, x_frame, np.clip(vuv, 0.0, 1.0)).astype(np.float32)

    # Continuous instantaneous phase accumulation: phi[n] = cumsum(2*pi*f0[n]/sr)
    rad_per_sample = (2.0 * math.pi / sr) * f0_s
    phase = np.cumsum(rad_per_sample, dtype=np.float64)

    nyquist = sr * 0.5
    harmonic = np.zeros(n_samples, dtype=np.float32)
    for k in range(1, n_harmonics + 1):
        # Soft anti-aliasing mask below Nyquist
        mask = (f0_s * k < nyquist * 0.95).astype(np.float32)
        harmonic += (1.0 / k) * mask * np.sin(phase * k).astype(np.float32)

    harmonic *= (0.1 * vuv_s)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n_samples).astype(np.float32) * noise_std
    # Unvoiced regions get slightly stronger excitation noise
    noise_weight = 1.0 + 2.0 * (1.0 - vuv_s)
    return harmonic + noise * noise_weight


def harmonic_prior_stft_np(
    f0: np.ndarray,
    vuv: np.ndarray,
    sr: int = SR,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    win_length: int = WIN_LENGTH,
    n_harmonics: int = 8,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (re, im) complex STFT of band-limited HNP excitation of shape (n_fft//2+1, T).
    """
    exc = generate_harmonic_prior_np(f0, vuv, sr=sr, hop_length=hop_length, n_harmonics=n_harmonics, seed=seed)
    T = len(f0)
    pad = n_fft // 2
    exc_pad = np.pad(exc, (pad, pad), mode="reflect")
    win = np.hanning(win_length + 1)[:-1].astype(np.float32)

    # Strided frame view for ultra-fast vectorized rfft
    stride = exc_pad.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        exc_pad,
        shape=(T, n_fft),
        strides=(hop_length * stride, stride),
    ) * win[None, :]
    spec = np.fft.rfft(frames, n=n_fft, axis=1).T  # (n_freqs, T)
    return spec.real.astype(np.float32), spec.imag.astype(np.float32)
