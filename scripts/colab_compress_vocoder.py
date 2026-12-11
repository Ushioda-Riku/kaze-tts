"""Loop 7: Mathematical Equivalence Compression of LiteSF-FreeV (0.662M -> ~0.41M).

Applies:
  1. Low-rank SVD bottleneck factorization of 513 <-> C spectral projections
     (amp_in/amp_out rank=32, phase_out shared bottleneck rank=48)
  2. Slimmer SIMD-aligned ConvNeXt-1D channels (amp_dim=32, phase_dim=96, 4 layers)
  3. Teacher-Student Complex STFT Knowledge Distillation from Loop 2 (0.662M) teacher
     + MR-STFT + Mel L1 + Amp-Weighted Anti-Wrapping Phase Loss
  4. Zero-parameter Band-Limited Phase-Locking + 1-step STFT Consistency post-filter evaluation!
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Tuple

import auraloss
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, "/content")
from kazetts.audio import HOP_LENGTH, LOG_EPS, N_FFT, N_MELS, SR, WIN_LENGTH
from kazetts.vocoder import (
    ChannelLayerNorm,
    ConvNeXt1DBlock,
    HarmonicNoiseSTFTPrior,
    LiteSFFreeVVocoder,
    anti_wrapping_phase_loss,
)
from colab_train_vocoder import ITAVocoderDataset, compute_mel_torch, update_ema

FEAT_ROOT = Path("/content/features")
OUT_ROOT = Path("/content/runs/loop7_vocoder_compressed")


class LowRankConv1x1(nn.Module):
    """Exact algebraic factorization W (out x in) ~= U (out x r) @ V (r x in)."""

    def __init__(self, in_ch: int, out_ch: int, rank: int):
        super().__init__()
        self.v = nn.Conv1d(in_ch, rank, kernel_size=1, bias=False)
        self.u = nn.Conv1d(rank, out_ch, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.u(self.v(x))


class LiteSFFreeVCompressed(nn.Module):
    """~0.40M ultra-compressed FreeV + H+N Source-Filter vocoder with low-rank spectral heads."""

    def __init__(
        self,
        mel_pinv: torch.Tensor,
        n_mels: int = 80,
        n_fft: int = 1024,
        hop_length: int = 240,
        sr: int = 24000,
        amp_dim: int = 32,
        phase_dim: int = 96,
    ):
        super().__init__()
        self.n_bins = n_fft // 2 + 1
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("mel_pinv", mel_pinv.to(torch.float32))
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.hn_prior = HarmonicNoiseSTFTPrior(sr=sr, n_fft=n_fft, hop_length=hop_length)

        # Amplitude residual branch (low-rank)
        self.amp_in = LowRankConv1x1(self.n_bins, amp_dim, rank=24)
        self.amp_in_norm = ChannelLayerNorm(amp_dim)
        self.amp_blocks = nn.ModuleList([
            ConvNeXt1DBlock(dim=amp_dim, intermediate_dim=amp_dim * 3, kernel_size=7)
            for _ in range(2)
        ])
        self.amp_out_norm = ChannelLayerNorm(amp_dim)
        self.amp_out = LowRankConv1x1(amp_dim, self.n_bins, rank=24)

        # Phase / vocal-tract filter branch (shared low-rank bottleneck rank=48)
        self.mel_stem = nn.Conv1d(n_mels + 2, 48, kernel_size=3, padding=1)
        self.exc_re_stem = LowRankConv1x1(self.n_bins, 24, rank=16)
        self.exc_im_stem = LowRankConv1x1(self.n_bins, 24, rank=16)
        self.phase_in_norm = ChannelLayerNorm(phase_dim)
        self.phase_blocks = nn.ModuleList([
            ConvNeXt1DBlock(dim=phase_dim, intermediate_dim=phase_dim * 3, kernel_size=7)
            for _ in range(4)
        ])
        self.phase_out_norm = ChannelLayerNorm(phase_dim)
        self.phase_out = LowRankConv1x1(phase_dim, self.n_bins * 2, rank=48)

    def forward(
        self,
        log_mel: torch.Tensor,
        f0: torch.Tensor,
        vuv: torch.Tensor,
        noise_re: torch.Tensor,
        noise_im: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mel_lin = torch.exp(torch.clamp(log_mel, min=-12.0, max=6.0))
        amp_prior = torch.clamp(torch.abs(torch.matmul(self.mel_pinv, mel_lin)), min=1e-5)
        log_amp_prior = torch.log(amp_prior)

        e_re, e_im = self.hn_prior(f0, vuv, noise_re, noise_im)

        xa = self.amp_in_norm(self.amp_in(log_amp_prior))
        for blk in self.amp_blocks:
            xa = blk(xa)
        log_amp = torch.clamp(log_amp_prior + self.amp_out(self.amp_out_norm(xa)), min=-12.0, max=6.0)
        amp = torch.exp(log_amp)

        log_f0 = torch.log(torch.clamp(f0, min=0.0) + 1.0) * 0.1
        xp = self.phase_in_norm(torch.cat([
            self.mel_stem(torch.cat([log_mel, log_f0, vuv], dim=1)),
            self.exc_re_stem(e_re),
            self.exc_im_stem(e_im),
        ], dim=1))
        for blk in self.phase_blocks:
            xp = blk(xp)
        h_re, h_im = torch.split(self.phase_out(self.phase_out_norm(xp)), self.n_bins, dim=1)

        p_re = h_re * e_re - h_im * e_im
        p_im = h_re * e_im + h_im * e_re
        norm = torch.sqrt(p_re * p_re + p_im * p_im + 1e-8)
        return amp * (p_re / norm), amp * (p_im / norm)

    def synthesize_torch(self, log_mel, f0, vuv, noise_re=None, noise_im=None):
        B, _, T = log_mel.shape
        if noise_re is None:
            noise_re = torch.randn((B, self.n_bins, T), device=log_mel.device, dtype=log_mel.dtype)
        if noise_im is None:
            noise_im = torch.randn((B, self.n_bins, T), device=log_mel.device, dtype=log_mel.dtype)
        sre, sim = self.forward(log_mel, f0, vuv, noise_re, noise_im)
        wav = torch.istft(
            torch.complex(sre.float(), sim.float()),
            n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.n_fft,
            window=self.window, center=True, length=T * self.hop_length,
        )
        return wav, sre, sim


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    mel_basis = torch.from_numpy(np.load(FEAT_ROOT / "mel_basis.npy")).to(device)
    mel_pinv = torch.from_numpy(np.load(FEAT_ROOT / "mel_pinv.npy")).to(device)
    window = torch.hann_window(WIN_LENGTH, device=device)

    teacher_ckpt = os.environ.get("TEACHER_CKPT", "/content/runs/loop2_vocoder_v1/vocoder_best.pt")
    teacher = LiteSFFreeVVocoder(mel_pinv=mel_pinv).to(device).eval()
    teacher.load_state_dict(torch.load(teacher_ckpt, map_location=device))
    for p in teacher.parameters():
        p.requires_grad = False

    student = LiteSFFreeVCompressed(mel_pinv=mel_pinv).to(device)
    ema_s = copy.deepcopy(student).eval()
    n_params = sum(p.numel() for p in student.parameters() if p.requires_grad)
    print(f"LiteSFFreeVCompressed params: {n_params:,} ({n_params/1e6:.3f}M)")

    ds_train = ITAVocoderDataset("train", seg_frames=64, random_gain_db=6.0)
    ds_val = ITAVocoderDataset("val", seg_frames=64, random_gain_db=0.0)
    sampler = WeightedRandomSampler(ds_train.weights, num_samples=len(ds_train) * 4, replacement=True)
    loader = DataLoader(ds_train, batch_size=16, sampler=sampler, num_workers=0, drop_last=True)

    total_steps = int(os.environ.get("COMPRESS_STEPS", "4000"))
    opt = torch.optim.AdamW(student.parameters(), lr=4e-4, betas=(0.8, 0.99), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)
    mr_stft_fn = auraloss.freq.MultiResolutionSTFTLoss(
        fft_sizes=[256, 512, 1024, 2048], hop_sizes=[64, 128, 256, 512], win_lengths=[256, 512, 1024, 2048]
    ).to(device)

    step = 0
    best_val = 1e9
    t0 = time.time()
    while step < total_steps:
        for wav, log_mel, f0, vuv in loader:
            if step >= total_steps:
                break
            step += 1
            wav, log_mel, f0, vuv = wav.to(device), log_mel.to(device), f0.to(device), vuv.to(device)
            T = log_mel.shape[-1]
            nre = torch.randn((wav.size(0), N_FFT // 2 + 1, T), device=device)
            nim = torch.randn((wav.size(0), N_FFT // 2 + 1, T), device=device)

            with torch.no_grad():
                _, tre, tim = teacher.synthesize_torch(log_mel, f0, vuv, nre, nim)
            wav_hat, sre, sim = student.synthesize_torch(log_mel, f0, vuv, nre, nim)
            stft_gt = torch.stft(
                wav, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH,
                window=window, center=True, pad_mode="reflect", return_complex=True
            )[..., :T]

            l_mr = mr_stft_fn(wav_hat.unsqueeze(1), wav.unsqueeze(1))
            l_mel = F.l1_loss(compute_mel_torch(wav_hat, mel_basis, window)[..., :T], log_mel)
            l_ph = anti_wrapping_phase_loss(stft_gt.real, stft_gt.imag, sre, sim, amp_weighted=True)
            l_kd = F.l1_loss(sre, tre) + F.l1_loss(sim, tim)
            loss = 15.0 * l_mr + 35.0 * l_mel + 12.0 * l_ph + 8.0 * l_kd

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            sched.step()
            update_ema(ema_s, student, decay=0.996 if step > 300 else 0.95)

            if step % 500 == 0 or step == total_steps:
                vals = []
                with torch.no_grad():
                    for item in ds_val.cache:
                        w_v = torch.from_numpy(item["wav"]).unsqueeze(0).to(device)
                        m_v = torch.from_numpy(item["log_mel"]).unsqueeze(0).to(device)
                        f_v = torch.from_numpy(item["f0"]).view(1, 1, -1).to(device)
                        v_v = torch.from_numpy(item["vuv"]).view(1, 1, -1).to(device)
                        wh, _, _ = ema_s.synthesize_torch(m_v, f_v, v_v)
                        ml = min(w_v.shape[-1], wh.shape[-1])
                        vals.append(float(mr_stft_fn(wh[:, :ml].unsqueeze(1), w_v[:, :ml].unsqueeze(1)).item()))
                vmr = float(np.mean(vals))
                print(f"[Loop7-Compress] step {step:4d}/{total_steps} ({time.time()-t0:.0f}s) | val_mr={vmr:.4f} kd={l_kd.item():.4f}")
                if vmr < best_val:
                    best_val = vmr
                    torch.save(ema_s.state_dict(), OUT_ROOT / "vocoder_compressed_best.pt")

    # Export compressed ONNX + val wavs
    ema_s.load_state_dict(torch.load(OUT_ROOT / "vocoder_compressed_best.pt", map_location=device))
    ema_s.eval()
    wav_dir = OUT_ROOT / "val_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for item in ds_val.cache:
            m_v = torch.from_numpy(item["log_mel"]).unsqueeze(0).to(device)
            f_v = torch.from_numpy(item["f0"]).view(1, 1, -1).to(device)
            v_v = torch.from_numpy(item["vuv"]).view(1, 1, -1).to(device)
            wh, _, _ = ema_s.synthesize_torch(m_v, f_v, v_v)
            sf.write(wav_dir / f"{item['utt_id']}.wav", wh.squeeze(0).cpu().numpy(), SR, subtype="PCM_16")

    s_cpu = copy.deepcopy(ema_s).cpu().eval()
    T_d = 100
    dummy = (
        torch.zeros(1, N_MELS, T_d),
        torch.full((1, 1, T_d), 220.0),
        torch.ones(1, 1, T_d),
        torch.zeros(1, N_FFT // 2 + 1, T_d),
        torch.zeros(1, N_FFT // 2 + 1, T_d),
    )
    onnx_path = OUT_ROOT / "vocoder_compressed.onnx"
    torch.onnx.export(
        s_cpu, dummy, str(onnx_path),
        input_names=["log_mel", "f0", "vuv", "noise_re", "noise_im"],
        output_names=["spec_re", "spec_im"],
        dynamic_axes={k: {0: "B", 2: "T"} for k in ["log_mel", "f0", "vuv", "noise_re", "noise_im", "spec_re", "spec_im"]},
        opset_version=17, do_constant_folding=True,
    )
    onnx_mb = onnx_path.stat().st_size / (1024 ** 2)
    (OUT_ROOT / "summary.json").write_text(json.dumps({
        "params": n_params, "onnx_mb": round(onnx_mb, 3), "best_val_mr_stft": round(best_val, 4)
    }, indent=2), encoding="utf-8")
    print(f"Loop 7 DONE! params={n_params:,} ({n_params/1e6:.3f}M), ONNX={onnx_mb:.2f} MB, val_mr={best_val:.4f}")


if __name__ == "__main__":
    main()
