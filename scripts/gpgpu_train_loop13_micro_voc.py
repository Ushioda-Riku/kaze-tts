import os
"""Loop 13: KazeVocoderMicro (0.28M) Distillation + 7-Scale DAC Multi-Scale Mel + GTA-FT (Predicted-Mel Adaptation).

Synthesizes SA-3 (0.28M L2-cache resident vocoder) and SA-10 (7-scale Multi-Scale Mel + GTA-FT).
Also fine-tunes LiteSF-FreeV (0.662M) and LiteSF-FreeV-Ultra (0.491M) with GTA Predicted Mel from Loop 11 Model A/B,
then synthesizes Held-out 42 E2E wavs for SpeechMOS + Kotoba-Whisper-v2.0 + WORLD evaluation.
"""
from __future__ import annotations

import copy
import json
import sys
import time
import wave
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

WORK_DIR = Path(os.environ.get("KAZE_WORK_DIR", "."))
sys.path.insert(0, str(WORK_DIR))

from kazetts.audio import HOP_LENGTH, N_FFT, N_MELS, SR, build_mel_basis, build_mel_pinv
from kazetts.g2p import VOCAB_SIZE
from kazetts.acoustic import NanoConvAcousticModel
from kazetts.acoustic_utau import NanoConvUTAUIPModel
from kazetts.vocoder import LiteSFFreeVVocoder
from kazetts.vocoder_compressed import LiteSFFreeVUltra
from kazetts.vocoder_micro import KazeVocoderMicro
from kazetts.losses import MultiResSTFTLoss, vuv_weighted_anti_wrapping_phase_loss


def read_wav_pcm16(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def write_wav_pcm16(path: Path, wav_np: np.ndarray, sr: int = SR):
    pcm = (np.clip(wav_np, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


class DAC7ScaleMelLoss(nn.Module):
    """SA-10 DAC-style 7-scale Multi-Scale Mel-Spectrogram L1 Loss (windows 32..2048)."""

    def __init__(self, sr: int = SR):
        super().__init__()
        self.scales = [
            (32, 8, 5),
            (64, 16, 10),
            (128, 32, 20),
            (256, 64, 40),
            (512, 128, 80),
            (1024, 256, 160),
            (2048, 512, 320),
        ]
        for i, (n_fft, _, n_mels) in enumerate(self.scales):
            self.register_buffer(f"win_{i}", torch.hann_window(n_fft), persistent=False)
            fb = self._mel_fb(sr, n_fft, n_mels)
            self.register_buffer(f"fb_{i}", torch.from_numpy(fb), persistent=False)

    @staticmethod
    def _mel_fb(sr: int, n_fft: int, n_mels: int) -> np.ndarray:
        n_freqs = n_fft // 2 + 1
        fmin, fmax = 0.0, sr / 2.0
        def hz2mel(f): return 2595.0 * np.log10(1.0 + f / 700.0)
        def mel2hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
        m_pts = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
        hz_pts = mel2hz(m_pts)
        freqs = np.linspace(0.0, sr / 2.0, n_freqs)
        fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
        for m in range(n_mels):
            lo, mid, hi = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
            up = (freqs - lo) / max(mid - lo, 1e-6)
            dn = (hi - freqs) / max(hi - mid, 1e-6)
            fb[m] = np.maximum(0.0, np.minimum(up, dn))
        return fb

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if y_hat.dim() == 3:
            y_hat = y_hat.squeeze(1)
        if y.dim() == 3:
            y = y.squeeze(1)
        total = 0.0
        for i, (n_fft, hop, _) in enumerate(self.scales):
            if y.shape[-1] < n_fft:
                continue
            win = getattr(self, f"win_{i}")
            fb = getattr(self, f"fb_{i}")
            sh = torch.abs(torch.stft(y_hat, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True))
            sg = torch.abs(torch.stft(y, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True))
            mh = torch.log(torch.matmul(fb, sh).clamp(min=1e-5))
            mg = torch.log(torch.matmul(fb, sg).clamp(min=1e-5))
            total = total + F.l1_loss(mh, mg)
        return total / float(len(self.scales))


class GTAVocoderDataset(torch.utils.data.Dataset):
    def __init__(self, items: list[dict], seg_frames: int = 64, is_train: bool = True, gta_prob: float = 0.5):
        self.items = items
        self.seg_frames = seg_frames
        self.is_train = is_train
        self.gta_prob = gta_prob
        self.weights = [1.5 if it["subset"] == "emotion" else 1.0 for it in items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        use_gta = self.is_train and (np.random.rand() < self.gta_prob)
        log_mel = it["gta_mel"] if use_gta else it["gt_mel"]
        f0 = it["f0"]
        vuv = it["vuv"]
        wav = it["wav"]
        T = log_mel.shape[1]
        if self.is_train:
            if T > self.seg_frames:
                s = np.random.randint(0, T - self.seg_frames)
                log_mel = log_mel[:, s : s + self.seg_frames]
                f0 = f0[s : s + self.seg_frames]
                vuv = vuv[s : s + self.seg_frames]
                wav = wav[s * HOP_LENGTH : (s + self.seg_frames) * HOP_LENGTH]
            elif T < self.seg_frames:
                pad_f = self.seg_frames - T
                log_mel = np.pad(log_mel, ((0, 0), (0, pad_f)), mode="edge")
                f0 = np.pad(f0, (0, pad_f), mode="constant")
                vuv = np.pad(vuv, (0, pad_f), mode="constant")
                wav = np.pad(wav, (0, pad_f * HOP_LENGTH), mode="constant")
        else:
            max_f = min(T, 256)
            log_mel = log_mel[:, :max_f]
            f0 = f0[:max_f]
            vuv = vuv[:max_f]
            wav = wav[: max_f * HOP_LENGTH]
        return (
            torch.from_numpy(log_mel.astype(np.float32)),
            torch.from_numpy(f0.astype(np.float32)).unsqueeze(0),
            torch.from_numpy(vuv.astype(np.float32)).unsqueeze(0),
            torch.from_numpy(wav.astype(np.float32)),
        )


def main():
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Unzip raw 24kHz wavs into ./work/ita_data
    ita_dir = WORK_DIR / "ita_data"
    if not (ita_dir / "metadata_train.jsonl").exists():
        ita_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(WORK_DIR / "ita_24k_bundle.zip", "r") as zf:
            zf.extractall(ita_dir)
        print("Extracted ita_24k_bundle.zip", flush=True)

    pack = torch.load(WORK_DIR / "kaze_feat_pack.pt", map_location="cpu", weights_only=False)
    stats = pack["stats"]
    prepared = torch.load(WORK_DIR / "aligned_prepared.pt", map_location="cpu", weights_only=False)

    mel_mean = np.array(stats["mel_mean"], dtype=np.float32)[:, None]
    mel_std = np.array(stats["mel_std"], dtype=np.float32)[:, None]
    mel_mean_t = torch.tensor(stats["mel_mean"], device=device).view(1, N_MELS, 1)
    mel_std_t = torch.tensor(stats["mel_std"], device=device).view(1, N_MELS, 1)
    f0_mean, f0_std = float(stats["log_f0_mean"]), float(stats["log_f0_std"])

    # Load Loop 11 Model A to generate GTA (Ground-Truth Aligned) predicted Mels
    model_a = NanoConvAcousticModel(vocab_size=VOCAB_SIZE, dropout=0.15).to(device).eval()
    model_a.load_state_dict(torch.load(WORK_DIR / "acoustic_loop11_best.pt", map_location=device))

    # Map utt_id -> wav_rel from metadata
    wav_map = {}
    for sp in ("train", "val"):
        for l in (ita_dir / f"metadata_{sp}.jsonl").read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                wav_map[r["utt_id"]] = ita_dir / r["wav_rel"]

    raw_lookup = {r["utt_id"]: r for sp in ("train", "val") for r in pack[sp]}
    voc_items = {"train": [], "val": []}
    with torch.no_grad():
        for sp in ("train", "val"):
            for it in prepared[sp]:
                uid = it["utt_id"]
                wav = read_wav_pcm16(wav_map[uid])
                rem = len(wav) % HOP_LENGTH
                if rem != 0:
                    wav = np.pad(wav, (0, HOP_LENGTH - rem), mode="constant")
                gt_mel = raw_lookup[uid]["log_mel"].astype(np.float32)
                T = gt_mel.shape[1]
                wav = wav[: T * HOP_LENGTH]
                f0 = raw_lookup[uid]["f0"].astype(np.float32)[:T]
                vuv = raw_lookup[uid]["vuv"].astype(np.float32)[:T]

                # Generate GTA predicted Mel (teacher-forced duration, predicted F0/VUV/Energy -> exact exposure match!)
                ph_t = torch.from_numpy(it["ph_ids"]).unsqueeze(0).to(device)
                dur_t = torch.from_numpy(it["dur"]).unsqueeze(0).to(device)
                out = model_a(ph_t, durations_gt=dur_t, f0_gt_norm=None, vuv_gt=None, energy_gt_norm=None)
                gta_mel = (out["mel_final"] * mel_std_t + mel_mean_t).squeeze(0).cpu().numpy()[:, :T]

                voc_items[sp].append({
                    "utt_id": uid,
                    "subset": it["subset"],
                    "gt_mel": gt_mel,
                    "gta_mel": gta_mel,
                    "f0": f0,
                    "vuv": vuv,
                    "wav": wav,
                })
    print(f"Prepared GTA Vocoder datasets: train={len(voc_items['train'])}, val={len(voc_items['val'])}", flush=True)

    mel_pinv = torch.from_numpy(build_mel_pinv(build_mel_basis(), rcond=1e-4)).to(device)
    win = torch.hann_window(N_FFT, device=device)
    mrstft = MultiResSTFTLoss().to(device)
    dac7 = DAC7ScaleMelLoss(SR).to(device)

    teacher = LiteSFFreeVVocoder(mel_pinv=mel_pinv).to(device).eval()
    teacher.load_state_dict(torch.load(WORK_DIR / "vocoder_best.pt", map_location=device))
    for p in teacher.parameters():
        p.requires_grad = False

    # 2. Train KazeVocoderMicro (0.28M) with 7-scale DAC Mel + MRSTFT + Phase + KD + GTA mix
    print("\n=== STEP A: Training KazeVocoderMicro (~0.28M, 3000 steps, 7-Scale DAC Mel + GTA) ===", flush=True)
    micro = KazeVocoderMicro(mel_pinv=mel_pinv, dim=112, n_layers=4, amp_rank=40, phase_rank=48).to(device)
    ema_micro = copy.deepcopy(micro).eval()
    n_micro = sum(p.numel() for p in micro.parameters())
    print(f"KazeVocoderMicro trainable params: {n_micro:,} ({n_micro/1e6:.3f}M)", flush=True)

    ds_tr = GTAVocoderDataset(voc_items["train"], seg_frames=64, is_train=True, gta_prob=0.5)
    ds_va = GTAVocoderDataset(voc_items["val"], seg_frames=64, is_train=False, gta_prob=0.0)
    loader = DataLoader(ds_tr, batch_size=24, sampler=WeightedRandomSampler(ds_tr.weights, len(ds_tr), replacement=True), drop_last=True)

    opt = torch.optim.AdamW(micro.parameters(), lr=4e-4, betas=(0.8, 0.99), weight_decay=0.01)
    steps_micro = 3000
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_micro, eta_min=1e-5)
    t0 = time.time()
    best_vm = 999.0
    step = 0
    while step < steps_micro:
        for lm, f0, vuv, wgt in loader:
            if step >= steps_micro:
                break
            step += 1
            lm, f0, vuv, wgt = lm.to(device), f0.to(device), vuv.to(device), wgt.to(device)
            T = lm.shape[-1]
            n_re = torch.randn((lm.size(0), 513, T), device=device)
            n_im = torch.randn((lm.size(0), 513, T), device=device)
            with torch.no_grad():
                t_re, t_im = teacher(lm, f0, vuv, n_re, n_im)
            w_hat, s_re, s_im = micro.synthesize_torch(lm, f0, vuv, n_re, n_im)
            stft_gt = torch.stft(wgt, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT, window=win, center=True, return_complex=True)[..., :T]
            l_mr = mrstft(w_hat, wgt)
            l_dac = dac7(w_hat, wgt)
            l_ph = vuv_weighted_anti_wrapping_phase_loss(stft_gt.real, stft_gt.imag, s_re, s_im, vuv)
            l_kd = F.l1_loss(s_re, t_re) + F.l1_loss(s_im, t_im)
            loss = 12.0 * l_mr + 15.0 * l_dac + 8.0 * l_ph + 8.0 * l_kd
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(micro.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for ep, p in zip(ema_micro.parameters(), micro.parameters()):
                    ep.data.mul_(0.998).add_(p.data, alpha=0.002)
            if step % 600 == 0 or step == steps_micro:
                ema_micro.eval()
                vals = []
                with torch.no_grad():
                    for i in range(min(12, len(ds_va))):
                        lmv, f0v, vuvv, wv = ds_va[i]
                        wh, _, _ = ema_micro.synthesize_torch(lmv.unsqueeze(0).to(device), f0v.unsqueeze(0).to(device), vuvv.unsqueeze(0).to(device))
                        vals.append(float(mrstft(wh, wv.unsqueeze(0).to(device)).item()))
                vm = float(np.mean(vals))
                if vm < best_vm:
                    best_vm = vm
                    torch.save(ema_micro.state_dict(), WORK_DIR / "vocoder_micro_best.pt")
                print(f"  [MicroVoc {step:4d}/{steps_micro} {time.time()-t0:.1f}s] MR={l_mr.item():.3f} DAC7={l_dac.item():.3f} | ValMR={vm:.4f} (best={best_vm:.4f})", flush=True)

    # 3. GTA Fine-tune LiteSF-FreeV (0.662M) for 1500 steps on Predicted Mel + 7-Scale DAC Mel
    print("\n=== STEP B: GTA Fine-tuning LiteSF-FreeV (0.662M, 1500 steps, Predicted-Mel Adaptation) ===", flush=True)
    voc_gta = LiteSFFreeVVocoder(mel_pinv=mel_pinv).to(device)
    voc_gta.load_state_dict(torch.load(WORK_DIR / "vocoder_best.pt", map_location=device))
    ema_gta = copy.deepcopy(voc_gta).eval()
    opt_g = torch.optim.AdamW(voc_gta.parameters(), lr=1.5e-4, betas=(0.8, 0.99), weight_decay=0.01)
    steps_gta = 1500
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=steps_gta, eta_min=1e-5)
    ds_gta = GTAVocoderDataset(voc_items["train"], seg_frames=64, is_train=True, gta_prob=0.8)
    loader_g = DataLoader(ds_gta, batch_size=24, sampler=WeightedRandomSampler(ds_gta.weights, len(ds_gta), replacement=True), drop_last=True)

    step = 0
    while step < steps_gta:
        for lm, f0, vuv, wgt in loader_g:
            if step >= steps_gta:
                break
            step += 1
            lm, f0, vuv, wgt = lm.to(device), f0.to(device), vuv.to(device), wgt.to(device)
            T = lm.shape[-1]
            n_re = torch.randn((lm.size(0), 513, T), device=device)
            n_im = torch.randn((lm.size(0), 513, T), device=device)
            w_hat, s_re, s_im = voc_gta.synthesize_torch(lm, f0, vuv, n_re, n_im)
            stft_gt = torch.stft(wgt, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT, window=win, center=True, return_complex=True)[..., :T]
            loss = 12.0 * mrstft(w_hat, wgt) + 15.0 * dac7(w_hat, wgt) + 8.0 * vuv_weighted_anti_wrapping_phase_loss(stft_gt.real, stft_gt.imag, s_re, s_im, vuv)
            opt_g.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(voc_gta.parameters(), 1.0)
            opt_g.step()
            sched_g.step()
            with torch.no_grad():
                for ep, p in zip(ema_gta.parameters(), voc_gta.parameters()):
                    ep.data.mul_(0.998).add_(p.data, alpha=0.002)
            if step % 500 == 0 or step == steps_gta:
                print(f"  [GTA-FreeV {step:4d}/{steps_gta}] loss={loss.item():.3f}", flush=True)
    torch.save(ema_gta.state_dict(), WORK_DIR / "vocoder_gta_best.pt")

    # 4. Synthesize Held-out 42 wavs for Loop 13 (GTA-FreeV & KazeVocoderMicro)
    ema_micro.load_state_dict(torch.load(WORK_DIR / "vocoder_micro_best.pt", map_location=device))
    ema_micro.eval()
    ema_micro.reparameterize()
    n_rep = sum(p.numel() for p in ema_micro.parameters())
    print(f"Reparameterized KazeVocoderMicro params: {n_rep:,} ({n_rep/1e6:.3f}M)", flush=True)

    zip_p = WORK_DIR / "loop13_out.zip"
    with zipfile.ZipFile(zip_p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # Vocoder-only GT Mel eval for KazeVocoderMicro
        wdir_m_gt = WORK_DIR / "eval_wavs/loop13_micro_gtmel"
        wdir_m_gt.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            for it in voc_items["val"]:
                lm = torch.from_numpy(it["gt_mel"]).unsqueeze(0).to(device)
                f0 = torch.from_numpy(it["f0"]).view(1, 1, -1).to(device)
                vuv = torch.from_numpy(it["vuv"]).view(1, 1, -1).to(device)
                wav, _, _ = ema_micro.synthesize_torch(lm, f0, vuv)
                wp = wdir_m_gt / f"{it['utt_id']}.wav"
                write_wav_pcm16(wp, wav.squeeze(0).cpu().numpy(), SR)
                zf.write(wp, f"eval_wavs/loop13_micro_gtmel/{it['utt_id']}.wav")

        # E2E eval: Model A + GTA-FreeV, Model A + KazeVocoderMicro
        for tag, voc_m in [("loop13_model_a_gta_freev", ema_gta), ("loop13_model_a_micro", ema_micro)]:
            wdir = WORK_DIR / "eval_wavs" / tag
            wdir.mkdir(parents=True, exist_ok=True)
            with torch.no_grad():
                for it in prepared["val"]:
                    ph = torch.from_numpy(it["ph_ids"]).unsqueeze(0).to(device)
                    out = model_a(ph)
                    log_mel = out["mel_final"] * mel_std_t + mel_mean_t
                    vuv_bin = (out["vuv_prob"] > 0.5).float()
                    f0_hz = torch.exp(out["log_f0_pred"] * f0_std + f0_mean) * vuv_bin
                    wav, _, _ = voc_m.synthesize_torch(log_mel, f0_hz, vuv_bin)
                    wp = wdir / f"{it['utt_id']}.wav"
                    write_wav_pcm16(wp, wav.squeeze(0).cpu().numpy(), SR)
                    zf.write(wp, f"eval_wavs/{tag}/{it['utt_id']}.wav")
            print(f"  Synthesized 42 wavs for {tag}", flush=True)

        for ck in ("vocoder_micro_best.pt", "vocoder_gta_best.pt"):
            zf.write(WORK_DIR / ck, f"checkpoints/{ck}")
    print(f"ALL DONE Loop 13! Packed {zip_p} ({zip_p.stat().st_size/(1024**2):.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
