"""Loop 19B (Colab T4): WavLM-Base+ Perceptual Loss + SlimMPD/MRD GAN Fine-tuning for KazeVocoderMicro (0.348M) & LiteSF-FreeV (0.662M)."""
from __future__ import annotations

import copy
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import WavLMModel

sys.path.insert(0, "/content")
from kazetts.audio import HOP_LENGTH, N_FFT, N_MELS, SR, build_mel_basis, build_mel_pinv
from kazetts.vocoder import LiteSFFreeVVocoder, SlimMultiPeriodDiscriminator, SlimMultiResolutionDiscriminator
from kazetts.vocoder_micro import KazeVocoderMicro
from kazetts.losses import (
    MultiResSTFTLoss,
    feature_matching_loss,
    hinge_discriminator_loss,
    hinge_generator_loss,
    vuv_weighted_anti_wrapping_phase_loss,
)

DATA_DIR = Path("/content/ita_24k")
FEAT_DIR = DATA_DIR / "features"


class VocSegDataset(torch.utils.data.Dataset):
    def __init__(self, meta_path: Path, seg_frames: int = 80, is_train: bool = True):
        self.rows = [json.loads(l) for l in meta_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.seg_frames = seg_frames
        self.is_train = is_train
        self.cache = []
        self.weights = []
        for r in self.rows:
            npz = np.load(FEAT_DIR / f"{r['utt_id']}.npz")
            self.cache.append({
                "utt_id": r["utt_id"],
                "wav": npz["wav"],
                "log_mel": npz["log_mel"],
                "f0": npz["f0"],
                "vuv": npz["vuv"],
            })
            self.weights.append(1.5 if r.get("subset") == "emotion" else 1.0)

    def __len__(self):
        return len(self.cache)

    def __getitem__(self, idx):
        it = self.cache[idx]
        wav, lm, f0, vuv = it["wav"], it["log_mel"], it["f0"], it["vuv"]
        T = lm.shape[1]
        if self.is_train:
            if T > self.seg_frames:
                s = np.random.randint(0, T - self.seg_frames)
                lm, f0, vuv = lm[:, s : s + self.seg_frames], f0[s : s + self.seg_frames], vuv[s : s + self.seg_frames]
                wav = wav[s * HOP_LENGTH : (s + self.seg_frames) * HOP_LENGTH]
            elif T < self.seg_frames:
                pf = self.seg_frames - T
                lm = np.pad(lm, ((0, 0), (0, pf)), mode="edge")
                f0 = np.pad(f0, (0, pf), mode="constant")
                vuv = np.pad(vuv, (0, pf), mode="constant")
                wav = np.pad(wav, (0, pf * HOP_LENGTH), mode="constant")
        return (
            torch.from_numpy(lm.astype(np.float32)),
            torch.from_numpy(f0.astype(np.float32)).unsqueeze(0),
            torch.from_numpy(vuv.astype(np.float32)).unsqueeze(0),
            torch.from_numpy(wav.astype(np.float32)),
            it["utt_id"],
        )


def resample_24k_to_16k_diff(wav24: torch.Tensor) -> torch.Tensor:
    """Differentiable 24kHz -> 16kHz resampling via linear/bicubic interpolation on GPU."""
    # Exact 2/3 ratio: 80 frames @ 24kHz = 19200 samples -> 12800 samples @ 16kHz
    target_len = (wav24.shape[-1] * 2) // 3
    return F.interpolate(wav24.unsqueeze(1), size=target_len, mode="linear", align_corners=False).squeeze(1)


def wavlm_perceptual_loss(wavlm: WavLMModel, wav_hat24: torch.Tensor, wav_gt24: torch.Tensor) -> torch.Tensor:
    w_h16 = resample_24k_to_16k_diff(wav_hat24)
    w_g16 = resample_24k_to_16k_diff(wav_gt24)
    with torch.no_grad():
        out_g = wavlm(w_g16, output_hidden_states=True)
        fg = torch.stack([out_g.hidden_states[l] for l in (6, 7, 8, 9)], dim=0).mean(dim=0)  # [B, T, 768]
    out_h = wavlm(w_h16, output_hidden_states=True)
    fh = torch.stack([out_h.hidden_states[l] for l in (6, 7, 8, 9)], dim=0).mean(dim=0)
    cos_l = (1.0 - F.cosine_similarity(fh, fg, dim=-1)).mean()
    l1_l = F.l1_loss(fh, fg)
    return cos_l + 0.1 * l1_l


def train_wavlm_vocoder(voc: nn.Module, wavlm: WavLMModel, ds_tr, ds_va, device: torch.device, steps: int = 1200, tag: str = "micro"):
    mpd = SlimMultiPeriodDiscriminator().to(device)
    mrd = SlimMultiResolutionDiscriminator().to(device)
    mrstft = MultiResSTFTLoss().to(device)
    win = torch.hann_window(N_FFT, device=device)

    ema_voc = copy.deepcopy(voc).eval()
    opt_g = torch.optim.AdamW(voc.parameters(), lr=1.5e-4, betas=(0.8, 0.99), weight_decay=0.01)
    opt_d = torch.optim.AdamW(list(mpd.parameters()) + list(mrd.parameters()), lr=1.5e-4, betas=(0.8, 0.99))
    loader = DataLoader(ds_tr, batch_size=12, sampler=WeightedRandomSampler(ds_tr.weights, len(ds_tr), replacement=True), drop_last=True)

    t0 = time.time()
    step = 0
    while step < steps:
        for lm, f0, vuv, wgt, _ in loader:
            if step >= steps:
                break
            step += 1
            lm, f0, vuv, wgt = lm.to(device), f0.to(device), vuv.to(device), wgt.to(device)
            T = lm.shape[-1]
            n_re = torch.randn((lm.size(0), 513, T), device=device)
            n_im = torch.randn((lm.size(0), 513, T), device=device)
            voc.train(); mpd.train(); mrd.train()
            w_hat, s_re, s_im = voc.synthesize_torch(lm, f0, vuv, n_re, n_im)

            opt_d.zero_grad(set_to_none=True)
            y_r, y_g = wgt.unsqueeze(1), w_hat.detach().unsqueeze(1)
            mpd_r, mpd_g, _, _ = mpd(y_r, y_g)
            mrd_r, mrd_g, _, _ = mrd(y_r, y_g)
            loss_d = hinge_discriminator_loss(mpd_r, mpd_g) + hinge_discriminator_loss(mrd_r, mrd_g)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(list(mpd.parameters()) + list(mrd.parameters()), 1.0)
            opt_d.step()

            opt_g.zero_grad(set_to_none=True)
            stft_gt = torch.stft(wgt, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT, window=win, center=True, return_complex=True)[..., :T]
            l_mr = mrstft(w_hat, wgt)
            l_ph = vuv_weighted_anti_wrapping_phase_loss(stft_gt.real, stft_gt.imag, s_re, s_im, vuv)
            l_wlm = wavlm_perceptual_loss(wavlm, w_hat, wgt)
            y_r, y_g = wgt.unsqueeze(1), w_hat.unsqueeze(1)
            _, mpd_g, fm_pr, fm_pg = mpd(y_r, y_g)
            _, mrd_g, fm_rr, fm_rg = mrd(y_r, y_g)
            l_adv = hinge_generator_loss(mpd_g) + hinge_generator_loss(mrd_g)
            l_fm = feature_matching_loss(fm_pr, fm_pg) + feature_matching_loss(fm_rr, fm_rg)

            loss_g = 12.0 * l_mr + 8.0 * l_ph + 8.0 * l_wlm + 2.0 * l_adv + 5.0 * l_fm
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(voc.parameters(), 1.0)
            opt_g.step()

            with torch.no_grad():
                for ep, p in zip(ema_voc.parameters(), voc.parameters()):
                    ep.data.mul_(0.998).add_(p.data, alpha=0.002)
            if step % 300 == 0 or step == steps:
                print(f"  [WavLM-Voc-{tag} {step:4d}/{steps} {time.time()-t0:.1f}s] MR={l_mr.item():.3f} WavLM={l_wlm.item():.3f} D={loss_d.item():.3f}", flush=True)
    return ema_voc.eval()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mel_pinv = torch.from_numpy(build_mel_pinv(build_mel_basis(), rcond=1e-4)).to(device)
    ds_tr = VocSegDataset(DATA_DIR / "metadata_train.jsonl", seg_frames=80, is_train=True)
    ds_va = VocSegDataset(DATA_DIR / "metadata_val.jsonl", seg_frames=80, is_train=False)

    print("Loading WavLM-Base+ for Perceptual Loss...", flush=True)
    wavlm = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").to(device).eval()
    for p in wavlm.parameters():
        p.requires_grad = False

    # Fine-tune LiteSF-FreeV (0.662M) with WavLM + GAN
    voc_f = LiteSFFreeVVocoder(mel_pinv=mel_pinv).to(device)
    voc_f.load_state_dict(torch.load("/content/checkpoints/vocoder/vocoder_best.pt", map_location=device))
    ema_f = train_wavlm_vocoder(voc_f, wavlm, ds_tr, ds_va, device, steps=1000, tag="FreeV")
    torch.save(ema_f.state_dict(), "/content/vocoder_wavlm_freev.pt")

    # Fine-tune KazeVocoderMicro (0.348M) with WavLM + GAN
    with zipfile.ZipFile("/content/loop13_out.zip", "r") as zf:
        zf.extract("checkpoints/vocoder_micro_best.pt", "/content/tmp_l13")
    voc_m = KazeVocoderMicro(mel_pinv=mel_pinv, dim=112, n_layers=4, amp_rank=40, phase_rank=48).to(device)
    voc_m.load_state_dict(torch.load("/content/tmp_l13/checkpoints/vocoder_micro_best.pt", map_location=device))
    ema_m = train_wavlm_vocoder(voc_m, wavlm, ds_tr, ds_va, device, steps=1200, tag="Micro")
    ema_m.reparameterize()
    torch.save(ema_m.state_dict(), "/content/vocoder_wavlm_micro.pt")

    del wavlm
    torch.cuda.empty_cache()

    # Evaluate both on GT Mel Held-out 42
    from scripts.colab_eval_quality import evaluate_dir
    for tag, vm in [("loop19_wavlm_freev_gtmel", ema_f), ("loop19_wavlm_micro_gtmel", ema_m)]:
        wdir = Path(f"/content/eval_{tag}")
        wdir.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            for i in range(len(ds_va)):
                lm, f0, vuv, _, uid = ds_va[i]
                wh, _, _ = vm.synthesize_torch(lm.unsqueeze(0).to(device), f0.unsqueeze(0).to(device), vuv.unsqueeze(0).to(device))
                sf.write(wdir / f"{uid}.wav", wh.squeeze(0).cpu().numpy(), SR, subtype="PCM_16")
        evaluate_dir(wdir, Path(f"/content/quality_{tag}.json"), is_vocoder_only=True, skip_asr=False)


if __name__ == "__main__":
    main()
