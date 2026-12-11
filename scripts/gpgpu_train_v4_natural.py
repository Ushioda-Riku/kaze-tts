import os
"""Loop 34-36 (KazeTTS v4 Natural Voice Upgrade): Eliminate Subtle Electronic/Vocoder Artifacts.

Three targeted upgrades (zero RTF degradation, zero F0/CER degradation):
  - Loop 34: 2D Mel-Patch Discriminator + Mel Temporal-Flux & Frequency-Std Preservation
             on PostNet + dec_refine (Encoder, Duration, and F0/VUV Predictor strictly FROZEN!).
  - Loop 35: Joint-GAN Fine-Tuning of KazeVocoderMicroV4 (Glottal High-Freq Roll-off +
             Voiced Harmonic Comb Amplitude Sharpener + Unit-Normalized Noise) with
             High-Band Emphasized MRD + MPD + SCNet Phase Loss + Paradee Spectral Weight Decay (12 -> 3.5).
  - Loop 36: ONNX Export to ./work/loop22_31/onnx_final_v4.
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

WORK_DIR = Path(os.environ.get("KAZE_WORK_DIR", "."))
OUT_DIR = WORK_DIR / "loop22_31"
sys.path.insert(0, str(WORK_DIR))

from kazetts.acoustic_prosody import KazeProsodyAcousticModel
from kazetts.audio import HOP_LENGTH, N_FFT, N_MELS, SR, build_mel_basis, build_mel_pinv
from kazetts.g2p import VOCAB_SIZE
from kazetts.losses import (
    MultiResSTFTLoss,
    feature_matching_loss,
    hinge_discriminator_loss,
    hinge_generator_loss,
)
from kazetts.prosody import PROSODY_FEAT_DIM, compute_fujisaki_prior_np
from kazetts.prosody_losses import magnitude_aware_anti_wrapping_phase_loss
from kazetts.vocoder import SlimMultiPeriodDiscriminator, SlimMultiResolutionDiscriminator
from kazetts.vocoder_micro_v4 import KazeVocoderMicroV4
from gpgpu_train_loop13_micro_voc import DAC7ScaleMelLoss, read_wav_pcm16
from gpgpu_train_prosody_loops import (
    ProsodyAcousticDataset,
    collate_prosody,
    evaluate_val42,
    load_all_data,
)
from gpgpu_export_prosody_onnx import ProsodyDecoderONNX, ProsodyEncoderONNX


class MelPatchDiscriminator2D(nn.Module):
    """Lightweight 2D PatchGAN discriminator operating directly on [B, 1, 80, T] log-Mel."""

    def __init__(self, ch: int = 32):
        super().__init__()
        self.convs = nn.ModuleList([
            spectral_norm(nn.Conv2d(1, ch, kernel_size=(5, 5), stride=(2, 2), padding=(2, 2))),
            spectral_norm(nn.Conv2d(ch, ch * 2, kernel_size=(5, 5), stride=(2, 2), padding=(2, 2))),
            spectral_norm(nn.Conv2d(ch * 2, ch * 4, kernel_size=(3, 5), stride=(2, 2), padding=(1, 2))),
            spectral_norm(nn.Conv2d(ch * 4, ch * 4, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))),
        ])
        self.post = spectral_norm(nn.Conv2d(ch * 4, 1, kernel_size=(3, 3), padding=(1, 1)))

    def forward(self, mel: torch.Tensor):
        # mel: [B, 80, T]
        x = mel.unsqueeze(1)
        fmap = []
        for c in self.convs:
            x = F.leaky_relu(c(x), 0.2)
            fmap.append(x)
        out = self.post(x)
        fmap.append(out)
        return out, fmap


class HighBandResolutionDiscriminator(nn.Module):
    """Dedicated 4-12 kHz spectral discriminator to cure white-noise hiss & muffled top-end."""

    def __init__(self, n_fft: int = 1024, hop_length: int = 240, ch: int = 24):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.hi_start = int(n_fft * 3500 // SR)  # ~3.5 kHz .. 12 kHz
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.convs = nn.ModuleList([
            spectral_norm(nn.Conv2d(1, ch, (5, 5), stride=(2, 1), padding=(2, 2))),
            spectral_norm(nn.Conv2d(ch, ch * 2, (5, 5), stride=(2, 2), padding=(2, 2))),
            spectral_norm(nn.Conv2d(ch * 2, ch * 2, (3, 5), stride=(2, 2), padding=(1, 2))),
            spectral_norm(nn.Conv2d(ch * 2, ch * 2, (3, 3), stride=(1, 1), padding=(1, 1))),
        ])
        self.post = spectral_norm(nn.Conv2d(ch * 2, 1, (3, 3), padding=(1, 1)))

    def _hi_spec(self, y: torch.Tensor) -> torch.Tensor:
        stft = torch.stft(
            y.squeeze(1), n_fft=self.n_fft, hop_length=self.hop_length,
            win_length=self.n_fft, window=self.window, center=True, return_complex=True,
        )
        mag = torch.log(torch.abs(stft[:, self.hi_start :, :]) + 1e-5)
        return mag.unsqueeze(1)

    def forward(self, y_r: torch.Tensor, y_g: torch.Tensor):
        xr, xg = self._hi_spec(y_r), self._hi_spec(y_g)
        fr, fg = [], []
        for c in self.convs:
            xr = F.leaky_relu(c(xr), 0.1); fr.append(xr)
            xg = F.leaky_relu(c(xg), 0.1); fg.append(xg)
        or_ = self.post(xr); fr.append(or_)
        og_ = self.post(xg); fg.append(og_)
        return [torch.flatten(or_, 1, -1)], [torch.flatten(og_, 1, -1)], [fr], [fg]


def main():
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    print(f"=== KazeTTS v4 Anti-Electronic Natural Voice Upgrade (Loops 34-36) on {torch.cuda.get_device_name(device)} ===", flush=True)

    prepared, stats, _, _, _ = load_all_data()
    f0_mean, f0_std = float(stats["log_f0_mean"]), float(stats["log_f0_std"])
    fujisaki_v3 = json.loads((OUT_DIR / "fujisaki_params.json").read_text(encoding="utf-8"))
    for sp in ("train", "val"):
        for it in prepared[sp]:
            yp = compute_fujisaki_prior_np(it["pros_frame"], fujisaki_v3[it["subset"]], lead_frames=3)
            it["y_prior_raw"] = yp
            it["y_prior_norm"] = ((yp - f0_mean) / f0_std).astype(np.float32)

    ita_dir = WORK_DIR / "ita_data"
    wav_map = {}
    for l in (ita_dir / "metadata_train.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            wav_map[r["utt_id"]] = ita_dir / r["wav_rel"]
    for it in prepared["train"]:
        T = it["mel"].shape[1]
        wav = read_wav_pcm16(wav_map[it["utt_id"]])
        wav = np.pad(wav, (0, max(0, T * HOP_LENGTH - len(wav))))[: T * HOP_LENGTH]
        it["wav"] = wav.astype(np.float32)

    # Load Loop 32 Acoustic Model (best prosody + intonation)
    ac = KazeProsodyAcousticModel(
        vocab_size=VOCAB_SIZE,
        use_dense_prosody=True,
        use_pitch_first_adaln=True,
        use_fujisaki_prior=True,
        use_style_cond=True,
        use_f0_fir_smooth=True,
        use_dur_prosody=True,
        res_bound=0.90,
    ).to(device)
    ac.load_state_dict(torch.load(OUT_DIR / "acoustic_loop32_joint_micro_v3.pt", map_location=device, weights_only=True))

    # =========================================================================
    # LOOP 34: 2D Mel-Patch GAN + Flux/Sharpness Preservation on PostNet/Refine
    # Strictly FREEZE Encoder, Duration, AND F0/VUV Predictor (0% prosody/CER drift!)
    # =========================================================================
    print("\n=== LOOP 34: 2D Mel-Patch GAN + Temporal-Flux & Formant Sharpness on PostNet/Refine (600 steps) ===", flush=True)
    for name, p in ac.named_parameters():
        if name.startswith(("postnet", "mel_head", "dec_refine", "dec_out_norm", "adaln_refine")):
            p.requires_grad = True
        else:
            p.requires_grad = False

    mel_d = MelPatchDiscriminator2D(ch=32).to(device)
    opt_ac = torch.optim.AdamW([p for p in ac.parameters() if p.requires_grad], lr=2.5e-4, betas=(0.8, 0.99), weight_decay=0.01)
    opt_md = torch.optim.AdamW(mel_d.parameters(), lr=2.0e-4, betas=(0.8, 0.99))
    ema_ac = copy.deepcopy(ac).eval()

    ds = ProsodyAcousticDataset(prepared["train"], balance_domains=True)
    rng = np.random.default_rng(3434)
    t0 = time.time()
    for step in range(1, 601):
        idxs = rng.choice(len(ds), size=24, replace=True, p=np.array(ds.weights) / np.sum(ds.weights))
        batch_items = [ds[int(i)] for i in idxs]
        ph_ids, durs, ac_mask, pros, mels, f0s, vuvs, ens, y_priors, f_mask, style_ids, u_res = [
            x.to(device) for x in collate_prosody(batch_items, use_style_prior=True)
        ]
        ac.train(); mel_d.train()
        out = ac(
            ph_ids, pros, durations_gt=durs, y_prior_norm=y_priors,
            style_id=style_ids, u_res=u_res,
            f0_gt_norm=f0s, vuv_gt=vuvs, energy_gt_norm=ens,
            cond_noise_std=0.05, use_pred_pitch_prob=0.80, res_drop_prob=0.75,
        )
        mel_hat = out["mel_final"] * f_mask
        mel_gt_m = mels * f_mask

        # Train 2D Mel-Patch Discriminator
        opt_md.zero_grad(set_to_none=True)
        dr, _ = mel_d(mel_gt_m)
        dg, _ = mel_d(mel_hat.detach())
        loss_md = torch.mean(F.relu(1.0 - dr)) + torch.mean(F.relu(1.0 + dg))
        loss_md.backward()
        torch.nn.utils.clip_grad_norm_(mel_d.parameters(), 1.0)
        opt_md.step()

        # Train PostNet / Refine with Mel L1 + Flux Preservation + Freq-Std Preservation + PatchGAN + FM
        opt_ac.zero_grad(set_to_none=True)
        f_denom = (f_mask.sum() * N_MELS).clamp(min=1.0)
        l_l1 = ((mel_hat - mel_gt_m).abs()).sum() / f_denom

        # Temporal flux & frequency-axis sharpness matching (directly fixes -10.7% melFlux & 2-4kHz fStd!)
        dt_p = (mel_hat[:, :, 1:] - mel_hat[:, :, :-1]).abs()
        dt_g = (mel_gt_m[:, :, 1:] - mel_gt_m[:, :, :-1]).abs()
        m_t = f_mask[:, :, 1:] * f_mask[:, :, :-1]
        l_flux = ((dt_p - dt_g).abs() * m_t).sum() / (m_t.sum() * N_MELS).clamp(min=1.0)
        # Preserve overall temporal flux energy (anti-smoothing)
        flux_p_mean = (dt_p * m_t).sum() / (m_t.sum() * N_MELS).clamp(min=1.0)
        flux_g_mean = (dt_g * m_t).sum() / (m_t.sum() * N_MELS).clamp(min=1.0)
        l_flux_mag = (flux_p_mean - flux_g_mean).abs()

        df_p = mel_hat[:, 1:, :] - mel_hat[:, :-1, :]
        df_g = mel_gt_m[:, 1:, :] - mel_gt_m[:, :-1, :]
        l_fgrad = ((df_p - df_g).abs() * f_mask).sum() / (f_mask.sum() * (N_MELS - 1)).clamp(min=1.0)

        _, fm_r = mel_d(mel_gt_m)
        dg2, fm_g = mel_d(mel_hat)
        l_adv = -torch.mean(dg2)
        l_fm = sum(F.l1_loss(g, r.detach()) for r, g in zip(fm_r, fm_g)) / float(len(fm_r))

        loss_ac = 1.2 * l_l1 + 0.8 * l_flux + 1.5 * l_flux_mag + 0.6 * l_fgrad + 0.15 * l_adv + 1.2 * l_fm
        loss_ac.backward()
        torch.nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
        opt_ac.step()

        with torch.no_grad():
            for ep, p in zip(ema_ac.parameters(), ac.parameters()):
                ep.data.mul_(0.995).add_(p.data, alpha=0.005)

        if step % 200 == 0:
            print(f"  [Loop34-MelGAN {step:3d}/600 {time.time()-t0:4.1f}s] L1={l_l1.item():.3f} Flux={flux_p_mean.item():.3f}/{flux_g_mean.item():.3f} Adv={l_adv.item():.3f} D={loss_md.item():.3f}", flush=True)

    ac = copy.deepcopy(ema_ac).to(device)
    vm34 = evaluate_val42(ac, prepared["val"], stats, device, use_style_prior=True, vuv_thresh=0.38)
    print("  Loop 34 Val 42 (F0/VUV preserved!):", json.dumps(vm34), flush=True)

    # =========================================================================
    # LOOP 35: Joint-GAN Fine-Tune of KazeVocoderMicroV4 (Glottal Roll-off +
    #          Harmonic Comb Sharpener + High-Band MRD + Paradee Decay)
    # =========================================================================
    print("\n=== LOOP 35: Joint-GAN KazeVocoderMicroV4 (Glottal Roll-off + Comb Sharpener + HiBand MRD, 1600 steps) ===", flush=True)
    mel_pinv = torch.from_numpy(build_mel_pinv(build_mel_basis(), rcond=1e-4)).to(device)
    voc = KazeVocoderMicroV4(mel_pinv=mel_pinv, dim=112, n_layers=4, amp_rank=40, phase_rank=48, comb_rank=16).to(device)
    # Warm-start from non-reparameterized vocoder_micro_best.pt (exact matching RepDWConv1d branches!)
    miss, unexp = voc.load_from_micro_v3(str(WORK_DIR / "vocoder_micro_best.pt"), map_location=device)
    print(f"  Warm-started KazeVocoderMicroV4 (new params: {len(miss)}, unexpected: {len(unexp)})", flush=True)

    ema_ac = copy.deepcopy(ac).eval()
    ema_voc = copy.deepcopy(voc).eval()

    mpd = SlimMultiPeriodDiscriminator().to(device)
    mrd = SlimMultiResolutionDiscriminator().to(device)
    hbd = HighBandResolutionDiscriminator().to(device)
    mrstft = MultiResSTFTLoss().to(device)
    dac7 = DAC7ScaleMelLoss(SR).to(device)

    mel_mean_t = torch.tensor(stats["mel_mean"], device=device).view(1, N_MELS, 1)
    mel_std_t = torch.tensor(stats["mel_std"], device=device).view(1, N_MELS, 1)
    win = torch.hann_window(N_FFT, device=device)

    opt_g = torch.optim.AdamW([
        {"params": [p for p in ac.parameters() if p.requires_grad], "lr": 3.0e-5, "weight_decay": 0.01},
        {"params": voc.parameters(), "lr": 2.5e-4, "weight_decay": 0.01},
    ], betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(
        list(mpd.parameters()) + list(mrd.parameters()) + list(hbd.parameters()),
        lr=2.0e-4, betas=(0.8, 0.99),
    )

    steps = 1600
    seg_f = 48
    t0 = time.time()
    for step in range(1, steps + 1):
        idxs = rng.choice(len(ds), size=16, replace=True, p=np.array(ds.weights) / np.sum(ds.weights))
        batch_items = [ds[int(i)] for i in idxs]
        ph_ids, durs, ac_mask, pros, mels, f0s, vuvs, ens, y_priors, f_mask, style_ids, u_res = [
            x.to(device) for x in collate_prosody(batch_items, use_style_prior=True)
        ]
        B = ph_ids.size(0)
        ac.train(); voc.train(); mpd.train(); mrd.train(); hbd.train()

        out = ac(
            ph_ids, pros, durations_gt=durs, y_prior_norm=y_priors,
            style_id=style_ids, u_res=u_res,
            f0_gt_norm=f0s, vuv_gt=vuvs, energy_gt_norm=ens,
            cond_noise_std=0.05, use_pred_pitch_prob=0.80, res_drop_prob=0.75,
        )
        # Mix 75% Acoustic Mel + 25% GT Mel so vocoder stays ultra-clean on sharp harmonics
        pred_log_mel = out["mel_final"] * mel_std_t + mel_mean_t
        gt_log_mel = mels * mel_std_t + mel_mean_t
        use_gt_mel = (step % 4 == 0)
        mel_src = gt_log_mel if use_gt_mel else pred_log_mel

        pred_f0_hz = torch.exp((out["log_f0_pred"].detach() * f0_std + f0_mean).clamp(3.6, 6.4)) * (out["vuv_prob"].detach() > 0.38).float()
        use_pred_f0 = (step > 400) and (step % 2 == 0)

        mel_s = torch.zeros((B, N_MELS, seg_f), device=device)
        f0_s = torch.zeros((B, 1, seg_f), device=device)
        vuv_s = torch.zeros((B, 1, seg_f), device=device)
        wav_s = torch.zeros((B, seg_f * HOP_LENGTH), device=device)
        for b, it in enumerate(batch_items):
            tl = it["mel"].shape[1]
            wav_b = torch.from_numpy(it["wav"]).to(device)
            f0_gt_b = torch.from_numpy(it["f0_hz"]).to(device).view(1, tl)
            if tl > seg_f:
                st = int(rng.integers(0, tl - seg_f))
                mel_s[b] = mel_src[b, :, st : st + seg_f]
                f0_s[b] = pred_f0_hz[b, :, st : st + seg_f] if use_pred_f0 else f0_gt_b[:, st : st + seg_f]
                vuv_s[b] = vuvs[b, :, st : st + seg_f]
                wav_s[b] = wav_b[st * HOP_LENGTH : (st + seg_f) * HOP_LENGTH]
            else:
                mel_s[b, :, :tl] = mel_src[b, :, :tl]
                f0_s[b, :, :tl] = pred_f0_hz[b, :, :tl] if use_pred_f0 else f0_gt_b[:, :tl]
                vuv_s[b, :, :tl] = vuvs[b, :, :tl]
                wav_s[b, : tl * HOP_LENGTH] = wav_b[: tl * HOP_LENGTH]

        n_re = torch.randn((B, 513, seg_f), device=device)
        n_im = torch.randn((B, 513, seg_f), device=device)
        wav_hat, s_re, s_im = voc.synthesize_torch(mel_s, f0_s, vuv_s, n_re, n_im)

        d_val = 0.0
        if step > 200:
            opt_d.zero_grad(set_to_none=True)
            y_r, y_g = wav_s.unsqueeze(1), wav_hat.detach().unsqueeze(1)
            mpd_r, mpd_g, _, _ = mpd(y_r, y_g)
            mrd_r, mrd_g, _, _ = mrd(y_r, y_g)
            hbd_r, hbd_g, _, _ = hbd(y_r, y_g)
            loss_d = (
                hinge_discriminator_loss(mpd_r, mpd_g)
                + hinge_discriminator_loss(mrd_r, mrd_g)
                + 1.2 * hinge_discriminator_loss(hbd_r, hbd_g)
            )
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(list(mpd.parameters()) + list(mrd.parameters()) + list(hbd.parameters()), 1.0)
            opt_d.step()
            d_val = float(loss_d.item())

        opt_g.zero_grad(set_to_none=True)
        stft_gt = torch.stft(wav_s, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT, window=win, center=True, return_complex=True)[..., :seg_f]
        l_mr = mrstft(wav_hat, wav_s)
        l_dac = dac7(wav_hat, wav_s)
        l_ph = magnitude_aware_anti_wrapping_phase_loss(stft_gt.real, stft_gt.imag, s_re, s_im, vuv_s)

        # Acoustic Mel anchor
        f_denom = (f_mask.sum() * N_MELS).clamp(min=1.0)
        l_ac_mel = ((out["mel_final"] - mels).abs() * f_mask).sum() / f_denom

        # Paradee-style aggressive spectral weight decay (1.0 -> 0.30) so Discriminators kill buzz!
        spec_scale = 1.0 if step <= 350 else max(0.30, 1.0 - 0.70 * (step - 350) / max(steps - 350, 1))
        loss_g = (12.0 * l_mr + 16.0 * l_dac) * spec_scale + 7.5 * l_ph + 4.0 * l_ac_mel

        if step > 200:
            y_r, y_g = wav_s.unsqueeze(1), wav_hat.unsqueeze(1)
            _, mpd_g, fm_pr, fm_pg = mpd(y_r, y_g)
            _, mrd_g, fm_rr, fm_rg = mrd(y_r, y_g)
            _, hbd_g, fm_hr, fm_hg = hbd(y_r, y_g)
            loss_g = (
                loss_g
                + 2.5 * (hinge_generator_loss(mpd_g) + hinge_generator_loss(mrd_g) + 1.2 * hinge_generator_loss(hbd_g))
                + 6.0 * (feature_matching_loss(fm_pr, fm_pg) + feature_matching_loss(fm_rr, fm_rg) + 1.2 * feature_matching_loss(fm_hr, fm_hg))
            )

        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(list(ac.parameters()) + list(voc.parameters()), 1.0)
        opt_g.step()

        with torch.no_grad():
            for ep, p in zip(ema_ac.parameters(), ac.parameters()):
                ep.data.mul_(0.996).add_(p.data, alpha=0.004)
            for ep, p in zip(ema_voc.parameters(), voc.parameters()):
                ep.data.mul_(0.996).add_(p.data, alpha=0.004)

        if step % 400 == 0 or step == steps:
            print(f"  [Loop35-MicroV4 {step:4d}/{steps} {time.time()-t0:5.1f}s] MR={l_mr.item():.3f} DAC7={l_dac.item():.3f} Ph={l_ph.item():.3f} D={d_val:.3f} sc={spec_scale:.2f}", flush=True)

    ema_voc.reparameterize()
    torch.save(ema_ac.state_dict(), OUT_DIR / "acoustic_loop35_v4.pt")
    torch.save(ema_voc.state_dict(), OUT_DIR / "vocoder_loop35_micro_v4.pt")

    vm35 = evaluate_val42(ema_ac, prepared["val"], stats, device, use_style_prior=True, vuv_thresh=0.38)
    print("  Loop 35 Val 42:", json.dumps(vm35), flush=True)

    # =========================================================================
    # LOOP 36: ONNX Export to onnx_final_v4
    # =========================================================================
    print("\n=== LOOP 36: Exporting KazeTTS v4 ONNX ===", flush=True)
    export_dir = OUT_DIR / "onnx_final_v4"
    export_dir.mkdir(parents=True, exist_ok=True)
    runtime_cfg = {
        "log_f0_mean": f0_mean,
        "log_f0_std": f0_std,
        "fujisaki_params": fujisaki_v3,
        "vuv_thresh": 0.38,
        "default_style_id": 1,
    }
    (export_dir / "prosody_runtime_config.json").write_text(json.dumps(runtime_cfg, indent=2), encoding="utf-8")

    ac_cpu = copy.deepcopy(ema_ac).cpu().eval()
    voc_cpu = copy.deepcopy(ema_voc).cpu().eval()
    enc = ProsodyEncoderONNX(ac_cpu).eval()
    dec = ProsodyDecoderONNX(ac_cpu, stats, vuv_thresh=0.38).eval()

    enc_p = export_dir / "acoustic_enc_fp32.onnx"
    dec_p = export_dir / "acoustic_dec_fp32.onnx"
    voc_p = export_dir / "vocoder_micro_fp32.onnx"

    torch.onnx.export(
        enc,
        (torch.randint(1, VOCAB_SIZE, (1, 32), dtype=torch.long), torch.randn(1, PROSODY_FEAT_DIM, 32), torch.ones(1, dtype=torch.long)),
        str(enc_p),
        input_names=["phoneme_ids", "pros_feat", "style_id"],
        output_names=["h_enc", "log_dur"],
        dynamic_axes={"phoneme_ids": {1: "T_p"}, "pros_feat": {2: "T_p"}, "h_enc": {2: "T_p"}, "log_dur": {1: "T_p"}},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    torch.onnx.export(
        dec,
        (torch.randn(1, 128, 100), torch.randn(1, PROSODY_FEAT_DIM, 100), torch.rand(1, 1, 100), torch.rand(1, 1, 100), torch.randn(1, 1, 100), torch.ones(1, dtype=torch.long)),
        str(dec_p),
        input_names=["h_exp", "pros_exp", "rel_pos", "log_dur_exp", "y_prior_norm", "style_id"],
        output_names=["log_mel", "f0_hz", "vuv"],
        dynamic_axes={k: {2: "T"} for k in ("h_exp", "pros_exp", "rel_pos", "log_dur_exp", "y_prior_norm", "log_mel", "f0_hz", "vuv")},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    dummy_v = (torch.randn(1, 80, 100), torch.full((1, 1, 100), 200.0), torch.ones(1, 1, 100), torch.randn(1, 513, 100), torch.randn(1, 513, 100))
    dyn_v = {k: {2: "T"} for k in ("log_mel", "f0", "vuv", "noise_re", "noise_im", "spec_re", "spec_im")}
    torch.onnx.export(
        voc_cpu, dummy_v, str(voc_p),
        input_names=["log_mel", "f0", "vuv", "noise_re", "noise_im"],
        output_names=["spec_re", "spec_im"],
        dynamic_axes=dyn_v, opset_version=17, do_constant_folding=True, dynamo=False,
    )
    se, sd, sv = enc_p.stat().st_size / 1048576, dec_p.stat().st_size / 1048576, voc_p.stat().st_size / 1048576
    print(f"Exported ONNX v4: enc={se:.3f}MB, dec={sd:.3f}MB, voc={sv:.3f}MB, TOTAL={se+sd+sv:.3f}MB", flush=True)


if __name__ == "__main__":
    main()
