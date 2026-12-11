import os
"""Loop 18 Master Pipeline: HuBERT-CTC Millisecond Alignment + Acoustic Convergence + Joint E2E GAN (MPD+MRD+DAC7) for FreeV (0.662M) & KazeVocoderMicro (0.348M)."""
from __future__ import annotations

import copy
import json
import sys
import time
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
from kazetts.vocoder import (
    LiteSFFreeVVocoder,
    SlimMultiPeriodDiscriminator,
    SlimMultiResolutionDiscriminator,
)
from kazetts.vocoder_micro import KazeVocoderMicro
from kazetts.losses import (
    MultiResSTFTLoss,
    feature_matching_loss,
    hinge_discriminator_loss,
    hinge_generator_loss,
    vuv_weighted_anti_wrapping_phase_loss,
)
from gpgpu_train_loop11 import (
    PROSODY_IDS,
    PackedAcousticDataset,
    collate_packed,
    compute_acoustic_loss_fixed,
    eval_autonomous_val,
)
from gpgpu_train_loop13_micro_voc import DAC7ScaleMelLoss, read_wav_pcm16, write_wav_pcm16
from gpgpu_train_loop15_16_joint_gan import JointE2EDataset, collate_joint


def run_joint_gan(
    ac_init_path: Path,
    voc: nn.Module,
    joint_train: list[dict],
    stats: dict,
    device: torch.device,
    steps: int = 1500,
    tag: str = "freev",
):
    mel_mean_t = torch.tensor(stats["mel_mean"], device=device).view(1, N_MELS, 1)
    mel_std_t = torch.tensor(stats["mel_std"], device=device).view(1, N_MELS, 1)
    win = torch.hann_window(N_FFT, device=device)

    ac = NanoConvAcousticModel(vocab_size=VOCAB_SIZE, dropout=0.20).to(device)
    ac.load_state_dict(torch.load(ac_init_path, map_location=device))
    for p in ac.dur_pred.parameters():
        p.requires_grad = False

    ema_ac = copy.deepcopy(ac).eval()
    ema_voc = copy.deepcopy(voc).eval()

    mpd = SlimMultiPeriodDiscriminator().to(device)
    mrd = SlimMultiResolutionDiscriminator().to(device)
    mrstft = MultiResSTFTLoss().to(device)
    dac7 = DAC7ScaleMelLoss(SR).to(device)

    opt_g = torch.optim.AdamW([
        {"params": [p for p in ac.parameters() if p.requires_grad], "lr": 3e-5, "weight_decay": 0.025},
        {"params": voc.parameters(), "lr": 2.0e-4, "weight_decay": 0.01},
    ], betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(list(mpd.parameters()) + list(mrd.parameters()), lr=2.0e-4, betas=(0.8, 0.99))

    ds = JointE2EDataset(joint_train)
    loader = DataLoader(ds, batch_size=16, sampler=WeightedRandomSampler(ds.weights, len(ds), replacement=True), collate_fn=collate_joint, drop_last=True)

    seg_f = 48
    t0 = time.time()
    step = 0
    while step < steps:
        for batch in loader:
            if step >= steps:
                break
            step += 1
            ph_ids, durs, ac_mask, mels, f0s_norm, f0s_hz, vuvs, ens, f_mask, wavs, t_lens = [x.to(device) for x in batch]
            B = ph_ids.size(0)
            ac.train(); voc.train(); mpd.train(); mrd.train()

            if step % 2 == 0:
                out = ac(ph_ids, durations_gt=durs, f0_gt_norm=None, vuv_gt=None, energy_gt_norm=None)
            else:
                out = ac(ph_ids, durations_gt=durs, f0_gt_norm=f0s_norm, vuv_gt=vuvs, energy_gt_norm=ens, cond_noise_std=0.15)
            pred_log_mel = out["mel_final"] * mel_std_t + mel_mean_t

            mel_s = torch.zeros((B, N_MELS, seg_f), device=device)
            f0_s = torch.zeros((B, 1, seg_f), device=device)
            vuv_s = torch.zeros((B, 1, seg_f), device=device)
            wav_s = torch.zeros((B, seg_f * HOP_LENGTH), device=device)
            for b in range(B):
                tl = int(t_lens[b].item())
                if tl > seg_f:
                    st = int(torch.randint(0, tl - seg_f, (1,)).item())
                    mel_s[b] = pred_log_mel[b, :, st : st + seg_f]
                    f0_s[b] = f0s_hz[b, :, st : st + seg_f]
                    vuv_s[b] = vuvs[b, :, st : st + seg_f]
                    wav_s[b] = wavs[b, st * HOP_LENGTH : (st + seg_f) * HOP_LENGTH]
                else:
                    mel_s[b, :, :tl] = pred_log_mel[b, :, :tl]
                    f0_s[b, :, :tl] = f0s_hz[b, :, :tl]
                    vuv_s[b, :, :tl] = vuvs[b, :, :tl]
                    wav_s[b, : tl * HOP_LENGTH] = wavs[b, : tl * HOP_LENGTH]

            n_re = torch.randn((B, 513, seg_f), device=device)
            n_im = torch.randn((B, 513, seg_f), device=device)
            wav_hat, s_re, s_im = voc.synthesize_torch(mel_s, f0_s, vuv_s, n_re, n_im)

            d_val = 0.0
            if step > 150:
                opt_d.zero_grad(set_to_none=True)
                y_r, y_g = wav_s.unsqueeze(1), wav_hat.detach().unsqueeze(1)
                mpd_r, mpd_g, _, _ = mpd(y_r, y_g)
                mrd_r, mrd_g, _, _ = mrd(y_r, y_g)
                loss_d = hinge_discriminator_loss(mpd_r, mpd_g) + hinge_discriminator_loss(mrd_r, mrd_g)
                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(list(mpd.parameters()) + list(mrd.parameters()), 1.0)
                opt_d.step()
                d_val = float(loss_d.item())

            opt_g.zero_grad(set_to_none=True)
            stft_gt = torch.stft(wav_s, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT, window=win, center=True, return_complex=True)[..., :seg_f]
            l_mr = mrstft(wav_hat, wav_s)
            l_dac = dac7(wav_hat, wav_s)
            l_ph = vuv_weighted_anti_wrapping_phase_loss(stft_gt.real, stft_gt.imag, s_re, s_im, vuv_s)

            f_denom = (f_mask.sum() * N_MELS).clamp(min=1.0)
            l_ac_mel = ((out["mel_final"] - mels).abs() * f_mask).sum() / f_denom
            l_ac_f0 = ((out["log_f0_pred"] - f0s_norm).abs() * f_mask * vuvs).sum() / (f_mask * vuvs).sum().clamp(min=1.0)
            l_ac_vuv = (F.binary_cross_entropy_with_logits(out["vuv_logit"], vuvs, reduction="none") * f_mask).sum() / f_mask.sum().clamp(min=1.0)

            loss_g = 12.0 * l_mr + 18.0 * l_dac + 6.0 * l_ph + 8.0 * l_ac_mel + 2.0 * l_ac_f0 + 1.0 * l_ac_vuv
            if step > 150:
                y_r, y_g = wav_s.unsqueeze(1), wav_hat.unsqueeze(1)
                _, mpd_g, fm_pr, fm_pg = mpd(y_r, y_g)
                _, mrd_g, fm_rr, fm_rg = mrd(y_r, y_g)
                loss_g = loss_g + 2.0 * (hinge_generator_loss(mpd_g) + hinge_generator_loss(mrd_g)) + 5.0 * (feature_matching_loss(fm_pr, fm_pg) + feature_matching_loss(fm_rr, fm_rg))

            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(list(ac.parameters()) + list(voc.parameters()), 1.0)
            opt_g.step()

            with torch.no_grad():
                for ep, p in zip(ema_ac.parameters(), ac.parameters()):
                    ep.data.mul_(0.998).add_(p.data, alpha=0.002)
                for ep, p in zip(ema_voc.parameters(), voc.parameters()):
                    ep.data.mul_(0.998).add_(p.data, alpha=0.002)

            if step % 500 == 0 or step == steps:
                print(f"  [JointGAN-{tag} {step:4d}/{steps} {time.time()-t0:.1f}s] MR={l_mr.item():.3f} DAC7={l_dac.item():.3f} AcMel={l_ac_mel.item():.3f} D={d_val:.3f}", flush=True)

    return ema_ac.eval(), ema_voc.eval()


def main():
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== LOOP 18 MASTER (HuBERT-CTC Alignment + Acoustic + Joint GAN) on {torch.cuda.get_device_name(0)} ===", flush=True)

    pack = torch.load(WORK_DIR / "kaze_feat_pack.pt", map_location="cpu", weights_only=False)
    stats = pack["stats"]
    ctc_durs = json.loads((WORK_DIR / "ctc_alignments_424.json").read_text(encoding="utf-8"))
    ita_dir = WORK_DIR / "ita_data"

    mel_mean = np.array(stats["mel_mean"], dtype=np.float32)[:, None]
    mel_std = np.array(stats["mel_std"], dtype=np.float32)[:, None]
    f0_mean, f0_std = float(stats["log_f0_mean"]), float(stats["log_f0_std"])
    en_mean, en_std = float(stats["energy_mean"]), float(stats["energy_std"])

    wav_map = {}
    for sp in ("train", "val"):
        for l in (ita_dir / f"metadata_{sp}.jsonl").read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                wav_map[r["utt_id"]] = ita_dir / r["wav_rel"]

    prepared = {"train": [], "val": []}
    joint_train = []
    for sp in ("train", "val"):
        for r in pack[sp]:
            uid = r["utt_id"]
            ph_all = r["phoneme_ids"].astype(np.int64)
            dur = np.array(ctc_durs[uid], dtype=np.int64)
            mel_norm = ((r["log_mel"].astype(np.float32) - mel_mean) / mel_std).astype(np.float32)
            T = mel_norm.shape[1]
            assert int(dur.sum()) == T, f"{uid}: {dur.sum()} != {T}"
            ac_mask = np.array([0.0 if int(p) in PROSODY_IDS else 1.0 for p in ph_all], dtype=np.float32)
            item = {
                "utt_id": uid,
                "subset": r["subset"],
                "ph_ids": ph_all,
                "dur": dur,
                "ac_mask": ac_mask,
                "mel": mel_norm,
                "f0_norm": ((r["log_f0"].astype(np.float32) - f0_mean) / f0_std).astype(np.float32),
                "vuv": r["vuv"].astype(np.float32),
                "en_norm": ((r["energy"].astype(np.float32) - en_mean) / en_std).astype(np.float32),
                "repa": r["repa"],
            }
            prepared[sp].append(item)
            if sp == "train":
                wav = read_wav_pcm16(wav_map[uid])
                wav = np.pad(wav, (0, max(0, T * HOP_LENGTH - len(wav))))[: T * HOP_LENGTH]
                joint_train.append({
                    "utt_id": uid,
                    "subset": r["subset"],
                    "ph_ids": ph_all,
                    "dur": dur,
                    "ac_mask": ac_mask,
                    "mel_norm": mel_norm,
                    "f0_norm": item["f0_norm"],
                    "f0_hz": r["f0"].astype(np.float32)[:T],
                    "vuv": item["vuv"],
                    "en_norm": item["en_norm"],
                    "wav": wav,
                })

    # STEP 1: Train NanoConvAcousticModel with CTC millisecond alignment (2200 steps, strong reg + SS)
    print("\n=== STEP 1: Training NanoConvAcousticModel on HuBERT-CTC Alignments (2200 steps) ===", flush=True)
    model = NanoConvAcousticModel(vocab_size=VOCAB_SIZE, dropout=0.20).to(device)
    ema_model = copy.deepcopy(model).eval()
    ds_tr = PackedAcousticDataset(prepared["train"])
    ds_va = PackedAcousticDataset(prepared["val"])
    tr_loader = DataLoader(ds_tr, batch_size=32, sampler=WeightedRandomSampler(ds_tr.weights, len(ds_tr), replacement=True), collate_fn=collate_packed, drop_last=True)
    va_loader = DataLoader(ds_va, batch_size=32, shuffle=False, collate_fn=collate_packed)

    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, betas=(0.9, 0.98), weight_decay=0.03)
    steps_ac = 2200
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.0e-3, total_steps=steps_ac, pct_start=0.10)
    best_val = 999.0
    ac_best_p = WORK_DIR / "acoustic_ctc_loop18_best.pt"
    t0 = time.time()
    step = 0
    rng = np.random.default_rng(777)

    while step < steps_ac:
        for batch in tr_loader:
            if step >= steps_ac:
                break
            step += 1
            ph_ids, durs, ac_mask, mels, f0s, vuvs, ens, frame_mask, _, _ = [x.to(device) for x in batch]
            model.train()
            ss_prob = 0.0 if step < 700 else min(0.55, 0.55 * (step - 700) / max(1, steps_ac - 700))
            if rng.random() < ss_prob:
                out = model(ph_ids, durations_gt=durs, f0_gt_norm=None, vuv_gt=None, energy_gt_norm=None)
            else:
                out = model(ph_ids, durations_gt=durs, f0_gt_norm=f0s, vuv_gt=vuvs, energy_gt_norm=ens, cond_noise_std=0.22, cond_drop_prob=0.08)
            loss, m = compute_acoustic_loss_fixed(out, mels, durs, f0s, vuvs, ens, frame_mask, ac_mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for ep, p in zip(ema_model.parameters(), model.parameters()):
                    ep.data.mul_(0.998).add_(p.data, alpha=0.002)

            if step % 400 == 0 or step == steps_ac:
                ema_model.eval()
                vm_mel, vm_dur, vm_f0, vm_vuv = [], [], [], []
                with torch.no_grad():
                    for vb in va_loader:
                        v_ph, v_d, v_am, v_m, v_f, v_v, v_e, v_fm, _, _ = [x.to(device) for x in vb]
                        vo = ema_model(v_ph, durations_gt=v_d, f0_gt_norm=None, vuv_gt=None, energy_gt_norm=None)
                        _, vm = compute_acoustic_loss_fixed(vo, v_m, v_d, v_f, v_v, v_e, v_fm, v_am)
                        vm_mel.append(vm["mel_f"]); vm_dur.append(vm["dur"]); vm_f0.append(vm["f0"]); vm_vuv.append(vm["vuv"])
                vscore = float(np.mean(vm_mel) + 0.5 * np.mean(vm_dur) + 0.5 * np.mean(vm_f0))
                if vscore < best_val:
                    best_val = vscore
                    torch.save(ema_model.state_dict(), ac_best_p)
                auto_m = eval_autonomous_val(ema_model, prepared["val"], device, is_utau=False)
                print(
                    f"  [CTC-Ac {step:4d}/{steps_ac} {time.time()-t0:.1f}s] TrMel={m['mel_f']:.3f} Dur={m['dur']:.3f} | "
                    f"Val Mel={np.mean(vm_mel):.3f} Dur={np.mean(vm_dur):.3f} F0={np.mean(vm_f0):.3f} VUV={np.mean(vm_vuv):.3f} | "
                    f"AutoLenErr={auto_m['len_err_pct']:.1f}% VUV={auto_m['pred_vuv_ratio']:.2f}",
                    flush=True,
                )

    # STEP 2: Joint E2E GAN Fine-tuning with FreeV (0.662M)
    print("\n=== STEP 2: Joint E2E GAN Fine-tuning (CTC-Acoustic + LiteSF-FreeV 0.662M, 1500 steps) ===", flush=True)
    mel_pinv = torch.from_numpy(build_mel_pinv(build_mel_basis(), rcond=1e-4)).to(device)
    voc_f = LiteSFFreeVVocoder(mel_pinv=mel_pinv).to(device)
    voc_f.load_state_dict(torch.load(WORK_DIR / "vocoder_gta_best.pt", map_location=device))
    ac_jf, voc_jf = run_joint_gan(ac_best_p, voc_f, joint_train, stats, device, steps=1500, tag="FreeV")
    torch.save(ac_jf.state_dict(), WORK_DIR / "acoustic_loop18_joint_freev.pt")
    torch.save(voc_jf.state_dict(), WORK_DIR / "vocoder_loop18_joint_freev.pt")

    # STEP 3: Joint E2E GAN Fine-tuning with KazeVocoderMicro (0.348M)
    print("\n=== STEP 3: Joint E2E GAN Fine-tuning (CTC-Acoustic + KazeVocoderMicro 0.348M, 1200 steps) ===", flush=True)
    voc_m = KazeVocoderMicro(mel_pinv=mel_pinv, dim=112, n_layers=4, amp_rank=40, phase_rank=48).to(device)
    voc_m.load_state_dict(torch.load(WORK_DIR / "vocoder_micro_best.pt", map_location=device))
    ac_jm, voc_jm = run_joint_gan(ac_best_p, voc_m, joint_train, stats, device, steps=1200, tag="Micro")
    voc_jm.reparameterize()
    torch.save(ac_jm.state_dict(), WORK_DIR / "acoustic_loop18_joint_micro.pt")
    torch.save(voc_jm.state_dict(), WORK_DIR / "vocoder_loop18_joint_micro.pt")

    # STEP 4: Synthesize Held-out 42 E2E wavs for 3 configurations
    mel_mean_t = torch.tensor(stats["mel_mean"], device=device).view(1, N_MELS, 1)
    mel_std_t = torch.tensor(stats["mel_std"], device=device).view(1, N_MELS, 1)
    ac_only = NanoConvAcousticModel(vocab_size=VOCAB_SIZE, dropout=0.20).to(device).eval()
    ac_only.load_state_dict(torch.load(ac_best_p, map_location=device))
    voc_base = LiteSFFreeVVocoder(mel_pinv=mel_pinv).to(device).eval()
    voc_base.load_state_dict(torch.load(WORK_DIR / "vocoder_best.pt", map_location=device))

    zip_p = WORK_DIR / "loop18_out.zip"
    with zipfile.ZipFile(zip_p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for tag, am, vm in [
            ("loop18_ctc_ac_basevoc", ac_only, voc_base),
            ("loop18_ctc_joint_gan_freev", ac_jf, voc_jf),
            ("loop18_ctc_joint_gan_micro", ac_jm, voc_jm),
        ]:
            wdir = WORK_DIR / "eval_wavs" / tag
            wdir.mkdir(parents=True, exist_ok=True)
            with torch.no_grad():
                for it in prepared["val"]:
                    ph = torch.from_numpy(it["ph_ids"]).unsqueeze(0).to(device)
                    out = am(ph)
                    log_mel = out["mel_final"] * mel_std_t + mel_mean_t
                    vuv_bin = (out["vuv_prob"] > 0.5).float()
                    f0_hz = torch.exp(out["log_f0_pred"] * f0_std + f0_mean) * vuv_bin
                    wav, _, _ = vm.synthesize_torch(log_mel, f0_hz, vuv_bin)
                    wp = wdir / f"{it['utt_id']}.wav"
                    write_wav_pcm16(wp, wav.squeeze(0).cpu().numpy(), SR)
                    zf.write(wp, f"eval_wavs/{tag}/{it['utt_id']}.wav")
            print(f"  Synthesized 42 wavs for {tag}", flush=True)
        for ck in (
            "acoustic_ctc_loop18_best.pt",
            "acoustic_loop18_joint_freev.pt",
            "vocoder_loop18_joint_freev.pt",
            "acoustic_loop18_joint_micro.pt",
            "vocoder_loop18_joint_micro.pt",
        ):
            zf.write(WORK_DIR / ck, f"checkpoints/{ck}")
    print(f"ALL DONE Loop 18! Packed {zip_p} ({zip_p.stat().st_size/(1024**2):.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
