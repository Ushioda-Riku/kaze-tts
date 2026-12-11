import os
"""Loop 19: Train NanoConv-CFM-1M (OT-CFM Flow Matching + Style Embedding + Utterance Duration Loss) on remote-gpu."""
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

from kazetts.audio import HOP_LENGTH, N_MELS, SR, build_mel_basis, build_mel_pinv
from kazetts.g2p import VOCAB_SIZE
from kazetts.acoustic_cfm import NanoConvCFMModel
from kazetts.vocoder import LiteSFFreeVVocoder
from kazetts.vocoder_micro import KazeVocoderMicro
from gpgpu_train_loop11 import PROSODY_IDS, PackedAcousticDataset, collate_packed
from gpgpu_train_loop13_micro_voc import write_wav_pcm16


def main():
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== LOOP 19: NanoConv-CFM-1M Training on {torch.cuda.get_device_name(0)} ===", flush=True)

    pack = torch.load(WORK_DIR / "kaze_feat_pack.pt", map_location="cpu", weights_only=False)
    stats = pack["stats"]
    ctc_durs = json.loads((WORK_DIR / "ctc_alignments_424.json").read_text(encoding="utf-8"))

    mel_mean = np.array(stats["mel_mean"], dtype=np.float32)[:, None]
    mel_std = np.array(stats["mel_std"], dtype=np.float32)[:, None]
    f0_mean, f0_std = float(stats["log_f0_mean"]), float(stats["log_f0_std"])
    en_mean, en_std = float(stats["energy_mean"]), float(stats["energy_std"])

    prepared = {"train": [], "val": []}
    for sp in ("train", "val"):
        for r in pack[sp]:
            uid = r["utt_id"]
            ph_all = r["phoneme_ids"].astype(np.int64)
            dur = np.array(ctc_durs[uid], dtype=np.int64)
            mel_norm = ((r["log_mel"].astype(np.float32) - mel_mean) / mel_std).astype(np.float32)
            ac_mask = np.array([0.0 if int(p) in PROSODY_IDS else 1.0 for p in ph_all], dtype=np.float32)
            prepared[sp].append({
                "utt_id": uid,
                "subset": r["subset"],
                "style_id": 1 if r["subset"] == "emotion" else 0,
                "ph_ids": ph_all,
                "dur": dur,
                "ac_mask": ac_mask,
                "mel": mel_norm,
                "f0_norm": ((r["log_f0"].astype(np.float32) - f0_mean) / f0_std).astype(np.float32),
                "vuv": r["vuv"].astype(np.float32),
                "en_norm": ((r["energy"].astype(np.float32) - en_mean) / en_std).astype(np.float32),
                "repa": r["repa"],
            })

    def collate_cfm(batch):
        ph_ids, durs, ac_mask, mels, f0s, vuvs, ens, frame_mask, repas, repa_lens = collate_packed(batch)
        styles = torch.tensor([x["style_id"] for x in batch], dtype=torch.long)
        return ph_ids, styles, durs, ac_mask, mels, f0s, vuvs, ens, frame_mask

    ds_tr = PackedAcousticDataset(prepared["train"])
    ds_va = PackedAcousticDataset(prepared["val"])
    tr_loader = DataLoader(ds_tr, batch_size=32, sampler=WeightedRandomSampler(ds_tr.weights, len(ds_tr), replacement=True), collate_fn=collate_cfm, drop_last=True)
    va_loader = DataLoader(ds_va, batch_size=32, shuffle=False, collate_fn=collate_cfm)

    model = NanoConvCFMModel(vocab_size=VOCAB_SIZE, dropout=0.20).to(device)
    ema_model = copy.deepcopy(model).eval()
    print(f"NanoConvCFMModel params: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, betas=(0.9, 0.98), weight_decay=0.025)
    steps = 4500
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.0e-3, total_steps=steps, pct_start=0.08)

    best_val = 999.0
    out_pt = WORK_DIR / "acoustic_cfm_loop19_best.pt"
    t0 = time.time()
    step = 0
    rng = np.random.default_rng(2026)
    noise_sigma = 0.667

    while step < steps:
        for batch in tr_loader:
            if step >= steps:
                break
            step += 1
            ph_ids, styles, durs, ac_mask, mels, f0s, vuvs, ens, frame_mask = [x.to(device) for x in batch]
            B = ph_ids.size(0)
            model.train()

            # Scheduled Sampling on F0/VUV/Energy after step 1500
            ss_prob = 0.0 if step < 1500 else min(0.50, 0.50 * (step - 1500) / max(1, steps - 1500))
            if rng.random() < ss_prob:
                ad = model.encode_and_adapt(ph_ids, style_ids=styles, durations_gt=durs, f0_gt_norm=None, vuv_gt=None, energy_gt_norm=None)
            else:
                ad = model.encode_and_adapt(ph_ids, style_ids=styles, durations_gt=durs, f0_gt_norm=f0s, vuv_gt=vuvs, energy_gt_norm=ens, cond_noise_std=0.20)

            mu = ad["mu_mel"]
            h_cond = ad["h_cond"]
            f_denom = (frame_mask.sum() * N_MELS).clamp(min=1.0)

            # Prior loss
            l_prior = ((mu - mels).abs() * frame_mask).sum() / f_denom

            # OT-CFM Flow Matching around prior mu (Grad-TTS / Matcha-TTS) with 2x time sampling
            l_cfm = 0.0
            l_x1 = 0.0
            for _ in range(2):
                x0 = mu.detach() + noise_sigma * torch.randn_like(mels)
                t = torch.rand(B, device=device) * 0.999
                t_v = t.view(B, 1, 1)
                xt = (1.0 - t_v) * x0 + t_v * mels
                target_v = mels - x0
                v_pred, _ = model.forward_velocity(xt, t, mu, h_cond)
                l_cfm = l_cfm + ((v_pred - target_v).abs() * frame_mask).sum() / f_denom
                x1_hat = xt + (1.0 - t_v) * v_pred
                df_p = x1_hat[:, 1:, :] - x1_hat[:, :-1, :]
                df_g = mels[:, 1:, :] - mels[:, :-1, :]
                l_x1 = l_x1 + ((df_p - df_g).abs() * frame_mask).sum() / (frame_mask.sum() * 79.0).clamp(min=1.0)
            l_cfm = l_cfm * 0.5
            l_x1 = l_x1 * 0.5

            # Duration loss (phoneme-level log1p Huber + Utterance-level total duration consistency)
            log_dur_gt = torch.log1p(durs.float())
            l_dur = (F.huber_loss(ad["log_dur_pred"], log_dur_gt, delta=0.5, reduction="none") * ac_mask).sum() / ac_mask.sum().clamp(min=1.0)
            pred_d_lin = torch.expm1(ad["log_dur_pred"].clamp(max=6.0)) * ac_mask
            gt_d_lin = durs.float() * ac_mask
            l_utt_dur = F.smooth_l1_loss(pred_d_lin.sum(dim=1), gt_d_lin.sum(dim=1), beta=5.0) / 50.0

            # F0, VUV, Energy losses
            v_mask = frame_mask * vuvs
            l_f0 = ((ad["log_f0_pred"] - f0s).abs() * v_mask).sum() / v_mask.sum().clamp(min=1.0)
            l_vuv = (F.binary_cross_entropy_with_logits(ad["vuv_logit"], vuvs, reduction="none") * frame_mask).sum() / frame_mask.sum().clamp(min=1.0)
            l_en = ((ad["energy_pred"] - ens).abs() * frame_mask).sum() / frame_mask.sum().clamp(min=1.0)

            loss = 1.0 * l_prior + 1.8 * l_cfm + 0.5 * l_x1 + 1.5 * l_dur + 0.5 * l_utt_dur + 1.2 * l_f0 + 0.8 * l_vuv + 0.5 * l_en
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for ep, p in zip(ema_model.parameters(), model.parameters()):
                    ep.data.mul_(0.998).add_(p.data, alpha=0.002)

            if step % 500 == 0 or step == steps:
                ema_model.eval()
                vm_prior, vm_cfm, vm_dur, vm_len_err = [], [], [], []
                with torch.no_grad():
                    for vb in va_loader:
                        vp, vst, vd, vam, vm, vf, vv, ve, vfm = [x.to(device) for x in vb]
                        vad = ema_model.encode_and_adapt(vp, style_ids=vst, durations_gt=vd, f0_gt_norm=None, vuv_gt=None, energy_gt_norm=None)
                        fd = (vfm.sum() * N_MELS).clamp(min=1.0)
                        vm_prior.append(float((((vad["mu_mel"] - vm).abs() * vfm).sum() / fd).item()))
                        vm_dur.append(float(((F.huber_loss(vad["log_dur_pred"], torch.log1p(vd.float()), delta=0.5, reduction="none") * vam).sum() / vam.sum().clamp(min=1.0)).item()))
                        x0 = vad["mu_mel"]
                        t = torch.full((vp.size(0),), 0.5, device=device)
                        xt = 0.5 * x0 + 0.5 * vm
                        vp_v, _ = ema_model.forward_velocity(xt, t, vad["mu_mel"], vad["h_cond"])
                        vm_cfm.append(float((((vp_v - (vm - x0)).abs() * vfm).sum() / fd).item()))
                    for it in prepared["val"]:
                        ph = torch.from_numpy(it["ph_ids"]).unsqueeze(0).to(device)
                        st = torch.tensor([it["style_id"]], dtype=torch.long, device=device)
                        vo = ema_model.sample_euler(ph, style_ids=st, n_steps=4, noise_scale=noise_sigma)
                        vm_len_err.append(abs(vo["mel_final"].shape[-1] - it["mel"].shape[1]) / float(it["mel"].shape[1]))
                vscore = float(np.mean(vm_prior) + 0.5 * np.mean(vm_cfm) + 0.5 * np.mean(vm_dur))
                if vscore < best_val:
                    best_val = vscore
                    torch.save(ema_model.state_dict(), out_pt)
                print(
                    f"  [CFM {step:4d}/{steps} {time.time()-t0:.1f}s] TrCFM={l_cfm.item():.3f} UttDur={l_utt_dur.item():.3f} | "
                    f"Val Prior={np.mean(vm_prior):.3f} CFM={np.mean(vm_cfm):.3f} Dur={np.mean(vm_dur):.3f} | "
                    f"AutoLenErr={100*np.mean(vm_len_err):.1f}%",
                    flush=True,
                )

    ema_model.load_state_dict(torch.load(out_pt, map_location=device))
    ema_model.eval()

    # Synthesize Held-out 42 wavs for 4-NFE & 2-NFE with FreeV and Micro
    mel_mean_t = torch.tensor(stats["mel_mean"], device=device).view(1, N_MELS, 1)
    mel_std_t = torch.tensor(stats["mel_std"], device=device).view(1, N_MELS, 1)
    mel_pinv = torch.from_numpy(build_mel_pinv(build_mel_basis(), rcond=1e-4)).to(device)

    voc_f = LiteSFFreeVVocoder(mel_pinv=mel_pinv).to(device).eval()
    voc_f.load_state_dict(torch.load(WORK_DIR / "vocoder_loop18_joint_freev.pt", map_location=device))

    voc_m = KazeVocoderMicro(mel_pinv=mel_pinv, dim=112, n_layers=4, amp_rank=40, phase_rank=48).to(device).eval()
    voc_m.reparameterize()
    voc_m.load_state_dict(torch.load(WORK_DIR / "vocoder_loop18_joint_micro.pt", map_location=device))

    zip_p = WORK_DIR / "loop19_cfm_out.zip"
    with zipfile.ZipFile(zip_p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for tag, voc_m_use, nfe in [
            ("loop19_cfm4_freev", voc_f, 4),
            ("loop19_cfm4_micro", voc_m, 4),
            ("loop19_cfm2_micro", voc_m, 2),
        ]:
            wdir = WORK_DIR / "eval_wavs" / tag
            wdir.mkdir(parents=True, exist_ok=True)
            with torch.no_grad():
                torch.manual_seed(42)
                for it in prepared["val"]:
                    ph = torch.from_numpy(it["ph_ids"]).unsqueeze(0).to(device)
                    st = torch.tensor([it["style_id"]], dtype=torch.long, device=device)
                    out = ema_model.sample_euler(ph, style_ids=st, n_steps=nfe, noise_scale=noise_sigma)
                    log_mel = out["mel_final"] * mel_std_t + mel_mean_t
                    vuv_bin = (out["vuv_prob"] > 0.5).float()
                    f0_hz = torch.exp(out["log_f0_pred"] * f0_std + f0_mean) * vuv_bin
                    wav, _, _ = voc_m_use.synthesize_torch(log_mel, f0_hz, vuv_bin)
                    wp = wdir / f"{it['utt_id']}.wav"
                    write_wav_pcm16(wp, wav.squeeze(0).cpu().numpy(), SR)
                    zf.write(wp, f"eval_wavs/{tag}/{it['utt_id']}.wav")
            print(f"  Synthesized 42 wavs for {tag}", flush=True)
        zf.write(out_pt, "checkpoints/acoustic_cfm_loop19_best.pt")
    print(f"ALL DONE Loop 19 CFM! Packed {zip_p} ({zip_p.stat().st_size/(1024**2):.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
