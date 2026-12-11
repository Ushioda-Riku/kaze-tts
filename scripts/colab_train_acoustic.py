"""Loop 3/4/8a: Train KazeAcousticModel (NanoConv-JA-1M + optional UTAU/IP/REPA) on Colab GPU."""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/content")
from kazetts.kaze_acoustic import KazeAcousticModel, WavLMREPAHead
from kazetts.audio import N_MELS, SR
from kazetts.g2p import VOCAB_SIZE
from kazetts.vocoder import LiteSFFreeVVocoder

FEAT_ROOT = Path("/content/features")


class ITAAcousticDataset(Dataset):
    def __init__(self, split: str, stats: dict):
        self.files = sorted((FEAT_ROOT / split).glob("*.npz"))
        self.mel_mean = np.array(stats["mel_mean"], dtype=np.float32)[:, None]
        self.mel_std = np.array(stats["mel_std"], dtype=np.float32)[:, None]
        self.lf0_mean = float(stats["log_f0_mean"])
        self.lf0_std = float(stats["log_f0_std"])
        self.en_mean = float(stats["energy_mean"])
        self.en_std = float(stats["energy_std"])
        self.cache = []
        for fp in self.files:
            d = np.load(fp)
            self.cache.append({
                "utt_id": fp.stem,
                "phoneme_ids": d["phoneme_ids"].astype(np.int64),
                "durations": d["durations"].astype(np.int64),
                "mel_norm": ((d["log_mel"] - self.mel_mean) / self.mel_std).astype(np.float32),
                "lf0_norm": ((d["log_f0"] - self.lf0_mean) / self.lf0_std).astype(np.float32),
                "vuv": d["vuv"].astype(np.float32),
                "en_norm": ((d["energy"] - self.en_mean) / self.en_std).astype(np.float32),
                "style_id": int(d["style_id"]),
                "repa": d["repa"].astype(np.float16),
            })

    def __len__(self):
        return len(self.cache)

    def __getitem__(self, idx):
        return self.cache[idx]


def collate_fn(batch):
    B = len(batch)
    max_l = max(len(x["phoneme_ids"]) for x in batch)
    max_t = max(x["mel_norm"].shape[1] for x in batch)
    max_r = max(x["repa"].shape[1] for x in batch)

    ph = torch.zeros((B, max_l), dtype=torch.long)
    dur = torch.zeros((B, max_l), dtype=torch.long)
    ph_lens = torch.zeros(B, dtype=torch.long)
    mel = torch.zeros((B, N_MELS, max_t), dtype=torch.float32)
    lf0 = torch.zeros((B, 1, max_t), dtype=torch.float32)
    vuv = torch.zeros((B, 1, max_t), dtype=torch.float32)
    en = torch.zeros((B, 1, max_t), dtype=torch.float32)
    t_lens = torch.zeros(B, dtype=torch.long)
    styles = torch.zeros(B, dtype=torch.long)
    repa = torch.zeros((B, 768, max_r), dtype=torch.float32)
    r_lens = torch.zeros(B, dtype=torch.long)

    for i, x in enumerate(batch):
        L, T, R = len(x["phoneme_ids"]), x["mel_norm"].shape[1], x["repa"].shape[1]
        ph[i, :L] = torch.from_numpy(x["phoneme_ids"])
        dur[i, :L] = torch.from_numpy(x["durations"])
        ph_lens[i] = L
        mel[i, :, :T] = torch.from_numpy(x["mel_norm"])
        lf0[i, 0, :T] = torch.from_numpy(x["lf0_norm"])
        vuv[i, 0, :T] = torch.from_numpy(x["vuv"])
        en[i, 0, :T] = torch.from_numpy(x["en_norm"])
        t_lens[i] = T
        styles[i] = x["style_id"]
        repa[i, :, :R] = torch.from_numpy(x["repa"].astype(np.float32))
        r_lens[i] = R

    return ph, dur, ph_lens, mel, lf0, vuv, en, t_lens, styles, repa, r_lens


def update_ema(ema_m: nn.Module, m: nn.Module, decay: float):
    with torch.no_grad():
        for pe, p in zip(ema_m.parameters(), m.parameters()):
            pe.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def main():
    run_name = os.environ.get("RUN_NAME", "loop3_acoustic_base")
    total_steps = int(os.environ.get("ACOUSTIC_STEPS", "2500"))
    use_utau = os.environ.get("USE_UTAU_BANK", "0") == "1"
    use_ip = os.environ.get("USE_IP_HEAD", "0") == "1"
    use_repa = os.environ.get("USE_REPA", "0") == "1"
    use_exp_reg = os.environ.get("USE_EXPOSURE_REG", "1") == "1"
    vocoder_ckpt = os.environ.get("VOCODER_CKPT", "/content/runs/loop2_vocoder_v1/vocoder_best.pt")

    out_dir = Path("/content/runs") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    np.random.seed(42)

    stats = json.loads((FEAT_ROOT / "stats.json").read_text(encoding="utf-8"))
    ds_train = ITAAcousticDataset("train", stats)
    ds_val = ITAAcousticDataset("val", stats)
    loader = DataLoader(ds_train, batch_size=16, shuffle=True, collate_fn=collate_fn, drop_last=True, num_workers=0)

    model = KazeAcousticModel(
        vocab_size=VOCAB_SIZE,
        use_utau_bank=use_utau,
        use_ip_head=use_ip,
        dropout=0.15,
    ).to(device)

    if use_utau:
        bank_init = np.load(FEAT_ROOT / "utau_bank_init.npy")
        with torch.no_grad():
            model.utau_bank.bank.copy_(torch.from_numpy(bank_init).to(device))
        print("Initialized Neural-UTAU bank from train k-means prototypes!", flush=True)

    repa_head = WavLMREPAHead(student_dim=144, teacher_dim=768, hidden_dim=256).to(device) if use_repa else None
    ema_model = copy.deepcopy(model).eval()

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{run_name}] KazeAcousticModel params: {n_params:,} ({n_params/1e6:.3f}M) | utau={use_utau} ip={use_ip} repa={use_repa}", flush=True)

    params = list(model.parameters()) + (list(repa_head.parameters()) if repa_head is not None else [])
    opt = torch.optim.AdamW(params, lr=1.2e-3, betas=(0.9, 0.98), weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=2e-5)

    step = 0
    best_val_loss = 1e9
    t_start = time.time()
    history = []

    while step < total_steps:
        for ph, dur, ph_lens, mel, lf0, vuv, en, t_lens, styles, repa, r_lens in loader:
            if step >= total_steps:
                break
            step += 1
            ph, dur, ph_lens = ph.to(device), dur.to(device), ph_lens.to(device)
            mel, lf0, vuv, en = mel.to(device), lf0.to(device), vuv.to(device), en.to(device)
            t_lens, styles, repa, r_lens = t_lens.to(device), styles.to(device), repa.to(device), r_lens.to(device)

            T, L = mel.shape[-1], ph.shape[-1]
            t_mask = (torch.arange(T, device=device)[None, :] < t_lens[:, None]).float().unsqueeze(1)
            l_mask = (torch.arange(L, device=device)[None, :] < ph_lens[:, None]).float()

            cond_noise = 0.20 if use_exp_reg else 0.0
            cond_drop = 0.10 if use_exp_reg else 0.0
            use_pred = 0.35 if (use_exp_reg and step > total_steps // 3) else 0.0

            out = model(
                ph, styles, durations=dur, f0_target=lf0, vuv_target=vuv, energy_target=en,
                max_len=T, cond_noise_std=cond_noise, cond_drop_prob=cond_drop, use_pred_prob=use_pred
            )

            denom_mel = (t_mask.sum() * N_MELS).clamp(min=1.0)
            l_mel_c = ((out["mel_coarse"] - mel).abs() * t_mask).sum() / denom_mel
            l_mel_f = ((out["mel_final"] - mel).abs() * t_mask).sum() / denom_mel

            dt_pred = out["mel_final"][:, :, 1:] - out["mel_final"][:, :, :-1]
            dt_gt = mel[:, :, 1:] - mel[:, :, :-1]
            m_t = t_mask[:, :, 1:] * t_mask[:, :, :-1]
            l_dt = ((dt_pred - dt_gt).abs() * m_t).sum() / (m_t.sum() * N_MELS).clamp(min=1.0)

            df_pred = out["mel_final"][:, 1:, :] - out["mel_final"][:, :-1, :]
            df_gt = mel[:, 1:, :] - mel[:, :-1, :]
            l_df = ((df_pred - df_gt).abs() * t_mask).sum() / (t_mask.sum() * (N_MELS - 1)).clamp(min=1.0)

            # Mask out 0-frame prosody symbols from duration loss so acoustic phoneme durations stay accurate!
            log_dur_gt = torch.log(dur.float() + 1.0)
            dur_mask = l_mask * (dur > 0).float()
            l_dur = (F.huber_loss(out["log_dur_pred"], log_dur_gt, reduction="none", delta=0.5) * dur_mask).sum() / dur_mask.sum().clamp(min=1.0)

            v_mask = t_mask * vuv
            l_f0 = ((out["log_f0_pred"] - lf0).abs() * v_mask).sum() / v_mask.sum().clamp(min=1.0)
            v_m2 = v_mask[:, :, 1:] * v_mask[:, :, :-1]
            l_df0 = (((out["log_f0_pred"][:, :, 1:] - out["log_f0_pred"][:, :, :-1]) - (lf0[:, :, 1:] - lf0[:, :, :-1])).abs() * v_m2).sum() / v_m2.sum().clamp(min=1.0)
            l_vuv = (F.binary_cross_entropy_with_logits(out["vuv_logit_pred"], vuv, reduction="none") * t_mask).sum() / t_mask.sum().clamp(min=1.0)
            l_en = ((out["energy_pred"] - en).abs() * t_mask).sum() / t_mask.sum().clamp(min=1.0)

            loss = l_mel_c + l_mel_f + 0.4 * l_dt + 0.4 * l_df + 1.0 * l_dur + 1.0 * l_f0 + 0.5 * l_df0 + 1.0 * l_vuv + 0.5 * l_en

            if use_repa and repa_head is not None:
                w_repa = 0.5 - 0.3 * (step / total_steps)
                loss = loss + w_repa * repa_head(out["h_bottleneck"], repa, r_lens)

            if use_utau and "mel_proto" in out:
                l_proto = ((out["mel_proto"] - mel).abs() * t_mask).sum() / denom_mel
                mean_w = (out["proto_weights"] * t_mask).sum(dim=(0, 2)) / t_mask.sum().clamp(min=1.0)
                l_div = (mean_w * (mean_w + 1e-8).log()).sum()
                loss = loss + 0.1 * l_proto + 0.01 * l_div

            if use_ip and "delta_r" in out:
                p_mask = t_mask * (1.0 - out["is_i_mask"])
                l_res = (out["delta_r"].abs() * p_mask).sum() / (p_mask.sum() * N_MELS).clamp(min=1.0)
                loss = loss + 0.05 * l_res

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            ema_decay = min(0.992, (1.0 + step) / (10.0 + step))
            update_ema(ema_model, model, decay=ema_decay)

            if step % 500 == 0 or step == total_steps:
                ema_model.eval()
                v_mels, v_f0s, v_durs, v_vuvs, v_drat = [], [], [], [], []
                with torch.no_grad():
                    for x in ds_val.cache:
                        ph_v = torch.from_numpy(x["phoneme_ids"]).unsqueeze(0).to(device)
                        dur_v = torch.from_numpy(x["durations"]).unsqueeze(0).to(device)
                        st_v = torch.tensor([x["style_id"]], dtype=torch.long, device=device)
                        mel_v = torch.from_numpy(x["mel_norm"]).unsqueeze(0).to(device)
                        lf0_v = torch.from_numpy(x["lf0_norm"]).view(1, 1, -1).to(device)
                        vuv_v = torch.from_numpy(x["vuv"]).view(1, 1, -1).to(device)
                        out_v = ema_model(ph_v, st_v, durations=dur_v, max_len=mel_v.shape[-1])
                        v_mels.append(float(F.l1_loss(out_v["mel_final"], mel_v).item()))
                        dm = dur_v > 0
                        v_durs.append(float(F.l1_loss(out_v["log_dur_pred"][dm], torch.log(dur_v[dm].float() + 1.0)).item()))
                        pred_d = torch.clamp(torch.round(torch.exp(out_v["log_dur_pred"][dm]) - 1.0), min=1.0).sum().item()
                        v_drat.append(pred_d / max(1.0, float(dur_v.sum().item())))
                        vp = (torch.sigmoid(out_v["vuv_logit_pred"]) > 0.5).float()
                        v_vuvs.append(float((vp == vuv_v).float().mean().item()))
                        vm = vuv_v > 0.5
                        if vm.any():
                            v_f0s.append(float((out_v["log_f0_pred"][vm] - lf0_v[vm]).abs().mean().item()))
                val_mel = float(np.mean(v_mels))
                val_f0 = float(np.mean(v_f0s))
                val_dur = float(np.mean(v_durs))
                val_vuv_acc = float(np.mean(v_vuvs))
                val_drat = float(np.mean(v_drat))
                score = val_mel + 0.5 * val_f0
                print(f"[{run_name}] step {step:4d}/{total_steps} ({time.time()-t_start:.0f}s) | val_mel={val_mel:.4f} val_f0={val_f0:.4f} val_dur={val_dur:.4f} vuv_acc={val_vuv_acc:.3f} dur_ratio={val_drat:.2f}", flush=True)
                history.append({"step": step, "val_mel": val_mel, "val_f0": val_f0, "val_dur": val_dur, "vuv_acc": val_vuv_acc, "dur_ratio": val_drat})
                if score < best_val_loss:
                    best_val_loss = score
                    torch.save(ema_model.state_dict(), out_dir / "acoustic_best.pt")

    ema_model.load_state_dict(torch.load(out_dir / "acoustic_best.pt", map_location=device))
    ema_model.eval()
    mel_pinv = torch.from_numpy(np.load(FEAT_ROOT / "mel_pinv.npy")).to(device)
    voc = LiteSFFreeVVocoder(mel_pinv=mel_pinv).to(device).eval()
    voc.load_state_dict(torch.load(vocoder_ckpt, map_location=device))

    mel_mean_t = torch.tensor(stats["mel_mean"], dtype=torch.float32, device=device).view(1, N_MELS, 1)
    mel_std_t = torch.tensor(stats["mel_std"], dtype=torch.float32, device=device).view(1, N_MELS, 1)
    lf0_mean = float(stats["log_f0_mean"])
    lf0_std = float(stats["log_f0_std"])

    wav_dir = out_dir / "val_e2e_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for x in ds_val.cache:
            ph_v = torch.from_numpy(x["phoneme_ids"]).unsqueeze(0).to(device)
            st_v = torch.tensor([x["style_id"]], dtype=torch.long, device=device)
            _, log_dur = ema_model.encode(ph_v, st_v)
            dur_pred = torch.clamp(torch.round(torch.exp(log_dur) - 1.0), min=1.0).long()
            prosody_mask = (ph_v == 2) | (ph_v == 3) | (ph_v == 4) | (ph_v == 6) | (ph_v == 7) | (ph_v == 8)
            dur_pred = dur_pred.masked_fill(prosody_mask, 0)

            out_e2e = ema_model(ph_v, st_v, durations=dur_pred)
            log_mel_denorm = out_e2e["mel_final"] * mel_std_t + mel_mean_t
            vuv_prob = torch.sigmoid(out_e2e["vuv_logit_pred"])
            f0_hz = torch.exp(out_e2e["log_f0_pred"] * lf0_std + lf0_mean) * (vuv_prob > 0.5).float()
            wav_hat, _, _ = voc.synthesize_torch(log_mel_denorm, f0_hz, vuv_prob)
            sf.write(wav_dir / f"{x['utt_id']}.wav", wav_hat.squeeze(0).cpu().numpy(), SR, subtype="PCM_16")

    (out_dir / "summary.json").write_text(json.dumps({
        "run_name": run_name, "params": n_params, "use_utau": use_utau, "use_ip": use_ip, "use_repa": use_repa,
        "best_val_score": round(best_val_loss, 4), "history": history,
    }, indent=2), encoding="utf-8")
    print(f"[{run_name}] DONE! Best val score={best_val_loss:.4f}", flush=True)


if __name__ == "__main__":
    main()
