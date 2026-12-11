"""Loop 8b: Train TinyConsistencyFlowRefiner (0.18M) on frozen Acoustic Model outputs.

Eliminates residual L1/L2 oversmoothing in 1 inference pass (t=0 -> x1) using:
  - Rectified Flow velocity anchor loss (Pseudo-Huber)
  - EMA Self-Consistency loss (dt=0.05)
  - Spectral frequency-gradient sharpness loss
Synthesizes Held-out 42 E2E wavs with the 1-step refined Mel + Vocoder!
"""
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

sys.path.insert(0, "/content")
from kazetts.kaze_acoustic import KazeAcousticModel
from kazetts.audio import N_MELS, SR
from kazetts.g2p import VOCAB_SIZE
from kazetts.refiner import TinyConsistencyFlowRefiner
from kazetts.vocoder import LiteSFFreeVVocoder

FEAT_ROOT = Path("/content/features")


def pseudo_huber(pred: torch.Tensor, target: torch.Tensor, c: float = 0.03) -> torch.Tensor:
    diff = pred - target
    return (torch.sqrt(diff * diff + c * c) - c).mean()


def main():
    ac_ckpt = Path(os.environ["ACOUSTIC_CKPT"])
    voc_ckpt = Path(os.environ["VOCODER_CKPT"])
    use_utau = os.environ.get("USE_UTAU_BANK", "0") == "1"
    use_ip = os.environ.get("USE_IP_HEAD", "0") == "1"
    run_name = os.environ.get("RUN_NAME", "loop8_refiner")
    total_steps = int(os.environ.get("REFINER_STEPS", "2500"))

    out_dir = Path("/content/runs") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    stats = json.loads((FEAT_ROOT / "stats.json").read_text(encoding="utf-8"))
    mel_mean = np.array(stats["mel_mean"], dtype=np.float32)[:, None]
    mel_std = np.array(stats["mel_std"], dtype=np.float32)[:, None]
    mel_mean_t = torch.tensor(stats["mel_mean"], dtype=torch.float32, device=device).view(1, N_MELS, 1)
    mel_std_t = torch.tensor(stats["mel_std"], dtype=torch.float32, device=device).view(1, N_MELS, 1)
    lf0_mean = float(stats["log_f0_mean"])
    lf0_std = float(stats["log_f0_std"])

    ac = KazeAcousticModel(vocab_size=VOCAB_SIZE, use_utau_bank=use_utau, use_ip_head=use_ip, dropout=0.0).to(device).eval()
    ac.load_state_dict(torch.load(ac_ckpt, map_location=device))
    for p in ac.parameters():
        p.requires_grad = False

    refiner = TinyConsistencyFlowRefiner(mel_dim=N_MELS, hidden_dim=96, time_dim=32).to(device)
    refiner_ema = copy.deepcopy(refiner).eval()
    n_params = sum(p.numel() for p in refiner.parameters() if p.requires_grad)
    print(f"[{run_name}] TinyConsistencyFlowRefiner params: {n_params:,} ({n_params/1e3:.1f}K)")

    # Precompute frozen acoustic predicted mels for all 382 train utterances (takes ~2s on GPU!)
    train_pairs = []
    for fp in sorted((FEAT_ROOT / "train").glob("*.npz")):
        d = np.load(fp)
        mel_gt = ((d["log_mel"] - mel_mean) / mel_std).astype(np.float32)
        ph_v = torch.from_numpy(d["phoneme_ids"].astype(np.int64)).unsqueeze(0).to(device)
        dur_v = torch.from_numpy(d["durations"].astype(np.int64)).unsqueeze(0).to(device)
        st_v = torch.tensor([int(d["style_id"])], dtype=torch.long, device=device)
        with torch.no_grad():
            mel_base = ac(ph_v, st_v, durations=dur_v, max_len=mel_gt.shape[1])["mel_final"].squeeze(0).cpu().numpy()
        train_pairs.append((mel_base, mel_gt))

    opt = torch.optim.AdamW(refiner.parameters(), lr=8e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)

    seg_len = 96
    sigma_0 = 0.15
    dt = 0.05
    t0 = time.time()
    for step in range(1, total_steps + 1):
        idxs = np.random.choice(len(train_pairs), size=16, replace=True)
        mb_list, gt_list = [], []
        for idx in idxs:
            mb, gt = train_pairs[idx]
            T = gt.shape[1]
            if T > seg_len:
                s = np.random.randint(0, T - seg_len)
                mb_list.append(mb[:, s : s + seg_len])
                gt_list.append(gt[:, s : s + seg_len])
            else:
                pad = seg_len - T
                mb_list.append(np.pad(mb, ((0, 0), (0, pad)), mode="edge"))
                gt_list.append(np.pad(gt, ((0, 0), (0, pad)), mode="edge"))

        mel_base = torch.from_numpy(np.stack(mb_list)).to(device)
        mel_gt = torch.from_numpy(np.stack(gt_list)).to(device)
        B = mel_gt.size(0)

        x_0 = mel_base + sigma_0 * torch.randn_like(mel_gt)
        t = torch.rand(B, device=device) * (1.0 - dt)
        x_t = (1.0 - t.view(B, 1, 1)) * x_0 + t.view(B, 1, 1) * mel_gt

        v_pred = refiner.forward_velocity(x_t, t, mel_base)
        x1_pred = x_t + (1.0 - t.view(B, 1, 1)) * v_pred
        l_fm = pseudo_huber(v_pred, mel_gt - x_0)

        with torch.no_grad():
            v_ema = refiner_ema.forward_velocity(x_t, t, mel_base)
            x1_ema_next = refiner_ema.predict_x1(x_t + dt * v_ema, t + dt, mel_base)
        w_cons = min(0.5, 0.5 * step / 500.0)
        l_cons = pseudo_huber(x1_pred, x1_ema_next)

        df_p = x1_pred[:, 1:, :] - x1_pred[:, :-1, :]
        df_g = mel_gt[:, 1:, :] - mel_gt[:, :-1, :]
        l_grad = F.l1_loss(df_p, df_g)
        loss = l_fm + w_cons * l_cons + 0.4 * l_grad

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(refiner.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for pe, p in zip(refiner_ema.parameters(), refiner.parameters()):
                pe.data.mul_(0.995).add_(p.data, alpha=0.005)

        if step % 500 == 0 or step == total_steps:
            print(f"[{run_name}] step {step:4d}/{total_steps} ({time.time()-t0:.0f}s) | fm={l_fm.item():.4f} cons={l_cons.item():.4f} grad={l_grad.item():.4f}")

    torch.save(refiner_ema.state_dict(), out_dir / "refiner_best.pt")

    # Synthesize E2E Held-out 42 wavs with 1-step refined Mel
    mel_pinv = torch.from_numpy(np.load(FEAT_ROOT / "mel_pinv.npy")).to(device)
    voc = LiteSFFreeVVocoder(mel_pinv=mel_pinv).to(device).eval()
    voc.load_state_dict(torch.load(voc_ckpt, map_location=device))
    refiner_ema.eval()

    wav_dir = out_dir / "val_e2e_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for fp in sorted((FEAT_ROOT / "val").glob("*.npz")):
            d = np.load(fp)
            ph_v = torch.from_numpy(d["phoneme_ids"].astype(np.int64)).unsqueeze(0).to(device)
            st_v = torch.tensor([int(d["style_id"])], dtype=torch.long, device=device)
            _, log_dur = ac.encode(ph_v, st_v)
            dur_pred = torch.clamp(torch.round(torch.exp(log_dur) - 1.0), min=1.0).long()
            prosody_mask = (ph_v == 2) | (ph_v == 3) | (ph_v == 4) | (ph_v == 6) | (ph_v == 7) | (ph_v == 8)
            dur_pred = dur_pred.masked_fill(prosody_mask, 0)
            out_e2e = ac(ph_v, st_v, durations=dur_pred)
            mel_ref = refiner_ema(out_e2e["mel_final"], torch.randn_like(out_e2e["mel_final"]))
            mel_denorm = mel_ref * mel_std_t + mel_mean_t
            vuv_prob = torch.sigmoid(out_e2e["vuv_logit_pred"])
            f0_hz = torch.exp(out_e2e["log_f0_pred"] * lf0_std + lf0_mean) * (vuv_prob > 0.5).float()
            w_hat, _, _ = voc.synthesize_torch(mel_denorm, f0_hz, vuv_prob)
            sf.write(wav_dir / f"{fp.stem}.wav", w_hat.squeeze(0).cpu().numpy(), SR, subtype="PCM_16")

    # Export ONNX
    r_cpu = copy.deepcopy(refiner_ema).cpu().eval()
    onnx_path = out_dir / "refiner_1step.onnx"
    torch.onnx.export(
        r_cpu,
        (torch.zeros(1, N_MELS, 200), torch.zeros(1, N_MELS, 200)),
        str(onnx_path),
        input_names=["mel_base", "noise"],
        output_names=["mel_refined"],
        dynamic_axes={"mel_base": {0: "B", 2: "T"}, "noise": {0: "B", 2: "T"}, "mel_refined": {0: "B", 2: "T"}},
        opset_version=17, do_constant_folding=True,
    )
    print(f"[{run_name}] DONE! ONNX={onnx_path.stat().st_size/(1024**2):.3f} MB")


if __name__ == "__main__":
    main()
