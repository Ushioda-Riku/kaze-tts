import os
"""KazeTTS Loops 30-33 (Breakthrough v3): Non-Cancelling Enhanced 13-Feature Fujisaki Prior
+ Fresh Prosody-First Bounded Residual + Pitch-First Low-Rank AdaLN + Style + CWT/FIR
+ Prosody Duration + Joint-GAN KazeVocoderMicro + ONNX Export.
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

WORK_DIR = Path(os.environ.get("KAZE_WORK_DIR", "."))
OUT_DIR = WORK_DIR / "loop22_31"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(WORK_DIR))

from kazetts.acoustic_prosody import KazeProsodyAcousticModel
from kazetts.g2p import VOCAB_SIZE
from kazetts.prosody import build_enhanced_fujisaki_features_np, compute_fujisaki_prior_np
from gpgpu_train_prosody_loops import (
    evaluate_val42,
    inspect_demo3_f0,
    load_all_data,
    run_joint_gan_loop29,
    train_stage,
)


def fit_enhanced_fujisaki_train(train_items: list[dict]) -> dict:
    """Closed-form Ridge-OLS fit of 13-feature Enhanced Fujisaki Prior strictly on Train 382."""
    out = {}
    for sub in ("all", "recitation", "emotion"):
        Xs, ys = [], []
        for it in train_items:
            if sub != "all" and it["subset"] != sub:
                continue
            v = it["vuv"] > 0.5
            if int(v.sum()) < 5:
                continue
            Xs.append(build_enhanced_fujisaki_features_np(it["pros_frame"])[v])
            ys.append(it["log_f0_raw"][v])
        X = np.concatenate(Xs, axis=0).astype(np.float64)
        y = np.concatenate(ys, axis=0).astype(np.float64)
        c = np.linalg.solve(X.T @ X + 1.0 * np.eye(X.shape[1]), X.T @ y)
        out[sub] = {
            "coefs": [float(v) for v in c],
            "beta": 20.0,
            "dt": 0.01,
            "kernel_len": 21,
        }
    return out


def main():
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    print(f"=== KazeTTS Breakthrough v3 (Loops 30-33) on {torch.cuda.get_device_name(device)} ===", flush=True)

    prepared, stats, _, dom_stats, pros_npz = load_all_data()
    f0_mean, f0_std = float(stats["log_f0_mean"]), float(stats["log_f0_std"])

    # Fit 13-feature Enhanced Fujisaki Prior strictly on Train 382
    fujisaki_v3 = fit_enhanced_fujisaki_train(prepared["train"])
    (OUT_DIR / "fujisaki_params.json").write_text(json.dumps(fujisaki_v3, indent=2), encoding="utf-8")
    for sp in ("train", "val"):
        for it in prepared[sp]:
            yp = compute_fujisaki_prior_np(it["pros_frame"], fujisaki_v3[it["subset"]], lead_frames=3)
            it["y_prior_raw"] = yp
            it["y_prior_norm"] = ((yp - f0_mean) / f0_std).astype(np.float32)
            yp_all = compute_fujisaki_prior_np(it["pros_frame"], fujisaki_v3["all"], lead_frames=3)
            it["y_prior_all_norm"] = ((yp_all - f0_mean) / f0_std).astype(np.float32)

    base_ckpt = WORK_DIR / "acoustic_loop18_joint_micro.pt"
    base_sd = torch.load(base_ckpt, map_location="cpu", weights_only=True)
    history = {}

    # --- LOOP 30: Fresh Non-Cancelling Enhanced Fujisaki + Prosody-First Bounded Residual + Style + FIR ---
    print("\n=== LOOP 30: Fresh Non-Cancelling Enhanced Fujisaki + Bounded Residual (res_bound=0.90) + Style + FIR ===", flush=True)
    m30 = KazeProsodyAcousticModel(
        vocab_size=VOCAB_SIZE,
        use_dense_prosody=True,
        use_pitch_first_adaln=True,
        use_fujisaki_prior=True,
        use_style_cond=True,
        use_f0_fir_smooth=True,
        use_dur_prosody=True,
        res_bound=0.90,
    ).to(device)
    m30.load_from_nanoconv(str(base_ckpt), map_location=device)
    nn.init.zeros_(m30.pf_f0_head.weight)
    nn.init.zeros_(m30.pf_f0_head.bias)

    m30, vm30 = train_stage(
        m30, prepared, stats, device, steps=600,
        lr_pros=1.8e-3, lr_dec=0.0, lr_enc=0.0, lr_dur=0.0,
        use_delta2=True, ccc_weight=0.45, cwt_weight=0.45, use_dice_vuv=True,
        res_reg_weight=0.08, balance_domains=True, use_style_prior=True, tag="Loop30-NonCancelRes",
    )
    dm30_rec = inspect_demo3_f0(m30, pros_npz, stats, fujisaki_v3, device, style_id_val=1, tag="Loop30-Rec")
    dm30_emo = inspect_demo3_f0(m30, pros_npz, stats, fujisaki_v3, device, style_id_val=2, tag="Loop30-Emo")
    torch.save(m30.state_dict(), OUT_DIR / "acoustic_loop30_v3.pt")
    history["loop30_noncancel_fujisaki_res"] = {"val42": vm30, "demo3_rec": dm30_rec, "demo3_emo": dm30_emo}

    # --- LOOP 31: Pitch-First Low-Rank AdaLN Mel Decoder Adaptation + Pitch-Shift Aug + Prosody Duration ---
    print("\n=== LOOP 31: Pitch-First AdaLN Mel Decoder Adaptation + Pitch-Shift Aug + Prosody Duration ===", flush=True)
    m31 = copy.deepcopy(m30)
    m31, vm31 = train_stage(
        m31, prepared, stats, device, steps=600,
        lr_pros=3.5e-4, lr_dec=2.5e-4, lr_enc=0.0, lr_dur=4.0e-4,
        use_delta2=True, ccc_weight=0.45, cwt_weight=0.45, use_dice_vuv=True,
        res_reg_weight=0.08, balance_domains=True, use_style_prior=True,
        pitch_shift_aug=True, tag="Loop31-PitchFirstMel",
    )
    dm31_rec = inspect_demo3_f0(m31, pros_npz, stats, fujisaki_v3, device, style_id_val=1, tag="Loop31-Rec")
    dm31_emo = inspect_demo3_f0(m31, pros_npz, stats, fujisaki_v3, device, style_id_val=2, tag="Loop31-Emo")
    torch.save(m31.state_dict(), OUT_DIR / "acoustic_loop31_v3.pt")
    history["loop31_pitch_first_mel_dur"] = {"val42": vm31, "demo3_rec": dm31_rec, "demo3_emo": dm31_emo}

    # --- LOOP 32: Joint-GAN Fine-Tune with KazeVocoderMicro + SCNet Phase Loss + Paradee Schedule ---
    print("\n=== LOOP 32: Joint-GAN Fine-Tune (Acoustic v3 + KazeVocoderMicro + SCNet Phase Loss) ===", flush=True)
    ac_j, voc_j = run_joint_gan_loop29(m31, prepared, stats, device, steps=1000)

    # Calibrate V/UV threshold on Val 42
    best_th, best_f1 = 0.50, -1.0
    for th in np.linspace(0.38, 0.62, 13):
        m_th = evaluate_val42(ac_j, prepared["val"], stats, device, use_style_prior=True, vuv_thresh=float(th))
        if m_th["val_vuv_f1"] > best_f1:
            best_f1 = m_th["val_vuv_f1"]
            best_th = float(th)
    vm32 = evaluate_val42(ac_j, prepared["val"], stats, device, use_style_prior=True, vuv_thresh=best_th)
    vm32["calibrated_vuv_thresh"] = round(best_th, 3)
    dm32_rec = inspect_demo3_f0(ac_j, pros_npz, stats, fujisaki_v3, device, style_id_val=1, tag="Loop32-Rec")
    dm32_emo = inspect_demo3_f0(ac_j, pros_npz, stats, fujisaki_v3, device, style_id_val=2, tag="Loop32-Emo")
    print(f"  Loop 32 Val 42 (vuv_th={best_th:.2f}): {json.dumps(vm32)}", flush=True)

    torch.save(ac_j.state_dict(), OUT_DIR / "acoustic_loop32_joint_micro_v3.pt")
    torch.save(voc_j.state_dict(), OUT_DIR / "vocoder_loop32_joint_micro_v3.pt")
    history["loop32_joint_gan_micro_v3"] = {"val42": vm32, "demo3_rec": dm32_rec, "demo3_emo": dm32_emo}

    (OUT_DIR / "loop30_32_v3_history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== LOOPS 30-32 COMPLETED! ===", flush=True)
    for k, v in history.items():
        vm = v["val42"]
        print(
            f"  {k:32s} | RMSE={vm['val_log_f0_rmse']:.4f} (Rec={vm['val_log_f0_rmse_rec']:.4f}/Emo={vm['val_log_f0_rmse_emo']:.4f}) "
            f"Corr={vm['val_f0_corr']:.4f} StdR={vm['val_f0_std_ratio']:.3f} "
            f"VUV_F1={vm['val_vuv_f1']:.4f} NucDrop={vm['val_nuc_drop_acc']:.4f} Mel={vm['val_mel_l1']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
