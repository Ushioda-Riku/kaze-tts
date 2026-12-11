import os
"""Export KazeProsodyAcousticModel + KazeVocoderMicro to ONNX (Loop 30) with zero dynamic-loop overhead.

Produces:
  - acoustic_enc_fp32.onnx: (phoneme_ids, pros_feat, style_id) -> (h_enc, log_dur)
  - acoustic_dec_fp32.onnx: (h_exp, pros_exp, rel_pos, log_dur_exp, y_prior_norm, style_id) -> (log_mel, f0_hz, vuv)
  - vocoder_micro_fp32.onnx: (log_mel, f0, vuv, noise_re, noise_im) -> (spec_re, spec_im)
Also synthesizes Held-out Val 42 + OOD 30 WAVs for full audio/CER/UTMOS/F0 audit.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WORK_DIR = Path(os.environ.get("KAZE_WORK_DIR", "."))
OUT_DIR = WORK_DIR / "loop22_31"
sys.path.insert(0, str(WORK_DIR))

from kazetts.acoustic_prosody import KazeProsodyAcousticModel
from kazetts.audio import N_MELS, SR, build_mel_basis, build_mel_pinv
from kazetts.g2p import VOCAB_SIZE
from kazetts.prosody import PROSODY_FEAT_DIM, compute_fujisaki_prior_np
from kazetts.vocoder_micro import KazeVocoderMicro
from gpgpu_train_loop13_micro_voc import write_wav_pcm16
from gpgpu_train_prosody_loops import PROSODY_IDS, expand_prosody_np


class ProsodyEncoderONNX(nn.Module):
    def __init__(self, model: KazeProsodyAcousticModel):
        super().__init__()
        self.model = model

    def forward(self, phoneme_ids: torch.Tensor, pros_feat: torch.Tensor, style_id: torch.Tensor):
        svec = self.model.compute_style_vec(style_id, None, phoneme_ids.size(0), phoneme_ids.device)
        return self.model.encode(phoneme_ids, pros_feat=pros_feat, style_vec=svec)


class ProsodyDecoderONNX(nn.Module):
    def __init__(self, model: KazeProsodyAcousticModel, stats: dict, vuv_thresh: float = 0.5):
        super().__init__()
        self.model = model
        self.vuv_thresh = float(vuv_thresh)
        self.register_buffer("mel_mean", torch.tensor(stats["mel_mean"], dtype=torch.float32).view(1, N_MELS, 1))
        self.register_buffer("mel_std", torch.tensor(stats["mel_std"], dtype=torch.float32).view(1, N_MELS, 1))
        self.f0_mean = float(stats["log_f0_mean"])
        self.f0_std = float(stats["log_f0_std"])

    def forward(
        self,
        h_exp: torch.Tensor,
        pros_exp: torch.Tensor,
        rel_pos: torch.Tensor,
        log_dur_exp: torch.Tensor,
        y_prior_norm: torch.Tensor,
        style_id: torch.Tensor,
    ):
        svec = self.model.compute_style_vec(style_id, None, h_exp.size(0), h_exp.device)
        out = self.model.decode_frames(
            h_exp, pros_exp, rel_pos, log_dur_exp,
            y_prior_norm=y_prior_norm, style_vec=svec,
        )
        log_mel = out["mel_final"] * self.mel_std + self.mel_mean
        vuv_bin = (out["vuv_prob"] > self.vuv_thresh).to(h_exp.dtype)
        log_f0_clamped = torch.clamp(out["log_f0_pred"] * self.f0_std + self.f0_mean, 3.6, 6.4)
        f0_hz = torch.exp(log_f0_clamped) * vuv_bin
        return log_mel, f0_hz, vuv_bin


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ac-ckpt", type=Path, default=OUT_DIR / "acoustic_loop29_joint_micro.pt")
    parser.add_argument("--voc-ckpt", type=Path, default=OUT_DIR / "vocoder_loop29_joint_micro.pt")
    parser.add_argument("--export-dir", type=Path, default=OUT_DIR / "onnx_final_v3")
    parser.add_argument("--use-dur-prosody", action="store_true", default=True)
    parser.add_argument("--use-f0-fir-smooth", action="store_true", default=True)
    parser.add_argument("--vuv-thresh", type=float, default=0.5)
    args = parser.parse_args()

    args.export_dir.mkdir(parents=True, exist_ok=True)
    pack = torch.load(WORK_DIR / "kaze_feat_pack.pt", map_location="cpu", weights_only=False)
    stats = pack["stats"]
    fujisaki_params = json.loads((OUT_DIR / "fujisaki_params.json").read_text(encoding="utf-8"))

    # Save runtime config for Windows CPU inference
    runtime_cfg = {
        "log_f0_mean": float(stats["log_f0_mean"]),
        "log_f0_std": float(stats["log_f0_std"]),
        "fujisaki_params": fujisaki_params,
        "vuv_thresh": float(args.vuv_thresh),
        "default_style_id": 1,
    }
    (args.export_dir / "prosody_runtime_config.json").write_text(
        json.dumps(runtime_cfg, indent=2), encoding="utf-8"
    )

    model = KazeProsodyAcousticModel(
        vocab_size=VOCAB_SIZE,
        use_dense_prosody=True,
        use_pitch_first_adaln=True,
        use_fujisaki_prior=True,
        use_style_cond=True,
        use_f0_fir_smooth=args.use_f0_fir_smooth,
        use_dur_prosody=args.use_dur_prosody,
    ).eval()
    model.load_state_dict(torch.load(args.ac_ckpt, map_location="cpu", weights_only=True))

    enc = ProsodyEncoderONNX(model).eval()
    dec = ProsodyDecoderONNX(model, stats, vuv_thresh=args.vuv_thresh).eval()

    enc_path = args.export_dir / "acoustic_enc_fp32.onnx"
    torch.onnx.export(
        enc,
        (
            torch.randint(1, VOCAB_SIZE, (1, 32), dtype=torch.long),
            torch.randn(1, PROSODY_FEAT_DIM, 32),
            torch.ones(1, dtype=torch.long),
        ),
        str(enc_path),
        input_names=["phoneme_ids", "pros_feat", "style_id"],
        output_names=["h_enc", "log_dur"],
        dynamic_axes={
            "phoneme_ids": {1: "T_p"},
            "pros_feat": {2: "T_p"},
            "h_enc": {2: "T_p"},
            "log_dur": {1: "T_p"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    dec_path = args.export_dir / "acoustic_dec_fp32.onnx"
    torch.onnx.export(
        dec,
        (
            torch.randn(1, 128, 100),
            torch.randn(1, PROSODY_FEAT_DIM, 100),
            torch.rand(1, 1, 100),
            torch.rand(1, 1, 100),
            torch.randn(1, 1, 100),
            torch.ones(1, dtype=torch.long),
        ),
        str(dec_path),
        input_names=["h_exp", "pros_exp", "rel_pos", "log_dur_exp", "y_prior_norm", "style_id"],
        output_names=["log_mel", "f0_hz", "vuv"],
        dynamic_axes={
            "h_exp": {2: "T"},
            "pros_exp": {2: "T"},
            "rel_pos": {2: "T"},
            "log_dur_exp": {2: "T"},
            "y_prior_norm": {2: "T"},
            "log_mel": {2: "T"},
            "f0_hz": {2: "T"},
            "vuv": {2: "T"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    mel_pinv = torch.from_numpy(build_mel_pinv(build_mel_basis(), rcond=1e-4))
    voc = KazeVocoderMicro(mel_pinv=mel_pinv, dim=112, n_layers=4, amp_rank=40, phase_rank=48).eval()
    voc.reparameterize()
    voc.load_state_dict(torch.load(args.voc_ckpt, map_location="cpu", weights_only=True))
    voc_path = args.export_dir / "vocoder_micro_fp32.onnx"
    dummy_v = (
        torch.randn(1, 80, 100),
        torch.full((1, 1, 100), 200.0),
        torch.ones(1, 1, 100),
        torch.randn(1, 513, 100),
        torch.randn(1, 513, 100),
    )
    dyn_v = {k: {2: "T"} for k in ("log_mel", "f0", "vuv", "noise_re", "noise_im", "spec_re", "spec_im")}
    torch.onnx.export(
        voc,
        dummy_v,
        str(voc_path),
        input_names=["log_mel", "f0", "vuv", "noise_re", "noise_im"],
        output_names=["spec_re", "spec_im"],
        dynamic_axes=dyn_v,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    sz_enc = enc_path.stat().st_size / (1024 ** 2)
    sz_dec = dec_path.stat().st_size / (1024 ** 2)
    sz_voc = voc_path.stat().st_size / (1024 ** 2)
    print(f"Exported ONNX v3: enc={sz_enc:.3f}MB, dec={sz_dec:.3f}MB, voc={sz_voc:.3f}MB, TOTAL={sz_enc+sz_dec+sz_voc:.3f}MB", flush=True)


if __name__ == "__main__":
    main()
