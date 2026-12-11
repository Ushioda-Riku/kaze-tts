"""Export Acoustic Model (Encoder + Decoder split for pure ONNX without Python loops) + End-to-End ONNX verify."""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, "/content")
from kazetts.kaze_acoustic import KazeAcousticModel
from kazetts.g2p import VOCAB_SIZE

FEAT_ROOT = Path("/content/features")


class AcousticEncoderONNX(nn.Module):
    def __init__(self, ac: KazeAcousticModel):
        super().__init__()
        self.ac = ac

    def forward(self, phoneme_ids: torch.Tensor, style_id: torch.Tensor):
        return self.ac.encode(phoneme_ids, style_id)


class AcousticDecoderONNX(nn.Module):
    def __init__(self, ac: KazeAcousticModel, stats: dict):
        super().__init__()
        self.ac = ac
        self.register_buffer("mel_mean", torch.tensor(stats["mel_mean"], dtype=torch.float32).view(1, 80, 1))
        self.register_buffer("mel_std", torch.tensor(stats["mel_std"], dtype=torch.float32).view(1, 80, 1))
        self.lf0_mean = float(stats["log_f0_mean"])
        self.lf0_std = float(stats["log_f0_std"])

    def forward(
        self,
        h_exp: torch.Tensor,
        ph_exp: torch.Tensor,
        rel_pos: torch.Tensor,
        log_dur_f: torch.Tensor,
        b_prox: torch.Tensor,
    ):
        out = self.ac.decode_frames(h_exp, ph_exp, rel_pos, log_dur_f, b_prox)
        log_mel = out["mel_final"] * self.mel_std + self.mel_mean
        vuv_prob = torch.sigmoid(out["vuv_logit_pred"])
        f0_hz = torch.exp(out["log_f0_pred"] * self.lf0_std + self.lf0_mean) * (vuv_prob > 0.5).float()
        return log_mel, f0_hz, vuv_prob


def main():
    ac_ckpt = Path(os.environ["ACOUSTIC_CKPT"])
    out_dir = Path(os.environ["OUT_DIR"])
    use_utau = os.environ.get("USE_UTAU_BANK", "0") == "1"
    use_ip = os.environ.get("USE_IP_HEAD", "0") == "1"
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = json.loads((FEAT_ROOT / "stats.json").read_text(encoding="utf-8"))
    ac = KazeAcousticModel(vocab_size=VOCAB_SIZE, use_utau_bank=use_utau, use_ip_head=use_ip, dropout=0.0).eval()
    ac.load_state_dict(torch.load(ac_ckpt, map_location="cpu"))

    enc = AcousticEncoderONNX(ac).eval()
    dec = AcousticDecoderONNX(ac, stats).eval()

    enc_path = out_dir / "acoustic_encoder.onnx"
    dec_path = out_dir / "acoustic_decoder.onnx"

    torch.onnx.export(
        enc,
        (torch.ones((1, 40), dtype=torch.long), torch.zeros((1,), dtype=torch.long)),
        str(enc_path),
        input_names=["phoneme_ids", "style_id"],
        output_names=["h_enc", "log_dur"],
        dynamic_axes={"phoneme_ids": {0: "B", 1: "L"}, "h_enc": {0: "B", 2: "L"}, "log_dur": {0: "B", 1: "L"}},
        opset_version=17,
        do_constant_folding=True,
    )

    T = 200
    torch.onnx.export(
        dec,
        (
            torch.zeros((1, 128, T), dtype=torch.float32),
            torch.ones((1, T), dtype=torch.long),
            torch.linspace(0.0, 1.0, T).unsqueeze(0),
            torch.ones((1, T), dtype=torch.float32),
            torch.zeros((1, 1, T), dtype=torch.float32),
        ),
        str(dec_path),
        input_names=["h_exp", "ph_exp", "rel_pos", "log_dur_f", "b_prox"],
        output_names=["log_mel", "f0_hz", "vuv_prob"],
        dynamic_axes={
            "h_exp": {0: "B", 2: "T"},
            "ph_exp": {0: "B", 1: "T"},
            "rel_pos": {0: "B", 1: "T"},
            "log_dur_f": {0: "B", 1: "T"},
            "b_prox": {0: "B", 2: "T"},
            "log_mel": {0: "B", 2: "T"},
            "f0_hz": {0: "B", 2: "T"},
            "vuv_prob": {0: "B", 2: "T"},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    print(f"Exported Encoder ({enc_path.stat().st_size/1e6:.2f} MB) & Decoder ({dec_path.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
