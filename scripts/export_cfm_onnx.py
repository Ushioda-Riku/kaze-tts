"""Export NanoConvCFMModel (Loop 19/20) to ONNX (Encoder, Adaptor, VelocityEstimator) with zero Python loops."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, "/content")
from kazetts.acoustic_cfm import NanoConvCFMModel
from kazetts.g2p import VOCAB_SIZE


class CFMEncoderONNX(nn.Module):
    def __init__(self, m: NanoConvCFMModel):
        super().__init__()
        self.emb = m.emb
        self.style_emb = m.style_emb
        self.emb_norm = m.emb_norm
        self.encoder = m.encoder
        self.enc_out_norm = m.enc_out_norm
        self.dur_pred = m.dur_pred

    def forward(self, phoneme_ids: torch.Tensor, style_ids: torch.Tensor):
        st = self.style_emb(style_ids).unsqueeze(-1)
        x = self.emb_norm(self.emb(phoneme_ids).transpose(1, 2) + st)
        for blk in self.encoder:
            x = blk(x)
        h_enc = self.enc_out_norm(x)
        log_dur = self.dur_pred(h_enc).squeeze(1)
        return h_enc, log_dur


class CFMAdaptorONNX(nn.Module):
    def __init__(self, m: NanoConvCFMModel, stats: dict):
        super().__init__()
        self.pos_proj = m.pos_proj
        self.f0_pred = m.f0_pred
        self.energy_pred = m.energy_pred
        self.f0_cond_proj = m.f0_cond_proj
        self.energy_cond_proj = m.energy_cond_proj
        self.prior_mel_head = m.prior_mel_head
        self.f0_mean = float(stats["log_f0_mean"])
        self.f0_std = float(stats["log_f0_std"])

    def forward(self, h_exp: torch.Tensor, rel_pos: torch.Tensor, log_dur_exp: torch.Tensor):
        h = h_exp + self.pos_proj(torch.cat([rel_pos, log_dur_exp], dim=1))
        f0_out = self.f0_pred(h)
        log_f0_norm = f0_out[:, 0:1, :]
        vuv_bin = (torch.sigmoid(f0_out[:, 1:2, :]) > 0.5).to(h.dtype)
        en_norm = self.energy_pred(h)
        h_cond = h + self.f0_cond_proj(torch.cat([log_f0_norm, vuv_bin], dim=1)) + self.energy_cond_proj(en_norm)
        mu_mel = self.prior_mel_head(h_cond)
        f0_hz = torch.exp(log_f0_norm * self.f0_std + self.f0_mean) * vuv_bin
        return mu_mel, h_cond, f0_hz, vuv_bin


class CFMVelocityONNX(nn.Module):
    def __init__(self, m: NanoConvCFMModel, stats: dict):
        super().__init__()
        self.m = m
        self.register_buffer("mel_mean", torch.tensor(stats["mel_mean"], dtype=torch.float32).view(1, 80, 1))
        self.register_buffer("mel_std", torch.tensor(stats["mel_std"], dtype=torch.float32).view(1, 80, 1))

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, mu_mel: torch.Tensor, h_cond: torch.Tensor):
        vel, _ = self.m.forward_velocity(x_t, t, mu_mel, h_cond)
        return vel


def export_cfm_onnx(ckpt_pt: Path, stats_json: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = json.loads(stats_json.read_text(encoding="utf-8"))
    model = NanoConvCFMModel(vocab_size=VOCAB_SIZE, dropout=0.20)
    model.load_state_dict(torch.load(ckpt_pt, map_location="cpu"))
    model.eval()

    enc = CFMEncoderONNX(model).eval()
    adp = CFMAdaptorONNX(model, stats).eval()
    vel = CFMVelocityONNX(model, stats).eval()

    torch.onnx.export(
        enc,
        (torch.randint(1, VOCAB_SIZE, (1, 32), dtype=torch.long), torch.zeros(1, dtype=torch.long)),
        str(out_dir / "cfm_enc_fp32.onnx"),
        input_names=["phoneme_ids", "style_ids"],
        output_names=["h_enc", "log_dur"],
        dynamic_axes={"phoneme_ids": {1: "T_p"}, "h_enc": {2: "T_p"}, "log_dur": {1: "T_p"}},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    torch.onnx.export(
        adp,
        (torch.randn(1, 128, 100), torch.rand(1, 1, 100), torch.rand(1, 1, 100)),
        str(out_dir / "cfm_adp_fp32.onnx"),
        input_names=["h_exp", "rel_pos", "log_dur_exp"],
        output_names=["mu_mel", "h_cond", "f0_hz", "vuv"],
        dynamic_axes={
            "h_exp": {2: "T"}, "rel_pos": {2: "T"}, "log_dur_exp": {2: "T"},
            "mu_mel": {2: "T"}, "h_cond": {2: "T"}, "f0_hz": {2: "T"}, "vuv": {2: "T"},
        },
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    torch.onnx.export(
        vel,
        (torch.randn(1, 80, 100), torch.tensor([0.5]), torch.randn(1, 80, 100), torch.randn(1, 128, 100)),
        str(out_dir / "cfm_vel_fp32.onnx"),
        input_names=["x_t", "t", "mu_mel", "h_cond"],
        output_names=["vel"],
        dynamic_axes={"x_t": {2: "T"}, "mu_mel": {2: "T"}, "h_cond": {2: "T"}, "vel": {2: "T"}},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    print("Exported CFM ONNX suite to", out_dir, flush=True)


if __name__ == "__main__":
    export_cfm_onnx(Path("/content/loop20_eval/checkpoints/acoustic_cfm_loop19_best.pt"), Path("/content/ita_24k/stats.json"), Path("/content/loop20_eval"))
