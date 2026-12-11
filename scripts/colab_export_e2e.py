"""Export NanoConv-JA-1M to ONNX (Encoder+Dur & FrameDecoder+Vocoder) with zero Python loops in ONNX."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/content")
from kazetts.acoustic import NanoConvAcousticModel
from kazetts.g2p import VOCAB_SIZE

DATA_DIR = Path("/content/ita_24k")
OUT_DIR = Path("/content/checkpoints/acoustic")


class AcousticEncoderONNX(nn.Module):
    def __init__(self, model: NanoConvAcousticModel):
        super().__init__()
        self.emb = model.emb
        self.emb_norm = model.emb_norm
        self.encoder = model.encoder
        self.enc_out_norm = model.enc_out_norm
        self.dur_pred = model.dur_pred

    def forward(self, phoneme_ids: torch.Tensor):
        x = self.emb_norm(self.emb(phoneme_ids).transpose(1, 2))
        for blk in self.encoder:
            x = blk(x)
        h_enc = self.enc_out_norm(x)
        log_dur = self.dur_pred(h_enc).squeeze(1)  # [B, T_p]
        return h_enc, log_dur


class AcousticDecoderONNX(nn.Module):
    def __init__(self, model: NanoConvAcousticModel, stats: dict):
        super().__init__()
        self.pos_proj = model.pos_proj
        self.f0_pred = model.f0_pred
        self.energy_pred = model.energy_pred
        self.f0_cond_proj = model.f0_cond_proj
        self.energy_cond_proj = model.energy_cond_proj
        self.dec_in = model.dec_in
        self.dec_stem = model.dec_stem
        self.down_dw = model.down_dw
        self.down_pw = model.down_pw
        self.down_norm = model.down_norm
        self.bottleneck = model.bottleneck
        self.up_pw = model.up_pw
        self.dec_refine = model.dec_refine
        self.dec_out_norm = model.dec_out_norm
        self.mel_head = model.mel_head
        self.postnet = model.postnet

        self.register_buffer("mel_mean", torch.tensor(stats["mel_mean"], dtype=torch.float32).view(1, 80, 1))
        self.register_buffer("mel_std", torch.tensor(stats["mel_std"], dtype=torch.float32).view(1, 80, 1))
        self.f0_mean = float(stats["log_f0_mean"])
        self.f0_std = float(stats["log_f0_std"])

    def forward(self, h_exp: torch.Tensor, rel_pos: torch.Tensor, log_dur_exp: torch.Tensor):
        # h_exp: [B, 128, T], rel_pos: [B, 1, T], log_dur_exp: [B, 1, T]
        x = h_exp + self.pos_proj(torch.cat([rel_pos, log_dur_exp], dim=1))
        f0_out = self.f0_pred(x)
        log_f0_norm = f0_out[:, 0:1, :]
        vuv_prob = torch.sigmoid(f0_out[:, 1:2, :])
        vuv_bin = (vuv_prob > 0.5).to(x.dtype)
        en_norm = self.energy_pred(x)

        h_dec_in = x + self.f0_cond_proj(torch.cat([log_f0_norm, vuv_bin], dim=1)) + self.energy_cond_proj(en_norm)
        T = h_dec_in.shape[-1]
        pad_t = T % 2
        if pad_t != 0:
            h_dec_in = F.pad(h_dec_in, (0, 1), mode="replicate")

        hd = self.dec_stem(self.dec_in(h_dec_in))
        h_skip = hd
        hb = self.down_norm(self.down_pw(self.down_dw(hd)))
        for blk in self.bottleneck:
            hb = blk(hb)
        hu = self.up_pw(hb)
        B_u, C2, T2 = hu.shape
        hu = hu.view(B_u, C2 // 2, 2, T2).permute(0, 1, 3, 2).reshape(B_u, C2 // 2, T2 * 2)
        hr = self.dec_refine(hu + h_skip)
        if pad_t != 0:
            hr = hr[:, :, :T]

        mel_coarse = self.mel_head(self.dec_out_norm(hr))
        mel_norm = mel_coarse + self.postnet(mel_coarse)
        log_mel = mel_norm * self.mel_std + self.mel_mean
        f0_hz = torch.exp(log_f0_norm * self.f0_std + self.f0_mean) * vuv_bin
        return log_mel, f0_hz, vuv_bin


def main():
    stats = json.loads((DATA_DIR / "stats.json").read_text(encoding="utf-8"))
    model = NanoConvAcousticModel(vocab_size=VOCAB_SIZE)
    model.load_state_dict(torch.load(OUT_DIR / "acoustic_best.pt", map_location="cpu"))
    model.eval()

    enc = AcousticEncoderONNX(model).eval()
    dec = AcousticDecoderONNX(model, stats).eval()

    d_ph = torch.randint(1, VOCAB_SIZE, (1, 32), dtype=torch.long)
    enc_onnx = OUT_DIR / "acoustic_enc_fp32.onnx"
    torch.onnx.export(
        enc, (d_ph,), str(enc_onnx),
        input_names=["phoneme_ids"],
        output_names=["h_enc", "log_dur"],
        dynamic_axes={"phoneme_ids": {1: "T_p"}, "h_enc": {2: "T_p"}, "log_dur": {1: "T_p"}},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )

    T_f = 100
    d_hexp = torch.randn(1, 128, T_f)
    d_rpos = torch.rand(1, 1, T_f)
    d_ldur = torch.rand(1, 1, T_f)
    dec_onnx = OUT_DIR / "acoustic_dec_fp32.onnx"
    torch.onnx.export(
        dec, (d_hexp, d_rpos, d_ldur), str(dec_onnx),
        input_names=["h_exp", "rel_pos", "log_dur_exp"],
        output_names=["log_mel", "f0_hz", "vuv"],
        dynamic_axes={
            "h_exp": {2: "T"}, "rel_pos": {2: "T"}, "log_dur_exp": {2: "T"},
            "log_mel": {2: "T"}, "f0_hz": {2: "T"}, "vuv": {2: "T"},
        },
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    print(f"Exported: {enc_onnx} ({enc_onnx.stat().st_size/(1024**2):.2f} MB), {dec_onnx} ({dec_onnx.stat().st_size/(1024**2):.2f} MB)")


if __name__ == "__main__":
    main()
