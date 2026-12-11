"""Loop 6: Train 150K-param Dilated Pure-TCN Accent Sandhi Predictor distilled from pyopenjtalk, export ONNX, and evaluate on ITA 42 Held-out."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pyopenjtalk
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/content")
from kazetts.g2p import text_to_phonemes_openjtalk

DATA_DIR = Path("/content/ita_24k")
OUT_DIR = Path("/content/checkpoints/g2p")
PROSODY_SYMS = {"^", "$", "?", "#", "[", "]", "_"}
VOWELS_AND_SPECIAL = {"a", "i", "u", "e", "o", "A", "I", "U", "E", "O", "N", "cl"}


def extract_mora_features_and_targets(text: str):
    """Align pyopenjtalk fullcontext labels into mora-level features + (is_nuc, is_ap, is_rise) targets."""
    labels = pyopenjtalk.extract_fullcontext(text)
    # Build mora sequence from fullcontext
    import re
    re_p3 = re.compile(r"-([^\+]+)\+")
    re_a1 = re.compile(r"/A:([0-9\-]+)\+")
    re_a2 = re.compile(r"\+([0-9]+)\+")
    re_a3 = re.compile(r"\+([0-9]+)/")

    moras = []
    cur_cons = ""
    n = len(labels)
    for i, lab in enumerate(labels):
        m = re_p3.search(lab)
        if not m:
            continue
        p3 = m.group(1)
        if p3 == "sil":
            continue
        if p3 == "pau":
            moras.append(("_", 0, 0, 0))
            cur_cons = ""
            continue
        if p3 in VOWELS_AND_SPECIAL:
            mora_str = cur_cons + p3.lower()
            cur_cons = ""
            a1 = int(re_a1.search(lab).group(1)) if re_a1.search(lab) else -50
            a2 = int(re_a2.search(lab).group(1)) if re_a2.search(lab) else -50
            a3 = int(re_a3.search(lab).group(1)) if re_a3.search(lab) else -50
            a2_next = int(re_a2.search(labels[i + 1]).group(1)) if (i + 1 < n and re_a2.search(labels[i + 1])) else -50
            is_nuc = 1 if (a1 == 0 and a2_next == a2 + 1) else 0
            is_ap = 1 if (a3 == 1 and a2_next == 1) else 0
            is_rise = 1 if (a2 == 1 and a2_next == 2 and a1 != 0) else 0
            moras.append((mora_str, is_nuc, is_ap, is_rise))
        else:
            cur_cons = p3
    return moras


class SandhiTCN(nn.Module):
    """4-layer Dilated Depthwise-Separable Pure-TCN (~120K params) for Japanese Accent Sandhi."""

    def __init__(self, n_moras: int = 160, dim: int = 96):
        super().__init__()
        self.emb = nn.Embedding(n_moras, dim, padding_idx=0)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(dim, dim, kernel_size=5, padding=2 * d, dilation=d, groups=dim),
                nn.Conv1d(dim, dim * 2, kernel_size=1),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Conv1d(dim * 2, dim, kernel_size=1),
            )
            for d in (1, 2, 4, 8)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(4)])
        self.head = nn.Conv1d(dim, 3, kernel_size=1)  # [is_nuc, is_ap, is_rise]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T_m]
        h = self.emb(x).transpose(1, 2)  # [B, C, T_m]
        for blk, norm in zip(self.blocks, self.norms):
            h = h + blk(norm(h.transpose(1, 2)).transpose(1, 2))
        return self.head(h)  # [B, 3, T_m]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_rows = [json.loads(l) for l in (DATA_DIR / "metadata_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in (DATA_DIR / "metadata_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    mora_vocab = {"<pad>": 0, "<unk>": 1}
    train_data = []
    for r in train_rows:
        ms = extract_mora_features_and_targets(r["text"])
        if not ms:
            continue
        ids = []
        y = []
        for m_str, nuc, ap, rise in ms:
            if m_str not in mora_vocab:
                mora_vocab[m_str] = len(mora_vocab)
            ids.append(mora_vocab[m_str])
            y.append([nuc, ap, rise])
        train_data.append((torch.tensor(ids, dtype=torch.long), torch.tensor(y, dtype=torch.float32).T))

    val_data = []
    for r in val_rows:
        ms = extract_mora_features_and_targets(r["text"])
        ids = [mora_vocab.get(m_str, 1) for m_str, _, _, _ in ms]
        y = [[nuc, ap, rise] for _, nuc, ap, rise in ms]
        val_data.append((torch.tensor(ids, dtype=torch.long), torch.tensor(y, dtype=torch.float32).T))

    model = SandhiTCN(n_moras=max(180, len(mora_vocab) + 10), dim=96).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"SandhiTCN params: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    pos_weight = torch.tensor([3.0, 3.0, 2.0], device=device).view(1, 3, 1)

    best_f1 = 0.0
    for ep in range(1, 61):
        model.train()
        np.random.shuffle(train_data)
        for i in range(0, len(train_data), 16):
            batch = train_data[i : i + 16]
            max_l = max(len(x[0]) for x in batch)
            bx = torch.zeros((len(batch), max_l), dtype=torch.long, device=device)
            by = torch.zeros((len(batch), 3, max_l), dtype=torch.float32, device=device)
            bm = torch.zeros((len(batch), 1, max_l), dtype=torch.float32, device=device)
            for j, (ix, iy) in enumerate(batch):
                L = len(ix)
                bx[j, :L] = ix.to(device)
                by[j, :, :L] = iy.to(device)
                bm[j, 0, :L] = 1.0
            logits = model(bx)
            loss = (F.binary_cross_entropy_with_logits(logits, by, pos_weight=pos_weight, reduction="none") * bm).sum() / (bm.sum() * 3.0)
            opt.zero_grad()
            loss.backward()
            opt.step()

        if ep % 10 == 0:
            model.eval()
            tp = fp = fn = 0
            with torch.no_grad():
                for ix, iy in val_data:
                    logits = model(ix.unsqueeze(0).to(device)).squeeze(0).cpu()
                    pred_nuc = (torch.sigmoid(logits[0]) > 0.5).int()
                    gt_nuc = iy[0].int()
                    tp += int(((pred_nuc == 1) & (gt_nuc == 1)).sum())
                    fp += int(((pred_nuc == 1) & (gt_nuc == 0)).sum())
                    fn += int(((pred_nuc == 0) & (gt_nuc == 1)).sum())
            f1 = 2 * tp / max(1, 2 * tp + fp + fn)
            if f1 > best_f1:
                best_f1 = f1
                torch.save(model.state_dict(), OUT_DIR / "sandhi_tcn_best.pt")
            print(f"[Loop6 SandhiTCN Ep {ep:2d}] Val Nucleus F1 = {f1:.4f} (best={best_f1:.4f})")

    model.load_state_dict(torch.load(OUT_DIR / "sandhi_tcn_best.pt", map_location="cpu"))
    model = model.cpu().eval()
    dummy = torch.randint(1, 50, (1, 32), dtype=torch.long)
    onnx_p = OUT_DIR / "sandhi_tcn_fp32.onnx"
    torch.onnx.export(
        model, (dummy,), str(onnx_p),
        input_names=["mora_ids"], output_names=["sandhi_logits"],
        dynamic_axes={"mora_ids": {1: "T_m"}, "sandhi_logits": {2: "T_m"}},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    (OUT_DIR / "mora_vocab.json").write_text(json.dumps(mora_vocab, ensure_ascii=False), encoding="utf-8")
    print(f"Exported {onnx_p} ({onnx_p.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
