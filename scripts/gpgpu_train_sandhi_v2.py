import os
"""Loop 12: Rich-Feature SandhiTCN-BiGRU-v2 with Focal Loss + Tokyo-Accent Hard Constraint.

Implements SA-4 research findings:
  - Input: Mora ID + POS ID + Word-Boundary (BOS/EOS) + Intra-Word Pos/RevPos/Len
  - Backbone: 4-layer Dilated DS-TCN (d=96, dilations=1,2,4,8) + 1-layer BiGRU (hidden=64)
  - Loss: Focal Loss (gamma=2.0, alpha=0.75) for sparse accent nucleus + BCE for AP/Rise
  - Inference: Tokyo-dialect hard constraint (at most 1 accent nucleus per accent phrase)
Trained strictly on ITA Train 382 utterances (zero Val leakage).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WORK_DIR = Path(os.environ.get("KAZE_WORK_DIR", "."))


class SandhiTCNBiGRUv2(nn.Module):
    def __init__(self, n_moras: int = 200, n_pos: int = 16, dim: int = 96):
        super().__init__()
        self.mora_emb = nn.Embedding(n_moras, 48, padding_idx=0)
        self.pos_emb = nn.Embedding(n_pos, 20, padding_idx=0)
        self.wpos_emb = nn.Embedding(8, 8)
        self.wrev_emb = nn.Embedding(8, 8)
        self.wlen_emb = nn.Embedding(9, 8)
        self.in_proj = nn.Conv1d(48 + 20 + 8 + 8 + 8 + 2, dim, kernel_size=1)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(dim, dim, kernel_size=5, padding=2 * d, dilation=d, groups=dim),
                nn.Conv1d(dim, dim * 2, kernel_size=1),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Conv1d(dim * 2, dim, kernel_size=1),
            )
            for d in (1, 2, 4, 8)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(4)])
        self.bigru = nn.GRU(dim, 64, num_layers=1, batch_first=True, bidirectional=True)
        self.out_proj = nn.Linear(128, 3)  # [is_nuc, is_ap, is_rise]

    def forward(
        self,
        mora_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        is_bos_w: torch.Tensor,
        is_eos_w: torch.Tensor,
        w_pos: torch.Tensor,
        w_rev: torch.Tensor,
        w_len: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([
            self.mora_emb(mora_ids),
            self.pos_emb(pos_ids),
            self.wpos_emb(w_pos),
            self.wrev_emb(w_rev),
            self.wlen_emb(w_len),
            is_bos_w.unsqueeze(-1).float(),
            is_eos_w.unsqueeze(-1).float(),
        ], dim=-1).transpose(1, 2)  # [B, 94, T]
        h = self.in_proj(x)
        for blk, norm in zip(self.blocks, self.norms):
            h = h + blk(norm(h.transpose(1, 2)).transpose(1, 2))
        h_seq, _ = self.bigru(h.transpose(1, 2))  # [B, T, 128]
        return self.out_proj(h_seq).transpose(1, 2)  # [B, 3, T]


def focal_bce_with_logits(logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.75, gamma: float = 2.0) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = torch.exp(-bce)
    w = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    return w * ((1.0 - pt) ** gamma) * bce


def decode_tokyo_constrained(probs: np.ndarray, nuc_th: float = 0.45, ap_th: float = 0.45):
    """Enforce Tokyo-dialect constraint: at most 1 nucleus per accent phrase (argmax inside phrase if >= nuc_th)."""
    T = probs.shape[1]
    ap_pred = (probs[1] > ap_th).astype(np.int32)
    nuc_pred = np.zeros(T, dtype=np.int32)
    start = 0
    for i in range(T):
        if ap_pred[i] == 1 or i == T - 1:
            seg = probs[0, start : i + 1]
            best_j = int(np.argmax(seg))
            if seg[best_j] >= nuc_th:
                nuc_pred[start + best_j] = 1
            start = i + 1
    return nuc_pred, ap_pred


def main():
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = json.loads((WORK_DIR / "g2p_v2_dataset.json").read_text(encoding="utf-8"))

    def to_tensors(rows):
        res = []
        for r in rows:
            if not r["mora_ids"]:
                continue
            res.append((
                torch.tensor(r["mora_ids"], dtype=torch.long),
                torch.tensor(r["pos_ids"], dtype=torch.long),
                torch.tensor(r["is_bos_w"], dtype=torch.long),
                torch.tensor(r["is_eos_w"], dtype=torch.long),
                torch.tensor(r["w_pos"], dtype=torch.long),
                torch.tensor(r["w_rev"], dtype=torch.long),
                torch.tensor(r["w_len"], dtype=torch.long),
                torch.tensor(r["y"], dtype=torch.float32),
            ))
        return res

    tr = to_tensors(ds["train"])
    va = to_tensors(ds["val"])
    model = SandhiTCNBiGRUv2(n_moras=max(200, len(ds["mora_vocab"]) + 10), n_pos=16, dim=96).to(device)
    print(f"SandhiTCNBiGRUv2 params: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.03)
    n_epochs = 90
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=1e-4)
    rng = np.random.default_rng(42)

    best_score = 0.0
    best_metrics = {}
    out_pt = WORK_DIR / "sandhi_tcn_v2_best.pt"

    for ep in range(1, n_epochs + 1):
        model.train()
        order = rng.permutation(len(tr))
        for s in range(0, len(order), 16):
            batch = [tr[int(i)] for i in order[s : s + 16]]
            B = len(batch)
            Lmax = max(len(x[0]) for x in batch)
            m_b = torch.zeros((B, Lmax), dtype=torch.long, device=device)
            p_b = torch.zeros((B, Lmax), dtype=torch.long, device=device)
            b_b = torch.zeros((B, Lmax), dtype=torch.long, device=device)
            e_b = torch.zeros((B, Lmax), dtype=torch.long, device=device)
            wp_b = torch.zeros((B, Lmax), dtype=torch.long, device=device)
            wr_b = torch.zeros((B, Lmax), dtype=torch.long, device=device)
            wl_b = torch.zeros((B, Lmax), dtype=torch.long, device=device)
            y_b = torch.zeros((B, 3, Lmax), dtype=torch.float32, device=device)
            mk = torch.zeros((B, Lmax), dtype=torch.float32, device=device)
            for j, item in enumerate(batch):
                L = len(item[0])
                m_b[j, :L] = item[0]; p_b[j, :L] = item[1]; b_b[j, :L] = item[2]; e_b[j, :L] = item[3]
                wp_b[j, :L] = item[4]; wr_b[j, :L] = item[5]; wl_b[j, :L] = item[6]
                y_b[j, :, :L] = item[7]; mk[j, :L] = 1.0
            logits = model(m_b, p_b, b_b, e_b, wp_b, wr_b, wl_b)
            l_nuc = (focal_bce_with_logits(logits[:, 0, :], y_b[:, 0, :], alpha=0.75, gamma=2.0) * mk).sum() / mk.sum().clamp(min=1.0)
            l_ap = (focal_bce_with_logits(logits[:, 1, :], y_b[:, 1, :], alpha=0.70, gamma=1.5) * mk).sum() / mk.sum().clamp(min=1.0)
            l_ri = (focal_bce_with_logits(logits[:, 2, :], y_b[:, 2, :], alpha=0.65, gamma=1.5) * mk).sum() / mk.sum().clamp(min=1.0)
            loss = 1.5 * l_nuc + 1.0 * l_ap + 0.8 * l_ri
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if ep % 10 == 0:
            model.eval()
            tp_n = fp_n = fn_n = tp_a = fp_a = fn_a = 0
            with torch.no_grad():
                for item in va:
                    logits = model(*[x.unsqueeze(0).to(device) for x in item[:7]]).squeeze(0).cpu()
                    probs = torch.sigmoid(logits).numpy()
                    nuc_p, ap_p = decode_tokyo_constrained(probs, nuc_th=0.45, ap_th=0.45)
                    gt = item[7].int().numpy()
                    tp_n += int(((nuc_p == 1) & (gt[0] == 1)).sum()); fp_n += int(((nuc_p == 1) & (gt[0] == 0)).sum()); fn_n += int(((nuc_p == 0) & (gt[0] == 1)).sum())
                    tp_a += int(((ap_p == 1) & (gt[1] == 1)).sum()); fp_a += int(((ap_p == 1) & (gt[1] == 0)).sum()); fn_a += int(((ap_p == 0) & (gt[1] == 1)).sum())
            f1_n = 2 * tp_n / max(1, 2 * tp_n + fp_n + fn_n)
            f1_a = 2 * tp_a / max(1, 2 * tp_a + fp_a + fn_a)
            score = 0.5 * (f1_n + f1_a)
            if score > best_score:
                best_score = score
                best_metrics = {"nuc_f1": round(f1_n, 4), "ap_f1": round(f1_a, 4), "ep": ep}
                torch.save(model.state_dict(), out_pt)
            print(f"[Loop12 SandhiTCNBiGRUv2 Ep {ep:2d}] Val NucF1={f1_n:.4f} AP_F1={f1_a:.4f} (best={best_metrics})", flush=True)

    print(f"DONE! Best Val: {best_metrics}", flush=True)


if __name__ == "__main__":
    main()
