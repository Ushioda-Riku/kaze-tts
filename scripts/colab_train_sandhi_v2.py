"""Loop 12: Train Rich-Feature SandhiTCN-v2 (~180K params, <750KB ONNX) on Colab GPU from Sudachi features."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SandhiTCNv2(nn.Module):
    """Rich-Feature 4-layer Dilated Pure-TCN (Mora + POS + WordBoundary + IntraWordPos) for Japanese Accent Sandhi."""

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
                nn.Dropout(0.20),
                nn.Conv1d(dim * 2, dim, kernel_size=1),
            )
            for d in (1, 2, 4, 8)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(4)])
        self.head = nn.Conv1d(dim, 3, kernel_size=1)  # [is_nuc, is_ap, is_rise]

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
        return self.head(h)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = json.loads(Path("/content/g2p_v2_dataset.json").read_text(encoding="utf-8"))
    out_dir = Path("/content/checkpoints/g2p_v2")
    out_dir.mkdir(parents=True, exist_ok=True)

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
    model = SandhiTCNv2(n_moras=max(200, len(ds["mora_vocab"]) + 10), n_pos=16, dim=96).to(device)
    print(f"SandhiTCNv2 params: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80, eta_min=1e-4)
    pos_weight = torch.tensor([2.5, 2.0, 1.8], device=device).view(1, 3, 1)

    best_score = 0.0
    rng = np.random.default_rng(42)
    for ep in range(1, 81):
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
            mk = torch.zeros((B, 1, Lmax), dtype=torch.float32, device=device)
            for j, item in enumerate(batch):
                L = len(item[0])
                m_b[j, :L] = item[0]; p_b[j, :L] = item[1]; b_b[j, :L] = item[2]; e_b[j, :L] = item[3]
                wp_b[j, :L] = item[4]; wr_b[j, :L] = item[5]; wl_b[j, :L] = item[6]
                y_b[j, :, :L] = item[7]; mk[j, 0, :L] = 1.0
            logits = model(m_b, p_b, b_b, e_b, wp_b, wr_b, wl_b)
            loss = (F.binary_cross_entropy_with_logits(logits, y_b, pos_weight=pos_weight, reduction="none") * mk).sum() / (mk.sum() * 3.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        if ep % 10 == 0:
            model.eval()
            tp_n = fp_n = fn_n = tp_a = fp_a = fn_a = 0
            with torch.no_grad():
                for item in va:
                    logits = model(*[x.unsqueeze(0).to(device) for x in item[:7]]).squeeze(0).cpu()
                    pr = (torch.sigmoid(logits) > 0.5).int()
                    gt = item[7].int()
                    tp_n += int(((pr[0] == 1) & (gt[0] == 1)).sum()); fp_n += int(((pr[0] == 1) & (gt[0] == 0)).sum()); fn_n += int(((pr[0] == 0) & (gt[0] == 1)).sum())
                    tp_a += int(((pr[1] == 1) & (gt[1] == 1)).sum()); fp_a += int(((pr[1] == 1) & (gt[1] == 0)).sum()); fn_a += int(((pr[1] == 0) & (gt[1] == 1)).sum())
            f1_n = 2 * tp_n / max(1, 2 * tp_n + fp_n + fn_n)
            f1_a = 2 * tp_a / max(1, 2 * tp_a + fp_a + fn_a)
            score = 0.5 * (f1_n + f1_a)
            if score > best_score:
                best_score = score
                torch.save(model.state_dict(), out_dir / "sandhi_tcn_v2_best.pt")
            print(f"[Loop12 SandhiTCNv2 Ep {ep:2d}] Val NucF1={f1_n:.4f} AP_F1={f1_a:.4f} (best_avg={best_score:.4f})", flush=True)

    model.load_state_dict(torch.load(out_dir / "sandhi_tcn_v2_best.pt", map_location="cpu"))
    model = model.cpu().eval()
    L = 32
    dummy = (
        torch.randint(1, 50, (1, L), dtype=torch.long),
        torch.randint(1, 10, (1, L), dtype=torch.long),
        torch.randint(0, 2, (1, L), dtype=torch.long),
        torch.randint(0, 2, (1, L), dtype=torch.long),
        torch.randint(0, 8, (1, L), dtype=torch.long),
        torch.randint(0, 8, (1, L), dtype=torch.long),
        torch.randint(1, 9, (1, L), dtype=torch.long),
    )
    in_names = ["mora_ids", "pos_ids", "is_bos_w", "is_eos_w", "w_pos", "w_rev", "w_len"]
    dyn = {k: {1: "T_m"} for k in in_names}
    dyn["sandhi_logits"] = {2: "T_m"}
    onnx_p = out_dir / "sandhi_tcn_v2_fp32.onnx"
    torch.onnx.export(
        model, dummy, str(onnx_p),
        input_names=in_names, output_names=["sandhi_logits"],
        dynamic_axes=dyn, opset_version=17, do_constant_folding=True, dynamo=False,
    )
    print(f"Exported {onnx_p} ({onnx_p.stat().st_size/1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
