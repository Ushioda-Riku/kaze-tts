import os
"""Loop 14: SandhiTCNBiGRUv3 with Compressed Lexical Accent (a_lex) + Lexicon Dropout (20%) + Tokyo-Accent Constraint."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WORK_DIR = Path(os.environ.get("KAZE_WORK_DIR", "."))


class SandhiTCNBiGRUv3(nn.Module):
    def __init__(self, n_moras: int = 200, n_pos: int = 16, dim: int = 96):
        super().__init__()
        self.mora_emb = nn.Embedding(n_moras, 40, padding_idx=0)
        self.pos_emb = nn.Embedding(n_pos, 16, padding_idx=0)
        self.alex_emb = nn.Embedding(16, 16)  # 0..7=a_lex, 15=unknown
        self.wpos_emb = nn.Embedding(8, 8)
        self.wrev_emb = nn.Embedding(8, 8)
        self.wlen_emb = nn.Embedding(9, 8)
        # +3 binary flags: is_bos_w, is_eos_w, is_lex_nuc_pos (w_pos + 1 == a_lex)
        self.in_proj = nn.Conv1d(40 + 16 + 16 + 8 + 8 + 8 + 3, dim, kernel_size=1)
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
        self.out_proj = nn.Linear(128, 3)

    def forward(
        self,
        mora_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        a_lex: torch.Tensor,
        is_bos_w: torch.Tensor,
        is_eos_w: torch.Tensor,
        w_pos: torch.Tensor,
        w_rev: torch.Tensor,
        w_len: torch.Tensor,
    ) -> torch.Tensor:
        is_lex_nuc = ((a_lex > 0) & (a_lex < 8) & ((w_pos + 1) == a_lex)).float()
        x = torch.cat([
            self.mora_emb(mora_ids),
            self.pos_emb(pos_ids),
            self.alex_emb(a_lex),
            self.wpos_emb(w_pos),
            self.wrev_emb(w_rev),
            self.wlen_emb(w_len),
            is_bos_w.unsqueeze(-1).float(),
            is_eos_w.unsqueeze(-1).float(),
            is_lex_nuc.unsqueeze(-1),
        ], dim=-1).transpose(1, 2)
        h = self.in_proj(x)
        for blk, norm in zip(self.blocks, self.norms):
            h = h + blk(norm(h.transpose(1, 2)).transpose(1, 2))
        h_seq, _ = self.bigru(h.transpose(1, 2))
        return self.out_proj(h_seq).transpose(1, 2)


def focal_bce_with_logits(logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.75, gamma: float = 2.0) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = torch.exp(-bce)
    w = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    return w * ((1.0 - pt) ** gamma) * bce


def decode_tokyo_constrained(probs: np.ndarray, nuc_th: float = 0.45, ap_th: float = 0.45):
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


def eval_split(model, va_items, device, alex_key: str):
    model.eval()
    tp_n = fp_n = fn_n = tp_a = fp_a = fn_a = 0
    with torch.no_grad():
        for item in va_items:
            a_lex = item[alex_key].unsqueeze(0).to(device)
            logits = model(
                item["m"].unsqueeze(0).to(device),
                item["p"].unsqueeze(0).to(device),
                a_lex,
                item["b"].unsqueeze(0).to(device),
                item["e"].unsqueeze(0).to(device),
                item["wp"].unsqueeze(0).to(device),
                item["wr"].unsqueeze(0).to(device),
                item["wl"].unsqueeze(0).to(device),
            ).squeeze(0).cpu()
            probs = torch.sigmoid(logits).numpy()
            nuc_p, ap_p = decode_tokyo_constrained(probs, nuc_th=0.45, ap_th=0.45)
            gt = item["y"].int().numpy()
            tp_n += int(((nuc_p == 1) & (gt[0] == 1)).sum()); fp_n += int(((nuc_p == 1) & (gt[0] == 0)).sum()); fn_n += int(((nuc_p == 0) & (gt[0] == 1)).sum())
            tp_a += int(((ap_p == 1) & (gt[1] == 1)).sum()); fp_a += int(((ap_p == 1) & (gt[1] == 0)).sum()); fn_a += int(((ap_p == 0) & (gt[1] == 1)).sum())
    f1_n = 2 * tp_n / max(1, 2 * tp_n + fp_n + fn_n)
    f1_a = 2 * tp_a / max(1, 2 * tp_a + fp_a + fn_a)
    return round(f1_n, 4), round(f1_a, 4)


def main():
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = json.loads((WORK_DIR / "g2p_v3_dataset.json").read_text(encoding="utf-8"))

    def to_items(rows):
        res = []
        for r in rows:
            if not r["mora_ids"]:
                continue
            res.append({
                "m": torch.tensor(r["mora_ids"], dtype=torch.long),
                "p": torch.tensor(r["pos_ids"], dtype=torch.long),
                "a_tr": torch.tensor(r["a_lex_train"], dtype=torch.long),
                "a_iso": torch.tensor(r["a_lex_iso"], dtype=torch.long),
                "b": torch.tensor(r["is_bos_w"], dtype=torch.long),
                "e": torch.tensor(r["is_eos_w"], dtype=torch.long),
                "wp": torch.tensor(r["w_pos"], dtype=torch.long),
                "wr": torch.tensor(r["w_rev"], dtype=torch.long),
                "wl": torch.tensor(r["w_len"], dtype=torch.long),
                "y": torch.tensor(r["y"], dtype=torch.float32),
            })
        return res

    tr = to_items(ds["train"])
    va = to_items(ds["val"])
    model = SandhiTCNBiGRUv3(n_moras=max(200, len(ds["mora_vocab"]) + 10), n_pos=16, dim=96).to(device)
    print(f"SandhiTCNBiGRUv3 params: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.03)
    n_epochs = 60
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=1e-4)
    rng = np.random.default_rng(42)
    best_iso = (0.0, 0.0)
    best_tr = (0.0, 0.0)

    for ep in range(1, n_epochs + 1):
        model.train()
        order = rng.permutation(len(tr))
        for s in range(0, len(order), 16):
            batch = [tr[int(i)] for i in order[s : s + 16]]
            B = len(batch)
            Lmax = max(len(x["m"]) for x in batch)
            m_b = torch.zeros((B, Lmax), dtype=torch.long, device=device)
            p_b = torch.zeros((B, Lmax), dtype=torch.long, device=device)
            a_b = torch.full((B, Lmax), 15, dtype=torch.long, device=device)
            b_b = torch.zeros((B, Lmax), dtype=torch.long, device=device)
            e_b = torch.zeros((B, Lmax), dtype=torch.long, device=device)
            wp_b = torch.zeros((B, Lmax), dtype=torch.long, device=device)
            wr_b = torch.zeros((B, Lmax), dtype=torch.long, device=device)
            wl_b = torch.zeros((B, Lmax), dtype=torch.long, device=device)
            y_b = torch.zeros((B, 3, Lmax), dtype=torch.float32, device=device)
            mk = torch.zeros((B, Lmax), dtype=torch.float32, device=device)
            for j, item in enumerate(batch):
                L = len(item["m"])
                m_b[j, :L] = item["m"]; p_b[j, :L] = item["p"]
                a_t = item["a_tr"].clone()
                # SA-4 Lexicon Dropout (20%): mask a_lex to 15 (unknown) for OOV robustness
                drop_m = torch.rand(L) < 0.20
                a_t[drop_m] = 15
                a_b[j, :L] = a_t
                b_b[j, :L] = item["b"]; e_b[j, :L] = item["e"]
                wp_b[j, :L] = item["wp"]; wr_b[j, :L] = item["wr"]; wl_b[j, :L] = item["wl"]
                y_b[j, :, :L] = item["y"]; mk[j, :L] = 1.0
            logits = model(m_b, p_b, a_b, b_b, e_b, wp_b, wr_b, wl_b)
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
            tr_n, tr_a = eval_split(model, va, device, "a_tr")
            iso_n, iso_a = eval_split(model, va, device, "a_iso")
            if iso_n > best_iso[0]:
                best_iso = (iso_n, iso_a)
                torch.save(model.state_dict(), WORK_DIR / "sandhi_tcn_v3_best.pt")
            if tr_n > best_tr[0]:
                best_tr = (tr_n, tr_a)
            print(f"[Loop14 SandhiV3 Ep {ep:2d}] TrainLex(Nuc={tr_n:.4f}, AP={tr_a:.4f}) | FullIsoLex(Nuc={iso_n:.4f}, AP={iso_a:.4f})", flush=True)

    print(f"DONE! Best TrainLex={best_tr}, Best FullIsoLex={best_iso}", flush=True)


if __name__ == "__main__":
    main()
