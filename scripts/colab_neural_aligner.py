"""Loop 3b Fix: True Neural Forward-Sum + Viterbi MAS Forced Aligner (RAD-TTS style) on Colab T4.

Replaces heuristic energy-Viterbi durations with acoustically-locked neural phoneme alignments
(Forward-Sum monotonic log-likelihood + soft-attention mel reconstruction + diagonal prior)
across all 424 ITA utterances (382 train + 42 val), and rebuilds train-only Neural-UTAU k-means bank.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import MiniBatchKMeans

sys.path.insert(0, "/content")
from kazetts.audio import N_MELS
from kazetts.g2p import ID2SYM, VOCAB_SIZE

FEAT_ROOT = Path("/content/features")
PROSODY_IDS = {2, 3, 4, 6, 7, 8}  # ^, $, ?, #, [, ]


class NeuralMonotonicAligner(nn.Module):
    def __init__(self, vocab_size: int = VOCAB_SIZE, mel_dim: int = N_MELS, dim: int = 80):
        super().__init__()
        self.ph_emb = nn.Embedding(vocab_size, dim)
        self.text_enc = nn.Sequential(
            nn.Conv1d(dim, dim, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(dim, dim, 3, padding=1),
        )
        self.mel_enc = nn.Sequential(
            nn.Conv1d(mel_dim, dim, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(dim, dim, 3, padding=1),
        )
        self.mel_recon = nn.Conv1d(dim, mel_dim, 1)

    def forward(self, ph_ac: torch.Tensor, mel: torch.Tensor):
        """ph_ac: [1, K], mel: [1, 80, T] -> log_prob: [K, T], mel_hat: [1, 80, T]"""
        ht = self.text_enc(self.ph_emb(ph_ac).transpose(1, 2))  # [1, D, K]
        hm = self.mel_enc(mel)                                  # [1, D, T]
        # Negative squared L2 distance (Gaussian emission log-likelihood)
        ht_n = ht.squeeze(0).transpose(0, 1)  # [K, D]
        hm_n = hm.squeeze(0).transpose(0, 1)  # [T, D]
        dist = torch.cdist(ht_n, hm_n, p=2.0).pow(2) / math.sqrt(ht_n.size(-1))  # [K, T]
        # Mild beta-binomial diagonal prior so alignment starts near diagonal
        K, T = dist.shape
        k_grid = torch.linspace(0.0, 1.0, K, device=mel.device).unsqueeze(1)
        t_grid = torch.linspace(0.0, 1.0, T, device=mel.device).unsqueeze(0)
        prior = -2.5 * (k_grid - t_grid).pow(2)
        logits = -dist + prior
        log_prob = F.log_softmax(logits, dim=0)  # [K, T]
        attn = F.softmax(logits, dim=0)          # [K, T]
        # Soft-attention mel reconstruction: [1, 80, K] @ [K, T] -> [1, 80, T]
        ph_mel = self.mel_recon(ht)  # [1, 80, K]
        mel_hat = torch.matmul(ph_mel.squeeze(0), attn).unsqueeze(0)
        return log_prob, mel_hat


def forward_sum_loss(log_prob: torch.Tensor) -> torch.Tensor:
    """Exact differentiable monotonic forward algorithm (vectorized over K per t)."""
    K, T = log_prob.shape
    neg_inf = -1e4
    alpha = torch.full((K,), neg_inf, device=log_prob.device, dtype=log_prob.dtype)
    alpha[0] = log_prob[0, 0]
    for t in range(1, T):
        # Stay at k or advance from k-1
        prev_shift = torch.cat([torch.full((1,), neg_inf, device=log_prob.device, dtype=log_prob.dtype), alpha[:-1]])
        alpha = torch.logaddexp(alpha, prev_shift) + log_prob[:, t]
    return -alpha[K - 1] / float(T)


def viterbi_mas(log_prob_np: np.ndarray) -> np.ndarray:
    """Exact monotonic Viterbi alignment returning integer durations of length K (sum == T)."""
    K, T = log_prob_np.shape
    NEG_INF = -1e9
    dp = np.full((K, T), NEG_INF, dtype=np.float32)
    bp = np.zeros((K, T), dtype=np.int8)
    dp[0, 0] = log_prob_np[0, 0]
    for t in range(1, T):
        dp[0, t] = dp[0, t - 1] + log_prob_np[0, t]
        k_max = min(K - 1, t)
        k_min = max(1, K - (T - t))
        for k in range(k_min, k_max + 1):
            stay = dp[k, t - 1]
            adv = dp[k - 1, t - 1]
            if adv >= stay:
                dp[k, t] = adv + log_prob_np[k, t]
                bp[k, t] = 1
            else:
                dp[k, t] = stay + log_prob_np[k, t]
                bp[k, t] = 0
    k = K - 1
    counts = np.zeros(K, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        counts[k] += 1
        if t > 0 and bp[k, t] == 1 and k > 0:
            k -= 1
    return counts


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    stats = json.loads((FEAT_ROOT / "stats.json").read_text(encoding="utf-8"))
    mel_mean = np.array(stats["mel_mean"], dtype=np.float32)[:, None]
    mel_std = np.array(stats["mel_std"], dtype=np.float32)[:, None]

    # Load all utterances into RAM (train for fitting aligner; val aligned with frozen aligner!)
    items = {"train": [], "val": []}
    for split in ("train", "val"):
        for fp in sorted((FEAT_ROOT / split).glob("*.npz")):
            d = dict(np.load(fp))
            ph_all = d["phoneme_ids"].astype(np.int64)
            ac_idx = [i for i, p in enumerate(ph_all) if int(p) not in PROSODY_IDS]
            ph_ac = ph_all[ac_idx]
            mel_norm = ((d["log_mel"] - mel_mean) / mel_std).astype(np.float32)
            items[split].append({
                "path": fp, "data": d, "ph_all": ph_all, "ac_idx": ac_idx,
                "ph_ac_t": torch.from_numpy(ph_ac).unsqueeze(0).to(device),
                "mel_t": torch.from_numpy(mel_norm).unsqueeze(0).to(device),
            })

    aligner = NeuralMonotonicAligner().to(device)
    opt = torch.optim.AdamW(aligner.parameters(), lr=3e-3, weight_decay=1e-4)
    t0 = time.time()
    n_epochs = 5  # 5 * 382 = 1910 steps (~35s on T4)
    for ep in range(1, n_epochs + 1):
        order = np.random.permutation(len(items["train"]))
        losses_fs, losses_rec = [], []
        for idx in order:
            it = items["train"][idx]
            log_p, mel_hat = aligner(it["ph_ac_t"], it["mel_t"])
            l_fs = forward_sum_loss(log_p)
            l_rec = F.l1_loss(mel_hat, it["mel_t"])
            loss = l_fs + 1.5 * l_rec
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(aligner.parameters(), 2.0)
            opt.step()
            losses_fs.append(float(l_fs.item()))
            losses_rec.append(float(l_rec.item()))
        print(f"[Aligner] ep {ep}/{n_epochs} ({time.time()-t0:.1f}s) | forward_sum={np.mean(losses_fs):.4f} mel_rec={np.mean(losses_rec):.4f}", flush=True)

    # Extract Viterbi MAS durations for all train & val, update .npz files, rebuild UTAU k-means bank
    aligner.eval()
    ph_mel_buckets = {i: [] for i in range(VOCAB_SIZE)}
    sample_printed = False
    with torch.no_grad():
        for split in ("train", "val"):
            for it in items[split]:
                log_p, _ = aligner(it["ph_ac_t"], it["mel_t"])
                counts = viterbi_mas(log_p.cpu().numpy())
                dur_full = np.zeros(len(it["ph_all"]), dtype=np.int64)
                for k, orig_i in enumerate(it["ac_idx"]):
                    dur_full[orig_i] = counts[k]
                T = it["data"]["log_mel"].shape[1]
                assert int(dur_full.sum()) == T, f"{dur_full.sum()} != {T}"
                it["data"]["durations"] = dur_full
                np.savez(it["path"], **it["data"])

                if not sample_printed and split == "val":
                    pairs = [(ID2SYM[int(p)], int(du)) for p, du in zip(it["ph_all"], dur_full)]
                    print("SAMPLE VAL ALIGNMENT:", it["path"].stem, "T=", T, "first 25:", pairs[:25], flush=True)
                    print("SAMPLE VAL TOP 10:", sorted(pairs, key=lambda x: -x[1])[:10], flush=True)
                    sample_printed = True

                if split == "train":
                    log_mel = it["data"]["log_mel"]
                    cursor = 0
                    for pid, dur in zip(it["ph_all"], dur_full):
                        d_i = int(dur)
                        if d_i > 0:
                            seg = log_mel[:, cursor : cursor + d_i]
                            seg_8 = F.interpolate(torch.from_numpy(seg).unsqueeze(0), size=8, mode="linear", align_corners=False).squeeze(0).T.numpy()
                            ph_mel_buckets[int(pid)].append(seg_8.reshape(-1))
                            cursor += d_i

    # Rebuild train-only Neural-UTAU k-means bank with TRUE aligned phoneme segments
    t_proto, K_c = 8, 4
    bank = np.zeros((VOCAB_SIZE * t_proto, K_c, N_MELS), dtype=np.float32)
    for pid in range(VOCAB_SIZE):
        segs = ph_mel_buckets[pid]
        if not segs:
            continue
        arr = np.stack(segs, axis=0)
        arr_r = (arr.reshape(-1, t_proto, N_MELS) - mel_mean.T[None, :, :]) / mel_std.T[None, :, :]
        flat = arr_r.reshape(-1, t_proto * N_MELS)
        if len(flat) >= K_c:
            km = MiniBatchKMeans(n_clusters=K_c, random_state=42, n_init=3, batch_size=64)
            km.fit(flat)
            centers = km.cluster_centers_.reshape(K_c, t_proto, N_MELS)
        else:
            centers = np.repeat(arr_r.mean(axis=0, keepdims=True), K_c, axis=0)
        bank[pid * t_proto : (pid + 1) * t_proto] = np.transpose(centers, (1, 0, 2))
    np.save(FEAT_ROOT / "utau_bank_init.npy", bank)
    print(f"NEURAL ALIGNER + UTAU BANK REBUILD COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
