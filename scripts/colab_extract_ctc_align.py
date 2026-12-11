"""Loop 17: Extract millisecond-precision Japanese phoneme CTC Forced Alignment via prj-beatrice/japanese-hubert-base-phoneme-ctc-v4."""
import json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly
from transformers import AutoModelForCTC, AutoProcessor

DATA_DIR = Path("/content/ita_24k")
PROSODY_SYMS = {"<pad>", "<unk>", "^", "$", "?", "#", "[", "]"}


def viterbi_ctc_align(log_probs: np.ndarray, token_ids: list[int], blank_id: int) -> np.ndarray:
    """Exact Viterbi CTC forced alignment returning per-token frame counts at CTC frame rate (50Hz)."""
    T, V = log_probs.shape
    L = len(token_ids)
    # Expanded state sequence: [blank, tok0, blank, tok1, ..., tok_{L-1}, blank], length S = 2*L + 1
    S = 2 * L + 1
    states = [blank_id if i % 2 == 0 else token_ids[i // 2] for i in range(S)]
    NEG = -1e9
    dp = np.full((T, S), NEG, dtype=np.float32)
    bp = np.zeros((T, S), dtype=np.int16)
    dp[0, 0] = log_probs[0, states[0]]
    if S > 1:
        dp[0, 1] = log_probs[0, states[1]]

    for t in range(1, T):
        for s in range(S):
            best_v = dp[t - 1, s]
            best_p = s
            if s > 0 and dp[t - 1, s - 1] > best_v:
                best_v = dp[t - 1, s - 1]
                best_p = s - 1
            if s > 1 and states[s] != blank_id and states[s] != states[s - 2] and dp[t - 1, s - 2] > best_v:
                best_v = dp[t - 1, s - 2]
                best_p = s - 2
            dp[t, s] = best_v + log_probs[t, states[s]]
            bp[t, s] = best_p

    s = S - 1 if dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    path = np.zeros(T, dtype=np.int16)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s = bp[t, s]

    # Map each frame t to nearest token index in [0, L-1]
    tok_idx = np.clip((path - 1) // 2, 0, L - 1)
    # Leading blanks belong to token 0
    counts = np.bincount(tok_idx, minlength=L).astype(np.int64)
    return counts


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_id = "prj-beatrice/japanese-hubert-base-phoneme-ctc-v4"
    print("Loading", model_id, flush=True)
    proc = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForCTC.from_pretrained(model_id).to(device).eval()
    vocab = proc.tokenizer.get_vocab()
    print("Vocab size:", len(vocab), "sample:", list(vocab.items())[:20], flush=True)
    blank_id = proc.tokenizer.pad_token_id
    unk_id = proc.tokenizer.unk_token_id if proc.tokenizer.unk_token_id is not None else blank_id

    # Map OpenJTalk phoneme to beatrice CTC vocab
    def map_ph(p: str) -> int:
        if p in vocab:
            return vocab[p]
        if p.lower() in vocab:
            return vocab[p.lower()]
        if p == "_" and "pau" in vocab:
            return vocab["pau"]
        if p == "cl" and "q" in vocab:
            return vocab["q"]
        return unk_id

    align_out = {}
    for split in ("train", "val"):
        rows = [json.loads(l) for l in (DATA_DIR / f"metadata_{split}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        for idx, r in enumerate(rows):
            uid = r["utt_id"]
            npz = np.load(DATA_DIR / "features" / f"{uid}.npz")
            wav24 = npz["wav"]
            T_100 = int(npz["log_mel"].shape[1])
            wav16 = resample_poly(wav24, 2, 3).astype(np.float32)
            inp = proc(wav16, sampling_rate=16000, return_tensors="pt").input_values.to(device)
            with torch.no_grad():
                logits = model(inp).logits[0]  # [T_50, V]
                # Upsample log_probs directly to exact T_100 (10ms) frame grid before Viterbi!
                lp = F.log_softmax(logits, dim=-1).transpose(0, 1).unsqueeze(0)  # [1, V, T_50]
                lp_100 = F.interpolate(lp, size=T_100, mode="linear", align_corners=False).squeeze(0).transpose(0, 1).cpu().numpy()

            phs = r["phonemes"]
            ac_idx = [i for i, p in enumerate(phs) if p not in PROSODY_SYMS]
            tok_ids = [map_ph(phs[i]) for i in ac_idx]
            counts = viterbi_ctc_align(lp_100, tok_ids, blank_id)
            # Ensure every acoustic phoneme has >= 1 frame while preserving exact sum == T_100
            counts = np.maximum(counts, 1)
            diff = int(counts.sum()) - T_100
            while diff > 0:
                j = int(np.argmax(counts))
                if counts[j] <= 1:
                    break
                counts[j] -= 1
                diff -= 1
            while diff < 0:
                j = int(np.argmax(counts))
                counts[j] += 1
                diff += 1

            dur_full = np.zeros(len(phs), dtype=np.int64)
            for k, oi in enumerate(ac_idx):
                dur_full[oi] = counts[k]
            assert int(dur_full.sum()) == T_100
            align_out[uid] = dur_full.tolist()
            if split == "val" and idx == 0:
                pairs = [(p, int(d)) for p, d in zip(phs, dur_full)]
                print(f"CTC Val[0] {uid} T={T_100}: first 24={pairs[:24]}", flush=True)
                print(f"CTC Val[0] last 10={pairs[-10:]}", flush=True)
        print(f"Aligned {split}: {len(rows)} utterances", flush=True)

    out_p = Path("/content/ctc_alignments_424.json")
    out_p.write_text(json.dumps(align_out), encoding="utf-8")
    print(f"Saved {out_p} ({out_p.stat().st_size/1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
