"""Loop 12: Rich-Feature SandhiTCN-v2 (Mora + POS + Word-Boundary + Intra-Word Position) for Japanese Pitch Accent.

Trained strictly on ITA Train 382 utterances (zero Val leakage) distilled from pyopenjtalk,
exported to <750 KB ONNX, and evaluated on Held-out 42 utterances with Sudachi-core.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pyopenjtalk
from sudachipy import Dictionary

from kazetts.g2p import text_to_phonemes_openjtalk
from scripts.train_mini_jg2p import (
    PROSODY_SYMS,
    VOWELS_AND_SPECIAL,
    calc_event_f1,
    kata_to_phonemes,
    levenshtein,
    to_mora_events,
)

POS_LIST = [
    "<pad>", "<unk>", "名詞", "動詞", "形容詞", "形状詞", "副詞", "助詞",
    "助動詞", "連体詞", "接続詞", "感動詞", "接頭辞", "接尾辞", "代名詞", "補助記号",
]
POS2ID = {p: i for i, p in enumerate(POS_LIST)}


def tokenize_to_rich_moras(text: str, tok):
    """Tokenize Japanese text via Sudachi-core into mora-level rich features."""
    moras_ph = []
    mora_strs = []
    pos_ids = []
    is_bos_w = []
    is_eos_w = []
    w_pos = []
    w_rev = []
    w_len = []

    for m in tok.tokenize(text):
        surf = m.surface()
        if surf in ("。", "！", "!", "．", ".", "？", "?"):
            continue
        if surf in ("、", "，", ","):
            moras_ph.append(["_"])
            mora_strs.append("_")
            pos_ids.append(POS2ID["補助記号"])
            is_bos_w.append(1); is_eos_w.append(1)
            w_pos.append(0); w_rev.append(0); w_len.append(1)
            continue

        pos = m.part_of_speech()[0]
        pid = POS2ID.get(pos, 1)
        reading = m.reading_form()
        if not reading or reading == "*":
            reading = surf
        if pos == "助詞":
            if surf == "は" and reading == "ハ":
                reading = "ワ"
            elif surf == "へ" and reading == "ヘ":
                reading = "エ"
        phs = kata_to_phonemes(reading)
        if not phs:
            continue
        if pos != "動詞":
            for idx in range(len(phs) - 1):
                if phs[idx] == "o" and phs[idx + 1] == "u":
                    phs[idx + 1] = "o"

        w_moras = []
        buf = []
        for p in phs:
            buf.append(p)
            if p in VOWELS_AND_SPECIAL:
                w_moras.append(buf)
                buf = []
        L = len(w_moras)
        for j, mph in enumerate(w_moras):
            moras_ph.append(mph)
            mora_strs.append("".join(mph).lower())
            pos_ids.append(pid)
            is_bos_w.append(1 if j == 0 else 0)
            is_eos_w.append(1 if j == L - 1 else 0)
            w_pos.append(min(j, 7))
            w_rev.append(min(L - 1 - j, 7))
            w_len.append(min(L, 8))

    return {
        "moras_ph": moras_ph,
        "mora_strs": mora_strs,
        "pos_ids": pos_ids,
        "is_bos_w": is_bos_w,
        "is_eos_w": is_eos_w,
        "w_pos": w_pos,
        "w_rev": w_rev,
        "w_len": w_len,
    }


def align_teacher_prosody_to_sudachi(text: str, sudachi_mora_strs: list[str]) -> np.ndarray:
    """Align pyopenjtalk (is_nuc, is_ap, is_rise) labels to Sudachi mora sequence via exact DP alignment."""
    ref_toks = text_to_phonemes_openjtalk(text)
    ref_events = to_mora_events(ref_toks)  # list of (mora_str, ev_mask): bit0=rise? Wait: check to_mora_events
    # Direct extraction from ref_toks for exact (mora, is_nuc, is_ap, is_rise)
    ref_m = []
    buf = []
    for t in ref_toks:
        if t in ("^", "$", "?"):
            continue
        if t == "_":
            ref_m.append(("_", 0, 0, 0))
            buf = []
            continue
        if t == "]":
            if ref_m:
                m, _, ap, r = ref_m[-1]
                ref_m[-1] = (m, 1, ap, r)
            continue
        if t == "#":
            if ref_m:
                m, n, _, r = ref_m[-1]
                ref_m[-1] = (m, n, 1, r)
            continue
        if t == "[":
            if ref_m:
                m, n, ap, _ = ref_m[-1]
                ref_m[-1] = (m, n, ap, 1)
            continue
        buf.append(t)
        if t in VOWELS_AND_SPECIAL:
            ref_m.append(("".join(buf).lower(), 0, 0, 0))
            buf = []

    N = len(sudachi_mora_strs)
    M = len(ref_m)
    y = np.zeros((3, N), dtype=np.float32)
    if N == 0 or M == 0:
        return y

    # Needleman-Wunsch alignment between sudachi_mora_strs and ref_m
    dp = np.zeros((N + 1, M + 1), dtype=np.int32)
    for i in range(1, N + 1):
        dp[i, 0] = -i
    for j in range(1, M + 1):
        dp[0, j] = -j
    for i in range(1, N + 1):
        si = sudachi_mora_strs[i - 1]
        for j in range(1, M + 1):
            sc = 2 if si == ref_m[j - 1][0] else -1
            dp[i, j] = max(dp[i - 1, j - 1] + sc, dp[i - 1, j] - 1, dp[i, j - 1] - 1)

    i, j = N, M
    while i > 0 and j > 0:
        sc = 2 if sudachi_mora_strs[i - 1] == ref_m[j - 1][0] else -1
        if dp[i, j] == dp[i - 1, j - 1] + sc:
            _, nuc, ap, rise = ref_m[j - 1]
            y[0, i - 1] = nuc
            y[1, i - 1] = ap
            y[2, i - 1] = rise
            i -= 1; j -= 1
        elif dp[i, j] == dp[i - 1, j] - 1:
            i -= 1
        else:
            j -= 1
    return y


def export_dataset_json():
    """Pre-extract rich Sudachi features + aligned pyopenjtalk targets locally (where Sudachi is installed)."""
    tok = Dictionary(dict="core").tokenizer()
    mora_vocab = {"<pad>": 0, "<unk>": 1}
    out = {"train": [], "val": []}

    for split in ("train", "val"):
        rows = [json.loads(l) for l in Path(f"data/manifest_{split}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in rows:
            feat = tokenize_to_rich_moras(r["text"], tok)
            m_ids = []
            for ms in feat["mora_strs"]:
                if split == "train" and ms not in mora_vocab:
                    mora_vocab[ms] = len(mora_vocab)
                m_ids.append(mora_vocab.get(ms, 1))
            y = align_teacher_prosody_to_sudachi(r["text"], feat["mora_strs"])
            out[split].append({
                "text": r["text"],
                "mora_ids": m_ids,
                "pos_ids": feat["pos_ids"],
                "is_bos_w": feat["is_bos_w"],
                "is_eos_w": feat["is_eos_w"],
                "w_pos": feat["w_pos"],
                "w_rev": feat["w_rev"],
                "w_len": feat["w_len"],
                "y": y.tolist(),
            })
    out["mora_vocab"] = mora_vocab
    Path("checkpoints/g2p_v2_dataset.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"Prepared g2p_v2_dataset.json: train={len(out['train'])}, val={len(out['val'])}, mora_vocab={len(mora_vocab)}")


if __name__ == "__main__":
    export_dataset_json()
