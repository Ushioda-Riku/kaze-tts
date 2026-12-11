"""Loop 6 v3: Sudachi-mini / Compact G2P + Accent Sandhi rules + ITA Held-out 42 eval."""
from __future__ import annotations

import json
import time
import zlib
from collections import Counter
from pathlib import Path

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


def main():
    train_texts = [json.loads(l)["text"] for l in Path("data/manifest_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_texts = [json.loads(l)["text"] for l in Path("data/manifest_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # Build accent dictionary from training corpus (surface, reading) -> accent_type
    acc_dict: dict[str, int] = {}
    for txt in train_texts:
        for node in pyopenjtalk.run_frontend(txt):
            acc_dict.setdefault(f"{node['string']}|{node['pron']}", int(node["acc"]))

    tok = Dictionary(dict="core").create()

    def g2p_sudachi(text: str) -> list[str]:
        tokens = ["^"]
        for m in tok.tokenize(text):
            surf = m.surface()
            if surf in ("。", "！", "!", "．", ".", "？", "?"):
                continue
            if surf in ("、", "，", ","):
                tokens.append("_")
                continue
            pos = m.part_of_speech()[0]
            reading = m.reading_form()
            if not reading or reading == "*":
                reading = surf
            # Particle pronunciation rules: は->ワ, へ->エ
            if pos == "助詞":
                if surf == "は" and reading == "ハ":
                    reading = "ワ"
                elif surf == "へ" and reading == "ヘ":
                    reading = "エ"
            phs = kata_to_phonemes(reading)
            if not phs:
                continue
            # Long vowel rule: o + u -> o + o (except verb endings)
            if pos != "動詞":
                for idx in range(len(phs) - 1):
                    if phs[idx] == "o" and phs[idx + 1] == "u":
                        phs[idx + 1] = "o"
            if pos in ("名詞", "動詞", "形容詞", "代名詞", "副詞") and len(tokens) > 1 and tokens[-1] not in ("^", "_", "#"):
                tokens.append("#")
            acc = acc_dict.get(f"{surf}|{reading}", -1)
            mora_ends = [idx for idx, p in enumerate(phs) if p in VOWELS_AND_SPECIAL]
            if 0 < acc <= len(mora_ends):
                phs.insert(mora_ends[acc - 1] + 1, "]")
            elif acc == -1 and len(mora_ends) >= 3 and pos == "名詞":
                # Japanese default -3 accent rule for unseen nouns
                phs.insert(mora_ends[-3] + 1, "]")
            elif len(mora_ends) >= 2:
                phs.insert(mora_ends[0] + 1, "[")
            tokens.extend(phs)
        tokens.append("?" if text.rstrip().endswith(("?", "？")) else "$")
        return tokens

    t0 = time.perf_counter()
    for _ in range(10):
        for t in val_texts:
            _ = g2p_sudachi(t)
    ms_per_utt = (time.perf_counter() - t0) * 1000.0 / (10 * len(val_texts))

    tot_p_err = tot_p_len = tot_f_err = tot_f_len = 0
    nuc_tp = nuc_fp = nuc_fn = 0
    for text in val_texts:
        ref_toks = text_to_phonemes_openjtalk(text)
        pred_toks = g2p_sudachi(text)
        ref_p = [t for t in ref_toks if t not in PROSODY_SYMS]
        pred_p = [t for t in pred_toks if t not in PROSODY_SYMS]
        tot_p_err += levenshtein(pred_p, ref_p)
        tot_p_len += len(ref_p)
        tot_f_err += levenshtein(pred_toks, ref_toks)
        tot_f_len += len(ref_toks)

        r_m, p_m = to_mora_events(ref_toks), to_mora_events(pred_toks)
        tp, fp, fn = calc_event_f1(r_m, p_m, 1)
        nuc_tp += tp
        nuc_fp += fp
        nuc_fn += fn

    phon_acc = 1.0 - tot_p_err / max(1, tot_p_len)
    full_acc = 1.0 - tot_f_err / max(1, tot_f_len)
    nuc_f1 = 2 * nuc_tp / max(1, 2 * nuc_tp + nuc_fp + nuc_fn)
    print(f"[Loop 6 Sudachi+Rules] Latency={ms_per_utt:.3f}ms/utt | PhonAcc={phon_acc:.4f} | FullAcc={full_acc:.4f} | NucleusF1={nuc_f1:.4f}")


if __name__ == "__main__":
    main()
