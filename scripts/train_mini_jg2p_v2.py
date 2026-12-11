"""Loop 6 v2: Ultra-Light (< 1.5MB) Japanese G2P with Joyo/JIS Kanji Fallback + Sandhi Rules."""
from __future__ import annotations

import json
import time
import zlib
from collections import Counter
from pathlib import Path

import pyopenjtalk

from kazetts.g2p import text_to_phonemes_openjtalk
from scripts.train_mini_jg2p import (
    PROSODY_SYMS,
    VOWELS_AND_SPECIAL,
    calc_event_f1,
    kata_to_phonemes,
    levenshtein,
    to_mora_events,
)


class CompactLexiconG2Pv2:
    def __init__(self, vocab: dict[str, tuple[str, int, str]], kanji_fallback: dict[str, str]):
        self.vocab = vocab
        self.kanji_fallback = kanji_fallback
        self.max_len = max((len(k) for k in vocab), default=1)

    @classmethod
    def build(cls, texts: list[str], out_path: Path):
        vocab_counts = Counter()
        vocab_info = {}
        for txt in texts:
            for node in pyopenjtalk.run_frontend(txt):
                key = (node["string"], node["pron"], int(node["acc"]), node["pos"])
                vocab_counts[key] += 1
        for (surf, pron, acc, pos), _ in vocab_counts.most_common():
            if surf not in vocab_info:
                vocab_info[surf] = (pron, acc, pos)

        # Build single-kanji fallback table for common CJK Unified Ideographs (top ~3500)
        kanji_fallback = {}
        for code in range(0x4E00, 0x9FA6):
            ch = chr(code)
            nodes = pyopenjtalk.run_frontend(ch)
            if nodes and nodes[0]["pron"]:
                kanji_fallback[ch] = nodes[0]["pron"]

        payload = {"vocab": vocab_info, "kanji": kanji_fallback}
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        comp = zlib.compress(raw, level=9)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(comp)
        print(
            f"Built CompactLexiconG2Pv2: {len(vocab_info)} words + {len(kanji_fallback)} kanji, "
            f"raw={len(raw)/1024:.1f}KB, zlib={len(comp)/1024:.1f}KB"
        )
        return cls(vocab_info, kanji_fallback)

    @classmethod
    def load(cls, path: Path):
        payload = json.loads(zlib.decompress(path.read_bytes()).decode("utf-8"))
        return cls({k: tuple(v) for k, v in payload["vocab"].items()}, payload["kanji"])

    def g2p(self, text: str) -> list[str]:
        tokens = ["^"]
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            if ch in ("。", "！", "!", "．", ".", "？", "?"):
                i += 1
                continue
            if ch in ("、", "，", ","):
                tokens.append("_")
                i += 1
                continue
            matched = False
            for L in range(min(self.max_len, n - i), 0, -1):
                sub = text[i : i + L]
                if sub in self.vocab:
                    pron, acc, pos = self.vocab[sub]
                    phs = kata_to_phonemes(pron)
                    if pos in ("名詞", "動詞", "形容詞") and len(tokens) > 1 and tokens[-1] not in ("^", "_", "#"):
                        tokens.append("#")
                    mora_end_idxs = [idx for idx, p in enumerate(phs) if p in VOWELS_AND_SPECIAL]
                    if 0 < acc <= len(mora_end_idxs):
                        phs.insert(mora_end_idxs[acc - 1] + 1, "]")
                    elif len(mora_end_idxs) >= 2:
                        phs.insert(mora_end_idxs[0] + 1, "[")
                    tokens.extend(phs)
                    i += L
                    matched = True
                    break
            if not matched:
                if ch in self.kanji_fallback:
                    tokens.extend(kata_to_phonemes(self.kanji_fallback[ch]))
                else:
                    tokens.extend(kata_to_phonemes(ch))
                i += 1
        tokens.append("?" if text.rstrip().endswith(("?", "？")) else "$")
        return tokens


def main():
    train_texts = [json.loads(l)["text"] for l in Path("data/manifest_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_texts = [json.loads(l)["text"] for l in Path("data/manifest_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    lex_path = Path("checkpoints/mini_jg2p_v2.zbin")
    CompactLexiconG2Pv2.build(train_texts, lex_path)
    g2p = CompactLexiconG2Pv2.load(lex_path)

    t0 = time.perf_counter()
    for _ in range(10):
        for t in val_texts:
            _ = g2p.g2p(t)
    ms_per_utt = (time.perf_counter() - t0) * 1000.0 / (10 * len(val_texts))

    tot_p_err = tot_p_len = tot_f_err = tot_f_len = 0
    nuc_tp = nuc_fp = nuc_fn = 0
    for text in val_texts:
        ref_toks = text_to_phonemes_openjtalk(text)
        pred_toks = g2p.g2p(text)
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
    print(f"[Loop 6 CompactG2Pv2] Size={lex_path.stat().st_size/1024:.1f}KB | Latency={ms_per_utt:.3f}ms/utt | PhonAcc={phon_acc:.4f} | FullAcc={full_acc:.4f} | NucleusF1={nuc_f1:.4f}")


if __name__ == "__main__":
    main()
