"""Audit G2P (Sudachi-core + OpenJTalk-independent rules vs OpenJTalk teacher) on 30 completely unseen OOD sentences."""
from __future__ import annotations

import json
import time
from pathlib import Path

from sudachipy import Dictionary

from kazetts.g2p import text_to_phonemes_openjtalk
from kazetts.ood_benchmark import OOD_30_SENTENCES
from scripts.train_mini_jg2p import PROSODY_SYMS, VOWELS_AND_SPECIAL, calc_event_f1, kata_to_phonemes, levenshtein, to_mora_events


def main():
    tok = Dictionary(dict="core").tokenizer()
    tot_p_err = tot_p_len = 0
    for uid, text in OOD_30_SENTENCES:
        ref = [t for t in text_to_phonemes_openjtalk(text) if t not in PROSODY_SYMS]
        pred = []
        for m in tok.tokenize(text):
            surf = m.surface()
            if surf in ("。", "！", "!", "．", ".", "？", "?"):
                continue
            if surf in ("、", "，", ","):
                pred.append("_")
                continue
            pos = m.part_of_speech()[0]
            reading = m.reading_form()
            if not reading or reading == "*":
                reading = surf
            if pos == "助詞":
                if surf == "は" and reading == "ハ":
                    reading = "ワ"
                elif surf == "へ" and reading == "ヘ":
                    reading = "エ"
            phs = kata_to_phonemes(reading)
            if pos != "動詞":
                for idx in range(len(phs) - 1):
                    if phs[idx] == "o" and phs[idx + 1] == "u":
                        phs[idx + 1] = "o"
            pred.extend(phs)
        tot_p_err += levenshtein(pred, ref)
        tot_p_len += len(ref)
    print(f"[OOD 30 Sentences] Sudachi-core PhonAcc = {1.0 - tot_p_err / max(1, tot_p_len):.4f} ({tot_p_err} errs / {tot_p_len} phonemes)")


if __name__ == "__main__":
    main()
