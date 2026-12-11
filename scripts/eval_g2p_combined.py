"""Loop 6 Final Eval: Sudachi-core + Distilled SandhiTCN (ONNX) evaluated on ITA 42 Held-out."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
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
    val_texts = [json.loads(l)["text"] for l in Path("data/manifest_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    mora_vocab = json.loads(Path("checkpoints/mora_vocab.json").read_text(encoding="utf-8"))
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession("checkpoints/sandhi_tcn_fp32.onnx", sess_options=so, providers=["CPUExecutionProvider"])
    tok = Dictionary(dict="core").tokenizer()

    def g2p_hybrid(text: str) -> list[str]:
        moras_ph = []
        mora_ids = []
        for m in tok.tokenize(text):
            surf = m.surface()
            if surf in ("。", "！", "!", "．", ".", "？", "?"):
                continue
            if surf in ("、", "，", ","):
                moras_ph.append(["_"])
                mora_ids.append(mora_vocab.get("_", 1))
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
            if not phs:
                continue
            if pos != "動詞":
                for idx in range(len(phs) - 1):
                    if phs[idx] == "o" and phs[idx + 1] == "u":
                        phs[idx + 1] = "o"
            # Split into moras
            buf = []
            for p in phs:
                buf.append(p)
                if p in VOWELS_AND_SPECIAL:
                    moras_ph.append(buf)
                    m_str = "".join(buf).lower()
                    mora_ids.append(mora_vocab.get(m_str, 1))
                    buf = []

        if not mora_ids:
            return ["^", "$"]

        inp = np.array([mora_ids], dtype=np.int64)
        logits = sess.run(None, {"mora_ids": inp})[0][0]  # [3, T_m]
        probs = 1.0 / (1.0 + np.exp(-logits))

        out = ["^"]
        for i, mph in enumerate(moras_ph):
            if mph == ["_"]:
                out.append("_")
                continue
            out.extend(mph)
            if probs[0, i] > 0.45:
                out.append("]")
            elif probs[2, i] > 0.45:
                out.append("[")
            if probs[1, i] > 0.45 and i + 1 < len(moras_ph) and moras_ph[i + 1] != ["_"]:
                out.append("#")
        out.append("?" if text.rstrip().endswith(("?", "？")) else "$")
        return out

    # Warmup
    for t in val_texts[:3]:
        _ = g2p_hybrid(t)

    t0 = time.perf_counter()
    for _ in range(10):
        for t in val_texts:
            _ = g2p_hybrid(t)
    ms_per_utt = (time.perf_counter() - t0) * 1000.0 / (10 * len(val_texts))

    tot_p_err = tot_p_len = tot_f_err = tot_f_len = 0
    nuc_tp = nuc_fp = nuc_fn = ap_tp = ap_fp = ap_fn = 0
    for text in val_texts:
        ref_toks = text_to_phonemes_openjtalk(text)
        pred_toks = g2p_hybrid(text)
        ref_p = [t for t in ref_toks if t not in PROSODY_SYMS]
        pred_p = [t for t in pred_toks if t not in PROSODY_SYMS]
        tot_p_err += levenshtein(pred_p, ref_p)
        tot_p_len += len(ref_p)
        tot_f_err += levenshtein(pred_toks, ref_toks)
        tot_f_len += len(ref_toks)

        r_m, p_m = to_mora_events(ref_toks), to_mora_events(pred_toks)
        tp, fp, fn = calc_event_f1(r_m, p_m, 1)
        nuc_tp += tp; nuc_fp += fp; nuc_fn += fn
        tp, fp, fn = calc_event_f1(r_m, p_m, 2)
        ap_tp += tp; ap_fp += fp; ap_fn += fn

    phon_acc = 1.0 - tot_p_err / max(1, tot_p_len)
    full_acc = 1.0 - tot_f_err / max(1, tot_f_len)
    nuc_f1 = 2 * nuc_tp / max(1, 2 * nuc_tp + nuc_fp + nuc_fn)
    ap_f1 = 2 * ap_tp / max(1, 2 * ap_tp + ap_fp + ap_fn)
    print(f"[Loop 6 Sudachi+SandhiTCN] Latency={ms_per_utt:.3f}ms/utt | PhonAcc={phon_acc:.4f} | FullAcc={full_acc:.4f} | NucleusF1={nuc_f1:.4f} | AP_F1={ap_f1:.4f}")


if __name__ == "__main__":
    main()
