"""Dense Per-Phoneme Mora Prosody Features & Deterministic Fujisaki-Style F0 Prior for KazeTTS.

Solves the LengthRegulator zero-duration prosody symbol drop bottleneck by attaching
16 bounded, OOD-safe mora/accent/phrase/BPM features directly to every phoneme token,
and provides a closed-form deterministic Fujisaki baseline log-F0 curve generator
(usable identically in PyTorch training and NumPy CPU inference).
"""
from __future__ import annotations

import math
import re
from typing import Dict, List, Tuple

import numpy as np

from .g2p import SYM2ID, phonemes_to_ids

PROSODY_FEAT_DIM = 16

_RE_PHONEME = re.compile(r"\-(.*?)\+")
_RE_A1 = re.compile(r"/A:([0-9\-]+)\+")
_RE_A2 = re.compile(r"\+([0-9]+)\+")
_RE_A3 = re.compile(r"\+([0-9]+)/")
_RE_E2 = re.compile(r"/E:[0-9]+_([0-9]+)!")
_RE_E5 = re.compile(r"-([0-9]+)/F:")
_RE_F1 = re.compile(r"/F:([0-9]+)_")
_RE_F2 = re.compile(r"/F:[0-9]+_([0-9]+)#")
_RE_F3 = re.compile(r"#([0-9]+)_")
_RE_E3 = re.compile(r"!([0-9]+)_")

_MORA_END_PHONEMES = {"a", "i", "u", "e", "o", "A", "I", "U", "E", "O", "N", "cl"}


def _extract_num(pattern: re.Pattern, text: str, default: int = -50) -> int:
    m = pattern.search(text)
    if not m:
        return default
    try:
        return int(m.group(1))
    except ValueError:
        return default


def _detect_final_bpm(text: str, is_question_label: bool) -> float:
    """Detect deterministic sentence-final Boundary Pitch Movement (BPM) cue in [-0.3, +1.0]."""
    s = text.strip()
    if is_question_label or s.endswith(("?", "？")):
        return 1.0
    s_clean = s.rstrip("。、！!…・ ")
    if s_clean.endswith(("よね", "のね", "だね", "ですね", "ますね", "ね", "ねー")):
        return 0.6
    if s_clean.endswith(("かな", "かなー")):
        return 0.5
    if s_clean.endswith(("よ", "わ")) and s.endswith(("！", "!")):
        return 0.4
    if s_clean.endswith(("か",)):
        return 0.5
    return -0.3  # declarative final lowering


def text_to_phonemes_and_prosody_openjtalk(text: str) -> Tuple[List[int], List[str], np.ndarray]:
    """Extract 1-to-1 aligned (phoneme_ids, phonemes, pros_feat[16, L]) via pyopenjtalk.

    The phoneme/prosody symbol sequence matches text_to_phonemes_openjtalk() identically,
    preserving 100% compatibility with existing CTC alignments and warm-start encoders,
    while attaching 16 dense mora/phrase/BPM features to every phoneme token so they
    survive LengthRegulator frame expansion.
    """
    import pyopenjtalk

    labels = pyopenjtalk.extract_fullcontext(text)
    n = len(labels)

    out_phs: List[str] = []
    raw_meta: List[Dict[str, float]] = []

    is_question_utt = text.rstrip().endswith(("?", "？"))
    k_acc_in_bg = 0
    prev_phrase_has_nuc = False
    prev_a2 = -1
    prev_h_det = 0.0
    bg_id = 0
    in_phrase = False

    for i, lab in enumerate(labels):
        m = _RE_PHONEME.search(lab)
        if not m:
            continue
        p3 = m.group(1)

        if p3 == "sil":
            if i == 0:
                out_phs.append("^")
                raw_meta.append({"kind": 0, "bg": bg_id})
            elif i == n - 1:
                e3 = _extract_num(_RE_E3, lab, 0)
                if e3 == 1 or text.rstrip().endswith(("?", "？")):
                    is_question_utt = True
                    out_phs.append("?")
                else:
                    out_phs.append("$")
                raw_meta.append({"kind": 0, "bg": bg_id})
            continue

        if p3 == "pau":
            out_phs.append("_")
            bg_id += 1
            k_acc_in_bg = 0
            prev_phrase_has_nuc = False
            prev_a2 = -1
            prev_h_det = 0.0
            in_phrase = False
            raw_meta.append({"kind": 1, "bg": bg_id})
            continue

        a1 = _extract_num(_RE_A1, lab, 0)
        a2 = _extract_num(_RE_A2, lab, 1)
        a3 = _extract_num(_RE_A3, lab, 1)
        f1 = max(1, _extract_num(_RE_F1, lab, 1))
        f2 = max(0, _extract_num(_RE_F2, lab, 0))
        f3 = 1 if _extract_num(_RE_F3, lab, 0) == 1 else 0
        e2 = max(0, _extract_num(_RE_E2, lab, 0))
        e5 = 1 if _extract_num(_RE_E5, lab, 0) == 1 else 0

        if f3 == 1:
            is_question_utt = True

        # Detect start of a new accent phrase
        if a2 == 1 and (not in_phrase or prev_a2 > 1):
            if e5 == 1:
                bg_id += 1
                k_acc_in_bg = 0
                prev_h_det = 0.0
            elif in_phrase and prev_phrase_has_nuc:
                k_acc_in_bg += 1
            in_phrase = True

        # OpenJTalk HTS convention: heiban (0-gata) has f2 == f1 (or f2 == 0).
        # A real in-phrase accent nucleus (drop + downstep) exists iff 1 <= f2 < f1.
        has_drop_in_phrase = (1 <= f2 < f1)
        if f2 == 1 and f1 >= 2:
            h_det = 1.0 if a2 == 1 else 0.0
        elif not has_drop_in_phrase:
            # Heiban / flat phrase: L on mora 1 (if f1 >= 2), H on morae 2..f1
            h_det = 0.0 if (a2 == 1 and f1 >= 2) else 1.0
        else:
            # Nakadaka (2 <= f2 < f1): L on mora 1, H on 2..f2, L after f2
            h_det = 1.0 if (2 <= a2 <= f2) else 0.0

        is_nuc = 1.0 if (has_drop_in_phrase and a2 == f2) else 0.0
        is_post_nuc = 1.0 if (has_drop_in_phrase and a2 == f2 + 1) else 0.0
        after_nuc = 1.0 if (has_drop_in_phrase and a2 > f2) else 0.0
        a1_val = float(a1) if has_drop_in_phrase else 0.0

        dh_det = h_det - prev_h_det if a2 != prev_a2 else 0.0

        out_phs.append(p3)
        raw_meta.append({
            "kind": 2,
            "bg": bg_id,
            "a1_tanh": math.tanh(a1_val / 4.0),
            "is_nuc": is_nuc,
            "is_post_nuc": is_post_nuc,
            "after_nuc": after_nuc,
            "phr_prog": float(a2 - 1) / float(max(f1 - 1, 1)),
            "a2_decay": math.exp(-float(max(a2 - 1, 0)) / 2.0),
            "a3_decay": math.exp(-float(max(a3 - 1, 0)) / 2.0),
            "h_det": h_det,
            "dh_det": dh_det,
            "k_acc_norm": min(float(k_acc_in_bg), 4.0) / 4.0,
            "is_phr_start": 1.0 if a2 == 1 else 0.0,
            "is_phr_reset": 1.0 if (a2 == 1 and e5 == 1) else 0.0,
            "f3": float(f3),
            "a3": float(a3),
        })

        prev_a2 = a2
        prev_h_det = h_det
        prev_phrase_has_nuc = has_drop_in_phrase

        if i + 1 < n:
            next_lab = labels[i + 1]
            a2_next = _extract_num(_RE_A2, next_lab, -50)
        else:
            a2_next = -50

        if a3 == 1 and a2_next == 1 and p3 in _MORA_END_PHONEMES:
            out_phs.append("#")
            raw_meta.append({"kind": 0, "bg": bg_id})
        elif a1 == 0 and a2_next == a2 + 1 and a2 != f1:
            out_phs.append("]")
            raw_meta.append({"kind": 0, "bg": bg_id})
        elif a2 == 1 and a2_next == 2:
            out_phs.append("[")
            raw_meta.append({"kind": 0, "bg": bg_id})

    L = len(out_phs)
    pros = np.zeros((PROSODY_FEAT_DIM, L), dtype=np.float32)

    # Identify real phoneme indices for utterance and breath-group relative positions
    real_indices = [idx for idx, m in enumerate(raw_meta) if m["kind"] == 2]
    n_real = max(len(real_indices), 1)
    bg_indices: Dict[int, List[int]] = {}
    for idx in real_indices:
        bg_indices.setdefault(int(raw_meta[idx]["bg"]), []).append(idx)

    # Determine final BPM cue for the last mora of the utterance
    final_bpm = _detect_final_bpm(text, is_question_utt)
    last_bg = int(raw_meta[real_indices[-1]]["bg"]) if real_indices else 0
    # Find indices belonging to the final mora (a3 == 1 in last phrase at end of utterance)
    final_mora_indices = set()
    for idx in reversed(real_indices):
        if raw_meta[idx]["a3"] == 1.0 and int(raw_meta[idx]["bg"]) == last_bg:
            final_mora_indices.add(idx)
        else:
            break

    pos_in_utt = {idx: k / float(max(n_real - 1, 1)) for k, idx in enumerate(real_indices)}
    pos_in_bg: Dict[int, float] = {}
    for bg_list in bg_indices.values():
        nb = max(len(bg_list) - 1, 1)
        for k, idx in enumerate(bg_list):
            pos_in_bg[idx] = k / float(nb)

    for idx, m in enumerate(raw_meta):
        if m["kind"] != 2:
            continue
        r_utt = pos_in_utt[idx]
        r_bg = pos_in_bg[idx]
        bpm = final_bpm if idx in final_mora_indices else (0.5 if m["f3"] > 0.5 and m["a3"] == 1.0 else 0.0)

        pros[0, idx] = m["a1_tanh"]
        pros[1, idx] = m["is_nuc"]
        pros[2, idx] = m["is_post_nuc"]
        pros[3, idx] = m["after_nuc"]
        pros[4, idx] = m["phr_prog"]
        pros[5, idx] = m["a2_decay"]
        pros[6, idx] = m["a3_decay"]
        pros[7, idx] = m["h_det"]
        pros[8, idx] = m["dh_det"]
        pros[9, idx] = r_utt
        pros[10, idx] = math.sin(math.pi * r_utt)
        pros[11, idx] = r_bg
        pros[12, idx] = m["k_acc_norm"]
        pros[13, idx] = m["is_phr_start"]
        pros[14, idx] = m["is_phr_reset"]
        pros[15, idx] = bpm

    return phonemes_to_ids(out_phs), out_phs, pros


def build_fujisaki_fir_kernel(beta: float = 20.0, dt: float = 0.01, kernel_len: int = 21) -> np.ndarray:
    """Discrete 2nd-order critically damped Fujisaki accent filter kernel h_beta(t) = beta^2 t exp(-beta t)."""
    m = np.arange(kernel_len, dtype=np.float32) + 0.5
    t = m * float(dt)
    k = t * np.exp(-float(beta) * t)
    k = k / np.maximum(k.sum(), 1e-8)
    return k.astype(np.float32)


def build_enhanced_fujisaki_features_np(
    pros_frame: np.ndarray,  # [16, T]
    beta: float = 20.0,
    dt: float = 0.01,
    kernel_len: int = 21,
    lead_frames: int = 3,
) -> np.ndarray:
    """Build 13-dim deterministic Fujisaki design matrix [T, 13] from frame-expanded pros_frame."""
    T = pros_frame.shape[1]
    kern = build_fujisaki_fir_kernel(beta=beta, dt=dt, kernel_len=kernel_len)
    K = len(kern)
    bpm_k = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32)

    def _sm(x: np.ndarray) -> np.ndarray:
        xs = np.concatenate([x[lead_frames:], np.repeat(x[-1:], lead_frames)]) if (lead_frames > 0 and T > lead_frames) else x
        return np.convolve(np.pad(xs, (K - 1, 0), mode="edge"), kern, mode="valid")[:T].astype(np.float32)

    h_sm = _sm(pros_frame[7])
    after_sm = _sm(pros_frame[3])
    atam_sm = _sm(pros_frame[13] * pros_frame[7])  # phrase start AND H => atamadaka peak
    nuc_sm = _sm(pros_frame[1])
    bpm_sm = np.convolve(np.pad(pros_frame[15], (2, 2), mode="edge"), bpm_k, mode="valid")[:T].astype(np.float32)

    return np.stack([
        np.ones(T, dtype=np.float32),
        h_sm,
        after_sm,
        atam_sm,
        nuc_sm,
        pros_frame[4],   # phr_prog
        pros_frame[5],   # a2_decay
        pros_frame[6],   # a3_decay
        pros_frame[9],   # r_utt
        pros_frame[10],  # sin_utt
        pros_frame[11],  # r_bg
        pros_frame[12],  # k_acc_norm
        bpm_sm,
    ], axis=1).astype(np.float32)


def compute_fujisaki_prior_np(
    pros_frame: np.ndarray,  # [16, T]
    params: Dict[str, float],
    lead_frames: int = 3,
) -> np.ndarray:
    """Compute deterministic Fujisaki baseline log-F0 curve [T] from frame-expanded pros_frame."""
    if "coefs" in params:
        X = build_enhanced_fujisaki_features_np(
            pros_frame,
            beta=float(params.get("beta", 20.0)),
            dt=float(params.get("dt", 0.01)),
            kernel_len=int(params.get("kernel_len", 21)),
            lead_frames=lead_frames,
        )
        c = np.array(params["coefs"], dtype=np.float32)
        return (X @ c).astype(np.float32)

    T = pros_frame.shape[1]
    h_det = pros_frame[7]       # [T]
    r_utt = pros_frame[9]       # [T]
    r_bg = pros_frame[11]       # [T]
    k_acc = pros_frame[12]      # [T] in [0, 1] (scaled by /4)
    bpm = pros_frame[15]        # [T] in [-0.3, +1.0]

    kernel = build_fujisaki_fir_kernel(
        beta=float(params.get("beta", 20.0)),
        dt=float(params.get("dt", 0.01)),
        kernel_len=int(params.get("kernel_len", 21)),
    )
    K = len(kernel)
    if lead_frames > 0 and T > lead_frames:
        h_shifted = np.concatenate([h_det[lead_frames:], np.repeat(h_det[-1:], lead_frames)])
    else:
        h_shifted = h_det
    h_pad = np.pad(h_shifted, (K - 1, 0), mode="edge")
    h_smooth = np.convolve(h_pad, kernel, mode="valid")[:T].astype(np.float32)

    bpm_k = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32)
    bpm_smooth = np.convolve(np.pad(bpm, (2, 2), mode="edge"), bpm_k, mode="valid")[:T].astype(np.float32)

    y_prior = (
        float(params["mu_b"])
        + float(params["a_acc"]) * h_smooth
        - float(params["lam_bg"]) * r_bg
        - float(params["lam_utt"]) * r_utt
        - float(params["lam_ds"]) * k_acc
        + float(params.get("lam_bpm", 0.08)) * bpm_smooth
    )
    return y_prior.astype(np.float32)


def interpolate_log_f0_np(log_f0: np.ndarray, vuv: np.ndarray, fallback_mean: float = 4.91) -> np.ndarray:
    """Linearly interpolate log-F0 across unvoiced regions for continuous C0 pitch targets."""
    T = len(log_f0)
    idx = np.where((vuv > 0.5) & np.isfinite(log_f0) & (log_f0 > 2.5))[0]
    if len(idx) == 0:
        return np.full(T, fallback_mean, dtype=np.float32)
    if len(idx) == 1:
        return np.full(T, float(log_f0[idx[0]]), dtype=np.float32)
    t = np.arange(T, dtype=np.float32)
    return np.interp(t, idx.astype(np.float32), log_f0[idx].astype(np.float32)).astype(np.float32)
