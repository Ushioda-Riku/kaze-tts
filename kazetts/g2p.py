"""Japanese G2P with explicit pitch-accent prosody symbols (Kurihara / piper-plus compatible).

Uses pyopenjtalk-plus as the gold-standard teacher frontend during preprocessing/training,
and provides a unified phoneme+prosody symbol vocabulary so our < 2MB distilled compact G2P
(Loop 6) can drop-in replace Open JTalk with zero changes to downstream acoustic models.
"""
from __future__ import annotations

import re
from typing import List, Tuple

# Unified phoneme + Japanese pitch-accent prosody inventory
# Prosody symbols:
#   ^ : BOS, $ : EOS, ? : question EOS
#   _ : pause (pau)
#   # : accent phrase boundary
#   [ : pitch rise (L -> H)
#   ] : pitch fall / accent nucleus (H -> L)
SPECIAL_SYMBOLS = ["<pad>", "<unk>", "^", "$", "?", "_", "#", "[", "]"]

PHONEME_SYMBOLS = [
    "a", "i", "u", "e", "o",
    "A", "I", "U", "E", "O",  # devoiced vowels
    "N", "cl",
    "k", "ky", "kw", "g", "gy", "gw",
    "s", "sh", "z", "j",
    "t", "ts", "ty", "ch", "d", "dy",
    "n", "ny",
    "h", "hy", "f", "b", "by", "p", "py",
    "m", "my",
    "y", "r", "ry", "w", "v",
]

VOCAB = SPECIAL_SYMBOLS + PHONEME_SYMBOLS
SYM2ID = {s: i for i, s in enumerate(VOCAB)}
ID2SYM = {i: s for i, s in enumerate(VOCAB)}
VOCAB_SIZE = len(VOCAB)

_RE_PHONEME = re.compile(r"\-(.*?)\+")
_RE_A1 = re.compile(r"/A:([0-9\-]+)\+")
_RE_A2 = re.compile(r"\+([0-9]+)\+")
_RE_A3 = re.compile(r"\+([0-9]+)/")
_RE_F1 = re.compile(r"/F:([0-9]+)_")
_RE_F3 = re.compile(r"#([0-9]+)_")


def _extract_num(pattern: re.Pattern, text: str, default: int = -50) -> int:
    m = pattern.search(text)
    if not m:
        return default
    try:
        return int(m.group(1))
    except ValueError:
        return default


def text_to_phonemes_openjtalk(text: str) -> List[str]:
    """Extract Japanese phonemes + pitch-accent prosody symbols via pyopenjtalk."""
    import pyopenjtalk

    labels = pyopenjtalk.extract_fullcontext(text)
    n = len(labels)
    out: List[str] = []

    for i, lab in enumerate(labels):
        m = _RE_PHONEME.search(lab)
        if not m:
            continue
        p3 = m.group(1)

        if p3 == "sil":
            if i == 0:
                out.append("^")
            elif i == n - 1:
                e3 = _extract_num(re.compile(r"!([0-9]+)_"), lab, 0)
                if e3 == 1 or text.rstrip().endswith(("?", "？")):
                    out.append("?")
                else:
                    out.append("$")
            continue
        elif p3 == "pau":
            out.append("_")
            continue
        else:
            out.append(p3)

        # Prosody extraction (Kurihara et al. 2021 / piper-plus standard)
        a1 = _extract_num(_RE_A1, lab)
        a2 = _extract_num(_RE_A2, lab)
        a3 = _extract_num(_RE_A3, lab)
        f1 = _extract_num(_RE_F1, lab)

        if i + 1 < n:
            next_lab = labels[i + 1]
            a2_next = _extract_num(_RE_A2, next_lab)
        else:
            a2_next = -50

        if a3 == 1 and a2_next == 1 and p3 in ("a", "i", "u", "e", "o", "A", "I", "U", "E", "O", "N", "cl"):
            out.append("#")
        elif a1 == 0 and a2_next == a2 + 1 and a2 != f1:
            out.append("]")
        elif a2 == 1 and a2_next == 2:
            out.append("[")

    return out


def phonemes_to_ids(phonemes: List[str]) -> List[int]:
    unk = SYM2ID["<unk>"]
    return [SYM2ID.get(p, unk) for p in phonemes]


def ids_to_phonemes(ids: List[int]) -> List[str]:
    return [ID2SYM.get(i, "<unk>") for i in ids]


def text_to_ids_openjtalk(text: str) -> Tuple[List[int], List[str]]:
    ph = text_to_phonemes_openjtalk(text)
    return phonemes_to_ids(ph), ph
