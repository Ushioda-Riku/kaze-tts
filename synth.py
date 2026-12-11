"""KazeTTS v3 Free-Text Japanese Speech Synthesizer (Single-Thread CPU, ~110-125x Realtime).

Usage:
  # Single sentence (saves to runs/synth/ and optionally plays on Windows)
  .\\.venv\\Scripts\\python.exe synth.py "こんにちは、今日もいい天気ですね。" --play

  # Specify style (rec=朗読, emo=感情/会話), speed, and output path
  .\\.venv\\Scripts\\python.exe synth.py "せんせいあのね" --style emo --speed 1.0 --out my.wav --play

  # Interactive mode (no text argument)
  .\\.venv\\Scripts\\python.exe synth.py --play
"""
from __future__ import annotations

import argparse
import datetime
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

# Ensure repo root is on sys.path even when invoked without PYTHONPATH=.
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import soundfile as sf

from kazetts.audio import SR
from scripts.bench_e2e_win import pin_to_pcore_win11
from scripts.bench_e2e_win_v3 import KazeTTSv3Engine


def play_wav_windows(wav_path: Path) -> None:
    try:
        import winsound
        winsound.PlaySound(str(wav_path), winsound.SND_FILENAME)
    except Exception as e:
        print(f"[warn] Could not play audio: {e}")


def main() -> None:
    parser = argparse.ArgumentParser(description="KazeTTS v3 Japanese CPU TTS")
    parser.add_argument("text", nargs="?", default="", help="Japanese text to synthesize (omit for interactive mode)")
    parser.add_argument("--style", choices=["rec", "emo"], default="rec", help="Style: rec (朗読) or emo (感情/会話)")
    parser.add_argument("--speed", type=float, default=1.0, help="Speaking speed (1.0=normal, >1.0=faster, <1.0=slower)")
    parser.add_argument("--out", type=str, default="", help="Output WAV path")
    parser.add_argument("--play", action="store_true", help="Play WAV immediately after synthesis (Windows)")
    parser.add_argument("--ckpt", type=Path, default=REPO_ROOT / "checkpoints" / "final_v4", help="Checkpoint directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for vocoder noise")
    args = parser.parse_args()

    pin_to_pcore_win11(0)
    engine = KazeTTSv3Engine(args.ckpt, vocoder_name="vocoder_micro_fp32.onnx")
    _ = engine.synthesize("テスト", style_id=1)

    out_dir = REPO_ROOT / "runs" / "synth"
    out_dir.mkdir(parents=True, exist_ok=True)
    style_id = 1 if args.style == "rec" else 2
    dur_scale = 1.0 / max(args.speed, 0.25)

    def run_one(text: str, out_path: Path) -> None:
        t0 = time.perf_counter()
        wav, _, _, _, _ = engine.synthesize(text, style_id=style_id, seed=args.seed, dur_scale=dur_scale)
        t1 = time.perf_counter()
        sf.write(out_path, wav, SR, subtype="PCM_16")
        sec = len(wav) / float(SR)
        ms = (t1 - t0) * 1000.0
        rtf = (t1 - t0) / max(sec, 1e-6)
        print(f"Saved: {out_path} ({sec:.2f}s audio | {ms:.1f}ms | {1.0/max(rtf,1e-9):.1f}x realtime)")
        if args.play:
            play_wav_windows(out_path)

    if args.text.strip():
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_p = Path(args.out) if args.out else (out_dir / f"kaze_{ts}.wav")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        run_one(args.text.strip(), out_p)
        return

    print("=== KazeTTS v3 Interactive Mode (type Japanese text, or 'q' to quit) ===")
    print("Tip: prefix with '/emo ' or '/rec ' to switch style on the fly.")
    idx = 1
    while True:
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line or line.lower() in ("q", "quit", "exit"):
            break
        if line.startswith("/emo "):
            style_id = 2
            line = line[5:].strip()
        elif line.startswith("/rec "):
            style_id = 1
            line = line[5:].strip()
        if not line:
            continue
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_p = out_dir / f"kaze_{ts}_{idx:03d}.wav"
        run_one(line, out_p)
        idx += 1


if __name__ == "__main__":
    main()
