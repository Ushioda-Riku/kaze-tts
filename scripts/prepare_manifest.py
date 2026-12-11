import json
import os
import wave
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
WAV_DIR = DATA_DIR / "raw_wavs"


def parse_transcripts(path: Path):
    items = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue
            utt_id, rest = line.split(":", 1)
            if "," in rest:
                text, kana = rest.split(",", 1)
            else:
                text, kana = rest, ""
            items[utt_id.strip()] = {
                "text": text.strip(),
                "kana": kana.strip(),
            }
    return items


def main():
    emo = parse_transcripts(DATA_DIR / "emotion_transcript_utf8.txt")
    rec = parse_transcripts(DATA_DIR / "recitation_transcript_utf8.txt")
    all_tr = {**emo, **rec}

    records = []
    missing_tr = []
    missing_wav = []

    for utt_id, info in sorted(all_tr.items()):
        wav_path = WAV_DIR / f"{utt_id}.wav"
        if not wav_path.exists():
            missing_wav.append(utt_id)
            continue
        with wave.open(str(wav_path), "rb") as w:
            sr = w.getframerate()
            ch = w.getnchannels()
            nframes = w.getnframes()
            dur = nframes / float(sr)
        subset = "emotion" if utt_id.startswith("EMOTION") else "recitation"
        records.append({
            "utt_id": utt_id,
            "subset": subset,
            "wav_path": str(wav_path),
            "sr": sr,
            "channels": ch,
            "duration_sec": round(dur, 4),
            "text": info["text"],
            "kana": info["kana"],
        })

    for wav_file in sorted(WAV_DIR.glob("*.wav")):
        if wav_file.stem not in all_tr:
            missing_tr.append(wav_file.stem)

    # Deterministic stratified train/val split:
    # Hold out 10 from EMOTION100 (every 10th) + 32 from RECITATION324 (every 10th) = 42 val, 382 train
    train_recs, val_recs = [], []
    emo_idx, rec_idx = 0, 0
    for r in records:
        if r["subset"] == "emotion":
            emo_idx += 1
            if emo_idx % 10 == 0:
                val_recs.append(r)
            else:
                train_recs.append(r)
        else:
            rec_idx += 1
            if rec_idx % 10 == 0:
                val_recs.append(r)
            else:
                train_recs.append(r)

    with open(DATA_DIR / "manifest_all.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(DATA_DIR / "manifest_train.jsonl", "w", encoding="utf-8") as f:
        for r in train_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(DATA_DIR / "manifest_val.jsonl", "w", encoding="utf-8") as f:
        for r in val_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    total_dur = sum(r["duration_sec"] for r in records)
    train_dur = sum(r["duration_sec"] for r in train_recs)
    val_dur = sum(r["duration_sec"] for r in val_recs)
    print(f"Total matched: {len(records)} ({total_dur/60:.2f} min)")
    print(f"Train: {len(train_recs)} ({train_dur/60:.2f} min), Val: {len(val_recs)} ({val_dur/60:.2f} min)")
    print(f"Missing wav: {len(missing_wav)}, Missing transcript: {len(missing_tr)}")


if __name__ == "__main__":
    main()
