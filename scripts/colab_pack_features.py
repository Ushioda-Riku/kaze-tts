"""Pack ITA train/val features (without raw wavs) into a compact torch file for GPGPU Blackwell training."""
import json
from pathlib import Path
import numpy as np
import torch

DATA_DIR = Path("/content/ita_24k")
FEAT_DIR = DATA_DIR / "features"

stats = json.loads((DATA_DIR / "stats.json").read_text(encoding="utf-8"))
pack = {"stats": stats, "train": [], "val": []}

for split in ("train", "val"):
    rows = [json.loads(l) for l in (DATA_DIR / f"metadata_{split}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:
        npz = np.load(FEAT_DIR / f"{r['utt_id']}.npz")
        pack[split].append({
            "utt_id": r["utt_id"],
            "subset": r.get("subset", "recitation"),
            "phoneme_ids": np.array(r["phoneme_ids"], dtype=np.int16),
            "log_mel": npz["log_mel"].astype(np.float16),
            "f0": npz["f0"].astype(np.float16),
            "log_f0": npz["log_f0"].astype(np.float16),
            "vuv": npz["vuv"].astype(np.uint8),
            "energy": npz["energy"].astype(np.float16),
            "repa": np.zeros((1, 1), dtype=np.float16),
        })

out_p = Path("/content/kaze_feat_lite.pt")
torch.save(pack, out_p)
print(f"Saved {out_p}: {out_p.stat().st_size / (1024**2):.2f} MB (train={len(pack['train'])}, val={len(pack['val'])})")
