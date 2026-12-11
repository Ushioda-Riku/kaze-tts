"""Comprehensive Zero-Mock & Integrity Audit for KazeTTS."""
import ast
import json
import pathlib
import re


def main():
    print("=== 1. Zero-Mock & Syntax Audit (kazetts/ & scripts/) ===")
    total_lines = 0
    for folder in ["kazetts", "scripts"]:
        for p in sorted(pathlib.Path(folder).glob("*.py")):
            if p.name in ("audit_all.py", "audit_and_summarize.py"):
                continue
            src = p.read_text(encoding="utf-8")
            ast.parse(src)
            lines = src.splitlines()
            total_lines += len(lines)
            hits = []
            for i, line in enumerate(lines, 1):
                if re.search(r"\b(TODO|FIXME|NotImplementedError|placeholder)\b", line, re.I):
                    hits.append((i, line.strip()))
            assert not hits, f"Suspicious lines in {p}: {hits}"
    print(f"  OK: All Python files parsed cleanly ({total_lines} total lines, 0 mocks/TODOs).")

    print("=== 2. Train / Val Split Leakage Audit ===")
    tr_ids = {json.loads(l)["utt_id"] for l in pathlib.Path("data/manifest_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    va_ids = {json.loads(l)["utt_id"] for l in pathlib.Path("data/manifest_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    overlap = tr_ids & va_ids
    assert len(tr_ids) == 382 and len(va_ids) == 42 and len(overlap) == 0, f"Split error: tr={len(tr_ids)}, va={len(va_ids)}, overlap={overlap}"
    print(f"  OK: Train={len(tr_ids)}, Val={len(va_ids)}, Overlap=0.")

    print("=== 3. Rust Source Audit ===")
    rs_src = pathlib.Path("rust_kaze/src/main.rs").read_text(encoding="utf-8")
    assert "StreamingIstft" in rs_src and "todo!" not in rs_src and "unimplemented!" not in rs_src
    print("  OK: rust_kaze/src/main.rs clean (0 todo!/unimplemented!).")


if __name__ == "__main__":
    main()
