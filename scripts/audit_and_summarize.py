"""Zero-Mock Code Audit & Loop Metrics Verification Script."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BANNED_PATTERNS = [
    re.compile(r"\bTODO\b", re.IGNORECASE),
    re.compile(r"\bFIXME\b", re.IGNORECASE),
    re.compile(r"\bplaceholder\b", re.IGNORECASE),
    re.compile(r"\bmock\b", re.IGNORECASE),
    re.compile(r"NotImplementedError"),
]


def audit_files():
    issues = []
    scanned = 0
    for folder in ["kazetts", "scripts", "rust_infer/src"]:
        p = ROOT / folder
        if not p.exists():
            continue
        for f in sorted(p.rglob("*")):
            if f.suffix not in {".py", ".rs"} or f.name == "audit_and_summarize.py":
                continue
            scanned += 1
            text = f.read_text(encoding="utf-8", errors="ignore")
            if f.suffix == ".py":
                try:
                    ast.parse(text)
                except SyntaxError as e:
                    issues.append({"file": str(f), "type": "SyntaxError", "detail": str(e)})
            for lineno, line in enumerate(text.splitlines(), 1):
                for pat in BANNED_PATTERNS:
                    if pat.search(line):
                        issues.append({
                            "file": str(f.relative_to(ROOT)),
                            "line": lineno,
                            "pattern": pat.pattern,
                            "text": line.strip()[:120],
                        })
    print(f"Audited {scanned} source files (.py/.rs). Issues found: {len(issues)}")
    for iss in issues:
        print("  ISSUE:", iss)
    return issues


if __name__ == "__main__":
    audit_files()
