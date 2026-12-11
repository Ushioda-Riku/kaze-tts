"""Loop 10: Master Local Verification & Benchmark Suite for KazeTTS."""
import json
import subprocess
import sys
from pathlib import Path


def run(cmd, cwd="."):
    print(f"\n>>> {' '.join(cmd)}")
    subprocess.check_call(cmd, cwd=cwd)


def main():
    py = sys.executable
    # 1. Zero-mock & split leakage audit
    run([py, "scripts/audit_all.py"])

    # 2. Windows single-thread CPU benchmark (Baseline)
    ckpt = Path("checkpoints/loop3")
    if (ckpt / "vocoder_fp32.onnx").exists():
        run([py, "scripts/bench_e2e_win.py", "--ckpt_dir", str(ckpt), "--out_dir", "runs/loop3_baseline"])
        run([py, "scripts/quantize_onnx.py", str(ckpt)])

    # 3. Ultra-Light G2P benchmark
    run([py, "scripts/train_mini_jg2p_v3.py"])

    # 4. Rust SIMD iSTFT benchmark
    rust_exe = Path("rust_kaze/target/release/kaze_tts_rust.exe")
    if rust_exe.exists():
        run([str(rust_exe)])

    print("\n=== Loop 10 Local Suite Completed ===")


if __name__ == "__main__":
    main()
