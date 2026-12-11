"""Master Colab GPU Runner for Baselines (GT + OpenJTalk) + Loops 3, 4, 5, 6, 7, 8!

Executes each loop cleanly with real-time streamed stdout (prevents Colab CLI idle timeout),
evaluates Held-out 42 utterances with cached UTMOS + Kotoba-Whisper,
exports self-contained ONNX models (dynamo=False), and writes /content/runs/all_loops_ledger.json.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

# Refresh kazetts package (including refiner.py)
with zipfile.ZipFile("/content/kazetts_pkg.zip", "r") as z:
    z.extractall("/content")

sys.path.insert(0, "/content")
from colab_eval_quality import evaluate_dir

RUNS = Path("/content/runs")
LEDGER_PATH = RUNS / "all_loops_ledger.json"
ledger = {}
if LEDGER_PATH.exists():
    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))


def save_ledger():
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")


def run_py(script: str, extra_env: dict | None = None):
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if extra_env:
        env.update(extra_env)
    t0 = time.time()
    print(f"\n========== RUNNING {script} {extra_env or {}} ==========", flush=True)
    proc = subprocess.Popen(
        [sys.executable, "-u", script],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"{script} failed with exit code {ret}")
    print(f"========== FINISHED {script} in {time.time()-t0:.1f}s ==========", flush=True)


# --- Baselines: Ground Truth ITA Val42 & Open JTalk Val42 ---
if "baseline_gt" not in ledger:
    ledger["baseline_gt"] = evaluate_dir(Path("/content/data/wavs"), RUNS / "baseline_gt/eval_quality.json", is_vocoder_only=True)
    save_ledger()

if "baseline_openjtalk" not in ledger:
    ledger["baseline_openjtalk"] = evaluate_dir(RUNS / "baseline_openjtalk/val_wavs", RUNS / "baseline_openjtalk/eval_quality.json", is_vocoder_only=False)
    save_ledger()

if "loop2_vocoder_v1" not in ledger:
    q2 = json.loads((RUNS / "loop2_vocoder_v1/eval_quality.json").read_text(encoding="utf-8"))["summary"]
    ledger["loop2_vocoder_v1"] = q2
    save_ledger()

# --- Loop 3: KazeAcoustic Baseline (NanoConv-JA-1M, no REPA, no exposure reg, no UTAU/IP) ---
if "loop3_acoustic_base" not in ledger:
    run_py("/content/colab_train_acoustic.py", {
        "RUN_NAME": "loop3_acoustic_base",
        "ACOUSTIC_STEPS": "2500",
        "USE_UTAU_BANK": "0",
        "USE_IP_HEAD": "0",
        "USE_REPA": "0",
        "USE_EXPOSURE_REG": "0",
    })
    ledger["loop3_acoustic_base"] = evaluate_dir(
        RUNS / "loop3_acoustic_base/val_e2e_wavs",
        RUNS / "loop3_acoustic_base/eval_quality.json",
    )
    save_ledger()

# --- Loop 4: Low-Resource Regularization + WavLM-Base+ REPA + Exposure-Bias Scheduled Sampling ---
if "loop4_repa_reg" not in ledger:
    run_py("/content/colab_train_acoustic.py", {
        "RUN_NAME": "loop4_repa_reg",
        "ACOUSTIC_STEPS": "3000",
        "USE_UTAU_BANK": "0",
        "USE_IP_HEAD": "0",
        "USE_REPA": "1",
        "USE_EXPOSURE_REG": "1",
    })
    ledger["loop4_repa_reg"] = evaluate_dir(
        RUNS / "loop4_repa_reg/val_e2e_wavs",
        RUNS / "loop4_repa_reg/eval_quality.json",
    )
    save_ledger()

# --- Loop 5: Joint End-to-End Acoustic + Vocoder Fine-Tuning (Eliminate Exposure Bias) ---
if "loop5_joint_ft" not in ledger:
    run_py("/content/colab_joint_finetune.py", {
        "RUN_NAME": "loop5_joint_ft",
        "ACOUSTIC_CKPT": str(RUNS / "loop4_repa_reg/acoustic_best.pt"),
        "VOCODER_CKPT": str(RUNS / "loop2_vocoder_v1/vocoder_best.pt"),
        "USE_UTAU_BANK": "0",
        "USE_IP_HEAD": "0",
        "JOINT_STEPS": "1200",
    })
    ledger["loop5_joint_ft"] = evaluate_dir(
        RUNS / "loop5_joint_ft/val_e2e_wavs",
        RUNS / "loop5_joint_ft/eval_quality.json",
    )
    save_ledger()

# --- Loop 6: Ultra-Compact Distilled Japanese G2P + Accent TCN (< 0.6MB ONNX!) ---
if "loop6_compact_g2p" not in ledger:
    run_py("/content/colab_train_compact_g2p.py")
    ledger["loop6_compact_g2p"] = json.loads((RUNS / "loop6_compact_g2p/summary.json").read_text(encoding="utf-8"))
    save_ledger()

# --- Loop 7: Mathematical Equivalence Compression (LiteSF-FreeV 0.662M -> ~0.38M Low-Rank + KD) ---
if "loop7_vocoder_compressed" not in ledger:
    run_py("/content/colab_compress_vocoder.py", {
        "TEACHER_CKPT": str(RUNS / "loop5_joint_ft/vocoder_joint.pt"),
        "COMPRESS_STEPS": "2500",
    })
    ledger["loop7_vocoder_compressed"] = evaluate_dir(
        RUNS / "loop7_vocoder_compressed/val_wavs",
        RUNS / "loop7_vocoder_compressed/eval_quality.json",
        is_vocoder_only=True,
    )
    save_ledger()

# --- Loop 8a: Cross-Domain Analogy (Neural-UTAU Prototype Bank + I/P-Frame Freq Warp + REPA) ---
if "loop8a_utau_ip" not in ledger:
    run_py("/content/colab_train_acoustic.py", {
        "RUN_NAME": "loop8a_utau_ip",
        "ACOUSTIC_STEPS": "3000",
        "USE_UTAU_BANK": "1",
        "USE_IP_HEAD": "1",
        "USE_REPA": "1",
        "USE_EXPOSURE_REG": "1",
        "VOCODER_CKPT": str(RUNS / "loop5_joint_ft/vocoder_joint.pt"),
    })
    ledger["loop8a_utau_ip"] = evaluate_dir(
        RUNS / "loop8a_utau_ip/val_e2e_wavs",
        RUNS / "loop8a_utau_ip/eval_quality.json",
    )
    save_ledger()

# --- Loop 8b: 1-Step Consistency Flow Mel Refiner (0.18M) on Best Acoustic Model ---
if "loop8b_refiner" not in ledger:
    s5 = ledger["loop5_joint_ft"]
    s8 = ledger["loop8a_utau_ip"]
    score5 = s5["utmos_mean"] - 2.0 * (s5["kana_cer_micro"] or 0.0)
    score8 = s8["utmos_mean"] - 2.0 * (s8["kana_cer_micro"] or 0.0)
    if score8 >= score5:
        best_ac_ckpt = str(RUNS / "loop8a_utau_ip/acoustic_best.pt")
        best_u, best_ip = "1", "1"
    else:
        best_ac_ckpt = str(RUNS / "loop5_joint_ft/acoustic_joint.pt")
        best_u, best_ip = "0", "0"
    run_py("/content/colab_train_refiner.py", {
        "RUN_NAME": "loop8b_refiner",
        "ACOUSTIC_CKPT": best_ac_ckpt,
        "VOCODER_CKPT": str(RUNS / "loop5_joint_ft/vocoder_joint.pt"),
        "USE_UTAU_BANK": best_u,
        "USE_IP_HEAD": best_ip,
        "REFINER_STEPS": "1500",
    })
    ledger["loop8b_refiner"] = evaluate_dir(
        RUNS / "loop8b_refiner/val_e2e_wavs",
        RUNS / "loop8b_refiner/eval_quality.json",
    )
    save_ledger()

# --- Export Final Self-Contained ONNX Models (dynamo=False) ---
print("\n========== EXPORTING FINAL SELF-CONTAINED ONNX MODELS ==========", flush=True)
import numpy as np, torch
from kazetts.kaze_acoustic import KazeAcousticModel
from kazetts.audio import N_FFT, N_MELS
from kazetts.g2p import VOCAB_SIZE
from kazetts.vocoder import LiteSFFreeVVocoder
from colab_compress_vocoder import LiteSFFreeVCompressed
from colab_export_all_onnx import AcousticEncoderONNX, AcousticDecoderONNX

EXPORT_DIR = RUNS / "final_onnx"
EXPORT_DIR.mkdir(parents=True, exist_ok=True)
stats = json.loads(Path("/content/features/stats.json").read_text(encoding="utf-8"))
mel_pinv = torch.from_numpy(np.load("/content/features/mel_pinv.npy"))

for tag, ckpt, u_flag, ip_flag in [
    ("base_1m", RUNS / "loop5_joint_ft/acoustic_joint.pt", False, False),
    ("utau_ip", RUNS / "loop8a_utau_ip/acoustic_best.pt", True, True),
]:
    ac = KazeAcousticModel(vocab_size=VOCAB_SIZE, use_utau_bank=u_flag, use_ip_head=ip_flag, dropout=0.0).eval()
    ac.load_state_dict(torch.load(ckpt, map_location="cpu"))
    enc = AcousticEncoderONNX(ac).eval()
    dec = AcousticDecoderONNX(ac, stats).eval()
    torch.onnx.export(
        enc, (torch.ones((1, 40), dtype=torch.long), torch.zeros((1,), dtype=torch.long)),
        str(EXPORT_DIR / f"acoustic_enc_{tag}.onnx"),
        input_names=["phoneme_ids", "style_id"], output_names=["h_enc", "log_dur"],
        dynamic_axes={"phoneme_ids": {0: "B", 1: "L"}, "h_enc": {0: "B", 2: "L"}, "log_dur": {0: "B", 1: "L"}},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    T = 200
    torch.onnx.export(
        dec,
        (torch.zeros((1, 128, T)), torch.ones((1, T), dtype=torch.long), torch.linspace(0, 1, T).unsqueeze(0), torch.ones((1, T)), torch.zeros((1, 1, T))),
        str(EXPORT_DIR / f"acoustic_dec_{tag}.onnx"),
        input_names=["h_exp", "ph_exp", "rel_pos", "log_dur_f", "b_prox"],
        output_names=["log_mel", "f0_hz", "vuv_prob"],
        dynamic_axes={k: {0: "B", 2: "T"} if k not in ("ph_exp", "rel_pos", "log_dur_f") else {0: "B", 1: "T"} for k in ["h_exp", "ph_exp", "rel_pos", "log_dur_f", "b_prox", "log_mel", "f0_hz", "vuv_prob"]},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )

T_d = 100
dummy_v = (torch.zeros(1, N_MELS, T_d), torch.full((1, 1, T_d), 220.0), torch.ones(1, 1, T_d), torch.zeros(1, N_FFT // 2 + 1, T_d), torch.zeros(1, N_FFT // 2 + 1, T_d))
voc5 = LiteSFFreeVVocoder(mel_pinv=mel_pinv).eval()
voc5.load_state_dict(torch.load(RUNS / "loop5_joint_ft/vocoder_joint.pt", map_location="cpu"))
torch.onnx.export(
    voc5, dummy_v, str(EXPORT_DIR / "vocoder_joint_0.66m.onnx"),
    input_names=["log_mel", "f0", "vuv", "noise_re", "noise_im"], output_names=["spec_re", "spec_im"],
    dynamic_axes={k: {0: "B", 2: "T"} for k in ["log_mel", "f0", "vuv", "noise_re", "noise_im", "spec_re", "spec_im"]},
    opset_version=17, do_constant_folding=True, dynamo=False,
)

voc7 = LiteSFFreeVCompressed(mel_pinv=mel_pinv).eval()
voc7.load_state_dict(torch.load(RUNS / "loop7_vocoder_compressed/vocoder_compressed_best.pt", map_location="cpu"))
torch.onnx.export(
    voc7, dummy_v, str(EXPORT_DIR / "vocoder_compressed_0.38m.onnx"),
    input_names=["log_mel", "f0", "vuv", "noise_re", "noise_im"], output_names=["spec_re", "spec_im"],
    dynamic_axes={k: {0: "B", 2: "T"} for k in ["log_mel", "f0", "vuv", "noise_re", "noise_im", "spec_re", "spec_im"]},
    opset_version=17, do_constant_folding=True, dynamo=False,
)

with zipfile.ZipFile(RUNS / "final_deliverables.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
    for f in sorted(EXPORT_DIR.glob("*.onnx")):
        z.write(f, f"onnx/{f.name}")
    for f in [RUNS / "loop6_compact_g2p/compact_accent_tcn.onnx", RUNS / "loop6_compact_g2p/mora_vocab.zbin", LEDGER_PATH]:
        if f.exists():
            z.write(f, f.name)

print("ALL LOOPS 3..8 + ONNX EXPORTS COMPLETE!", flush=True)
print(json.dumps(ledger, indent=2, ensure_ascii=False), flush=True)
