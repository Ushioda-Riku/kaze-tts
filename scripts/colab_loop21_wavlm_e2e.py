"""Loop 21 (Colab T4): Loop 18 High-Clarity Acoustic + WavLM-FreeV + Direct End-to-End WavLM-Base+ Perceptual Fine-tuning.

Also tests duration_scale ablation (1.0 vs 1.15) and evaluates Held-out 42 + OOD 30 sentences.
"""
from __future__ import annotations

import copy
import gc
import json
import re
import sys
import time
import unicodedata
import zipfile
from pathlib import Path

import jiwer
import librosa
import numpy as np
import pyopenjtalk
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import WavLMModel, pipeline as hf_pipeline

sys.path.insert(0, "/content")
from kazetts.acoustic import NanoConvAcousticModel
from kazetts.audio import HOP_LENGTH, N_FFT, N_MELS, SR, build_mel_basis, build_mel_pinv
from kazetts.g2p import VOCAB_SIZE, text_to_ids_openjtalk
from kazetts.losses import MultiResSTFTLoss, vuv_weighted_anti_wrapping_phase_loss
from kazetts.ood_benchmark import OOD_30_SENTENCES
from kazetts.vocoder import LiteSFFreeVVocoder
from scripts.colab_eval_quality import evaluate_dir

DATA_DIR = Path("/content/ita_24k")
FEAT_DIR = DATA_DIR / "features"
PROSODY_IDS = {0, 2, 3, 4, 6, 7, 8}


def to_kana(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"[^ァ-ヴー]", "", pyopenjtalk.g2p(text, kana=True))


class Loop21Dataset(torch.utils.data.Dataset):
    def __init__(self, rows: list[dict], stats: dict):
        self.items = []
        self.weights = []
        mel_m = np.array(stats["mel_mean"], dtype=np.float32)[:, None]
        mel_s = np.array(stats["mel_std"], dtype=np.float32)[:, None]
        f0_m, f0_s = float(stats["log_f0_mean"]), float(stats["log_f0_std"])
        en_m, en_s = float(stats["energy_mean"]), float(stats["energy_std"])
        ctc_durs = json.loads(Path("/content/ctc_alignments_424.json").read_text(encoding="utf-8"))
        for r in rows:
            uid = r["utt_id"]
            npz = np.load(FEAT_DIR / f"{uid}.npz")
            ph = np.array(r["phoneme_ids"], dtype=np.int64)
            T = npz["log_mel"].shape[1]
            self.items.append({
                "utt_id": uid,
                "subset": r.get("subset", "recitation"),
                "ph_ids": ph,
                "dur": np.array(ctc_durs[uid], dtype=np.int64),
                "ac_mask": np.array([0.0 if int(p) in PROSODY_IDS else 1.0 for p in ph], dtype=np.float32),
                "mel_norm": ((npz["log_mel"] - mel_m) / mel_s).astype(np.float32),
                "f0_norm": ((npz["log_f0"] - f0_m) / f0_s).astype(np.float32),
                "f0_hz": npz["f0"].astype(np.float32)[:T],
                "vuv": npz["vuv"].astype(np.float32),
                "en_norm": ((npz["energy"] - en_m) / en_s).astype(np.float32),
                "wav": npz["wav"].astype(np.float32)[: T * HOP_LENGTH],
            })
            self.weights.append(1.5 if r.get("subset") == "emotion" else 1.0)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def collate_l21(batch):
    B = len(batch)
    mp = max(len(x["ph_ids"]) for x in batch)
    mt = max(x["mel_norm"].shape[1] for x in batch)
    ph = torch.zeros((B, mp), dtype=torch.long)
    du = torch.zeros((B, mp), dtype=torch.long)
    am = torch.zeros((B, mp), dtype=torch.float32)
    mel = torch.zeros((B, N_MELS, mt), dtype=torch.float32)
    f0n = torch.zeros((B, 1, mt), dtype=torch.float32)
    f0h = torch.zeros((B, 1, mt), dtype=torch.float32)
    vuv = torch.zeros((B, 1, mt), dtype=torch.float32)
    en = torch.zeros((B, 1, mt), dtype=torch.float32)
    fm = torch.zeros((B, 1, mt), dtype=torch.float32)
    wav = torch.zeros((B, mt * HOP_LENGTH), dtype=torch.float32)
    tl = torch.zeros((B,), dtype=torch.long)
    for b, x in enumerate(batch):
        pl, t = len(x["ph_ids"]), x["mel_norm"].shape[1]
        ph[b, :pl] = torch.from_numpy(x["ph_ids"])
        du[b, :pl] = torch.from_numpy(x["dur"])
        am[b, :pl] = torch.from_numpy(x["ac_mask"])
        mel[b, :, :t] = torch.from_numpy(x["mel_norm"])
        f0n[b, 0, :t] = torch.from_numpy(x["f0_norm"])
        f0h[b, 0, :t] = torch.from_numpy(x["f0_hz"])
        vuv[b, 0, :t] = torch.from_numpy(x["vuv"])
        en[b, 0, :t] = torch.from_numpy(x["en_norm"])
        fm[b, 0, :t] = 1.0
        wav[b, : len(x["wav"])] = torch.from_numpy(x["wav"])
        tl[b] = t
    return ph, du, am, mel, f0n, f0h, vuv, en, fm, wav, tl


def wavlm_loss(wavlm: WavLMModel, wh24: torch.Tensor, wg24: torch.Tensor) -> torch.Tensor:
    tl = (wh24.shape[-1] * 2) // 3
    wh16 = F.interpolate(wh24.unsqueeze(1), size=tl, mode="linear", align_corners=False).squeeze(1)
    wg16 = F.interpolate(wg24.unsqueeze(1), size=tl, mode="linear", align_corners=False).squeeze(1)
    with torch.no_grad():
        og = wavlm(wg16, output_hidden_states=True)
        fg = torch.stack([og.hidden_states[l] for l in (6, 7, 8, 9)], dim=0).mean(dim=0)
    oh = wavlm(wh16, output_hidden_states=True)
    fh = torch.stack([oh.hidden_states[l] for l in (6, 7, 8, 9)], dim=0).mean(dim=0)
    return (1.0 - F.cosine_similarity(fh, fg, dim=-1)).mean() + 0.1 * F.l1_loss(fh, fg)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stats = json.loads((DATA_DIR / "stats.json").read_text(encoding="utf-8"))
    mel_m_t = torch.tensor(stats["mel_mean"], device=device).view(1, N_MELS, 1)
    mel_s_t = torch.tensor(stats["mel_std"], device=device).view(1, N_MELS, 1)
    f0_mean_val, f0_std_val = float(stats["log_f0_mean"]), float(stats["log_f0_std"])
    mel_pinv = torch.from_numpy(build_mel_pinv(build_mel_basis(), rcond=1e-4)).to(device)
    win = torch.hann_window(N_FFT, device=device)

    with zipfile.ZipFile("/content/loop18_out.zip", "r") as zf:
        zf.extract("checkpoints/acoustic_loop18_joint_freev.pt", "/content/tmp_l18")

    ac = NanoConvAcousticModel(vocab_size=VOCAB_SIZE, dropout=0.20).to(device)
    ac.load_state_dict(torch.load("/content/tmp_l18/checkpoints/acoustic_loop18_joint_freev.pt", map_location=device))
    for p in ac.dur_pred.parameters():
        p.requires_grad = False

    voc = LiteSFFreeVVocoder(mel_pinv=mel_pinv).to(device)
    voc.load_state_dict(torch.load("/content/vocoder_wavlm_freev.pt", map_location=device))

    ema_ac = copy.deepcopy(ac).eval()
    ema_voc = copy.deepcopy(voc).eval()

    wavlm = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").to(device).eval()
    for p in wavlm.parameters():
        p.requires_grad = False
    mrstft = MultiResSTFTLoss().to(device)

    tr_rows = [json.loads(l) for l in (DATA_DIR / "metadata_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    va_rows = [json.loads(l) for l in (DATA_DIR / "metadata_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ds_tr = Loop21Dataset(tr_rows, stats)
    loader = DataLoader(ds_tr, batch_size=12, sampler=WeightedRandomSampler(ds_tr.weights, len(ds_tr), replacement=True), collate_fn=collate_l21, drop_last=True)

    opt = torch.optim.AdamW([
        {"params": [p for p in ac.parameters() if p.requires_grad], "lr": 4e-5, "weight_decay": 0.02},
        {"params": voc.parameters(), "lr": 1.0e-4, "weight_decay": 0.01},
    ], betas=(0.8, 0.99))

    steps = 400
    seg_f = 80  # 0.8s window for WavLM context
    t0 = time.time()
    step = 0
    print(f"=== LOOP 21: Direct E2E WavLM-Base+ Joint Fine-tuning ({steps} steps) ===", flush=True)
    while step < steps:
        for batch in loader:
            if step >= steps:
                break
            step += 1
            ph, du, am, mel, f0n, f0h, vuv, en, fm, wav, tl = [x.to(device) for x in batch]
            B = ph.size(0)
            ac.train(); voc.train()

            if step % 2 == 0:
                out = ac(ph, durations_gt=du, f0_gt_norm=None, vuv_gt=None, energy_gt_norm=None)
            else:
                out = ac(ph, durations_gt=du, f0_gt_norm=f0n, vuv_gt=vuv, energy_gt_norm=en, cond_noise_std=0.12)
            pred_lm = out["mel_final"] * mel_s_t + mel_m_t

            mel_s = torch.zeros((B, N_MELS, seg_f), device=device)
            f0_s = torch.zeros((B, 1, seg_f), device=device)
            vuv_s = torch.zeros((B, 1, seg_f), device=device)
            wav_s = torch.zeros((B, seg_f * HOP_LENGTH), device=device)
            for b in range(B):
                t_len = int(tl[b].item())
                if t_len > seg_f:
                    s = int(torch.randint(0, t_len - seg_f, (1,)).item())
                    mel_s[b] = pred_lm[b, :, s : s + seg_f]
                    f0_s[b] = f0h[b, :, s : s + seg_f]
                    vuv_s[b] = vuv[b, :, s : s + seg_f]
                    wav_s[b] = wav[b, s * HOP_LENGTH : (s + seg_f) * HOP_LENGTH]
                else:
                    mel_s[b, :, :t_len] = pred_lm[b, :, :t_len]
                    f0_s[b, :, :t_len] = f0h[b, :, :t_len]
                    vuv_s[b, :, :t_len] = vuv[b, :, :t_len]
                    wav_s[b, : t_len * HOP_LENGTH] = wav[b, : t_len * HOP_LENGTH]

            n_re = torch.randn((B, 513, seg_f), device=device)
            n_im = torch.randn((B, 513, seg_f), device=device)
            w_hat, s_re, s_im = voc.synthesize_torch(mel_s, f0_s, vuv_s, n_re, n_im)
            stft_gt = torch.stft(wav_s, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT, window=win, center=True, return_complex=True)[..., :seg_f]

            l_mr = mrstft(w_hat, wav_s)
            l_ph = vuv_weighted_anti_wrapping_phase_loss(stft_gt.real, stft_gt.imag, s_re, s_im, vuv_s)
            l_wlm = wavlm_loss(wavlm, w_hat, wav_s)
            f_denom = (fm.sum() * N_MELS).clamp(min=1.0)
            l_ac = ((out["mel_final"] - mel).abs() * fm).sum() / f_denom

            loss = 10.0 * l_mr + 6.0 * l_ph + 12.0 * l_wlm + 6.0 * l_ac
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(ac.parameters()) + list(voc.parameters()), 1.0)
            opt.step()

            with torch.no_grad():
                for ep, p in zip(ema_ac.parameters(), ac.parameters()):
                    ep.data.mul_(0.996).add_(p.data, alpha=0.004)
                for ep, p in zip(ema_voc.parameters(), voc.parameters()):
                    ep.data.mul_(0.996).add_(p.data, alpha=0.004)
            if step % 150 == 0 or step == steps:
                print(f"  [Loop21 {step:3d}/{steps} {time.time()-t0:.1f}s] MR={l_mr.item():.3f} WavLM={l_wlm.item():.3f} AcMel={l_ac.item():.3f}", flush=True)

    del wavlm
    gc.collect()
    torch.cuda.empty_cache()

    ema_ac.eval(); ema_voc.eval()
    torch.save(ema_ac.state_dict(), "/content/acoustic_loop21_wavlm.pt")
    torch.save(ema_voc.state_dict(), "/content/vocoder_loop21_wavlm.pt")

    # Synthesize Val 42 (dur_scale=1.0 and dur_scale=1.15) & OOD 30
    for dscale, tag in [(1.0, "loop21_wavlm_e2e_d100"), (1.15, "loop21_wavlm_e2e_d115")]:
        wdir = Path(f"/content/eval_{tag}")
        wdir.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            for r in va_rows:
                ph = torch.tensor([r["phoneme_ids"]], dtype=torch.long, device=device)
                out = ema_ac(ph, duration_scale=dscale)
                lm = out["mel_final"] * mel_s_t + mel_m_t
                vb = (out["vuv_prob"] > 0.5).float()
                f0h = torch.exp(out["log_f0_pred"] * f0_std_val + f0_mean_val) * vb
                wh, _, _ = ema_voc.synthesize_torch(lm, f0h, vb)
                sf.write(wdir / f"{r['utt_id']}.wav", wh.squeeze(0).cpu().numpy(), SR, subtype="PCM_16")

    ood_dir = Path("/content/eval_loop21_ood30")
    ood_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for uid, text in OOD_30_SENTENCES:
            ids, _ = text_to_ids_openjtalk(text)
            ph = torch.tensor([ids], dtype=torch.long, device=device)
            out = ema_ac(ph, duration_scale=1.10)
            lm = out["mel_final"] * mel_s_t + mel_m_t
            vb = (out["vuv_prob"] > 0.5).float()
            f0h = torch.exp(out["log_f0_pred"] * f0_s + f0_m) * vb
            wh, _, _ = ema_voc.synthesize_torch(lm, f0h, vb)
            sf.write(ood_dir / f"{uid}.wav", wh.squeeze(0).cpu().numpy(), SR, subtype="PCM_16")

    utmos_m = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).cuda().eval()
    asr_p = hf_pipeline(
        "automatic-speech-recognition",
        model="kotoba-tech/kotoba-whisper-v2.0",
        device="cuda",
        dtype=torch.float16,
        generate_kwargs={"language": "japanese", "task": "transcribe"},
    )

    sums = {}
    for tag in ["loop21_wavlm_e2e_d100", "loop21_wavlm_e2e_d115"]:
        sums[tag] = evaluate_dir(Path(f"/content/eval_{tag}"), Path(f"/content/quality_{tag}.json"), is_vocoder_only=False, skip_asr=False, asr_pipe=asr_p, utmos_model=utmos_m)

    tot_e = tot_r = 0
    ood_u = []
    for uid, text in OOD_30_SENTENCES:
        w16, _ = librosa.load(ood_dir / f"{uid}.wav", sr=16000, mono=True)
        with torch.no_grad():
            u = float(utmos_m(torch.from_numpy(w16).unsqueeze(0).cuda(), 16000).item())
        hyp = asr_p({"array": w16.astype(np.float32), "sampling_rate": 16000})["text"].strip()
        rk, hk = to_kana(text), to_kana(hyp)
        res = jiwer.process_characters(rk, hk)
        tot_e += res.substitutions + res.deletions + res.insertions
        tot_r += max(1, len(rk))
        ood_u.append(u)
    sums["loop21_ood30_d110"] = {"utmos_mean": round(float(np.mean(ood_u)), 4), "kana_cer_micro": round(tot_e / max(1, tot_r), 4)}
    Path("/content/loop21_summary.json").write_text(json.dumps(sums, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== LOOP 21 SUMMARY ===", flush=True)
    print(json.dumps(sums, ensure_ascii=False, indent=2), flush=True)

    # Export Loop 21 ONNX
    from scripts.colab_export_e2e import AcousticDecoderONNX, AcousticEncoderONNX
    out_onnx = Path("/content/loop21_onnx")
    out_onnx.mkdir(parents=True, exist_ok=True)
    enc = AcousticEncoderONNX(ema_ac.cpu()).eval()
    dec = AcousticDecoderONNX(ema_ac.cpu(), stats).eval()
    torch.onnx.export(enc, (torch.randint(1, VOCAB_SIZE, (1, 32), dtype=torch.long),), str(out_onnx / "acoustic_enc_fp32.onnx"), input_names=["phoneme_ids"], output_names=["h_enc", "log_dur"], dynamic_axes={"phoneme_ids": {1: "T_p"}, "h_enc": {2: "T_p"}, "log_dur": {1: "T_p"}}, opset_version=17, do_constant_folding=True, dynamo=False)
    torch.onnx.export(dec, (torch.randn(1, 128, 100), torch.rand(1, 1, 100), torch.rand(1, 1, 100)), str(out_onnx / "acoustic_dec_fp32.onnx"), input_names=["h_exp", "rel_pos", "log_dur_exp"], output_names=["log_mel", "f0_hz", "vuv"], dynamic_axes={"h_exp": {2: "T"}, "rel_pos": {2: "T"}, "log_dur_exp": {2: "T"}, "log_mel": {2: "T"}, "f0_hz": {2: "T"}, "vuv": {2: "T"}}, opset_version=17, do_constant_folding=True, dynamo=False)
    dummy_v = (torch.randn(1, 80, 100), torch.full((1, 1, 100), 220.0), torch.ones(1, 1, 100), torch.randn(1, 513, 100), torch.randn(1, 513, 100))
    dyn_v = {"log_mel": {2: "T"}, "f0": {2: "T"}, "vuv": {2: "T"}, "noise_re": {2: "T"}, "noise_im": {2: "T"}, "spec_re": {2: "T"}, "spec_im": {2: "T"}}
    torch.onnx.export(ema_voc.cpu(), dummy_v, str(out_onnx / "vocoder_fp32.onnx"), input_names=["log_mel", "f0", "vuv", "noise_re", "noise_im"], output_names=["spec_re", "spec_im"], dynamic_axes=dyn_v, opset_version=17, do_constant_folding=True, dynamo=False)
    pkg = Path("/content/loop21_final.zip")
    with zipfile.ZipFile(pkg, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in list(out_onnx.glob("*.onnx")) + [Path("/content/loop21_summary.json")]:
            zf.write(p, p.name)
    print(f"Packed {pkg} ({pkg.stat().st_size/(1024**2):.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
