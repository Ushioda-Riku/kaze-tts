import sys
from pathlib import Path
import torch
sys.path.insert(0, "/content")
from kazetts.audio import build_mel_basis, build_mel_pinv
from kazetts.vocoder import LiteSFFreeVVocoder

mel_pinv = torch.from_numpy(build_mel_pinv(build_mel_basis(), rcond=1e-4))
gen = LiteSFFreeVVocoder(mel_pinv=mel_pinv)
gen.load_state_dict(torch.load("/content/checkpoints/vocoder/vocoder_best.pt", map_location="cpu"))
gen.eval()
dummy = (torch.randn(1, 80, 100), torch.full((1, 1, 100), 220.0), torch.ones(1, 1, 100), torch.randn(1, 513, 100), torch.randn(1, 513, 100))
onnx_p = Path("/content/checkpoints/vocoder/vocoder_fp32.onnx")
torch.onnx.export(
    gen, dummy, str(onnx_p),
    input_names=["log_mel", "f0", "vuv", "noise_re", "noise_im"],
    output_names=["spec_re", "spec_im"],
    dynamic_axes={"log_mel": {2: "T"}, "f0": {2: "T"}, "vuv": {2: "T"}, "noise_re": {2: "T"}, "noise_im": {2: "T"}, "spec_re": {2: "T"}, "spec_im": {2: "T"}},
    opset_version=17, do_constant_folding=True, dynamo=False,
)
print(f"Exported vocoder: {onnx_p} ({onnx_p.stat().st_size/(1024**2):.2f} MB)")
