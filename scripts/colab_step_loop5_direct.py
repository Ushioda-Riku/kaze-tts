import subprocess, sys
p = subprocess.Popen(
    [sys.executable, "-u", "-c", "import sys; sys.path.insert(0, '/content'); from scripts.colab_run_loop4_to_8 import run_loop5_compressed_vocoder; run_loop5_compressed_vocoder(steps=1500)"],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
)
for line in p.stdout:
    print(line, end="", flush=True)
rc = p.wait()
if rc != 0:
    raise RuntimeError(f"Exit code {rc}")
