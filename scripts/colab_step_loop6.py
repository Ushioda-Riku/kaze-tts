import subprocess, sys
p = subprocess.Popen(
    [sys.executable, "-u", "/content/scripts/colab_train_g2p_tcn.py"],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
)
for line in p.stdout:
    print(line, end="", flush=True)
rc = p.wait()
if rc != 0:
    raise RuntimeError(f"Exit code {rc}")
