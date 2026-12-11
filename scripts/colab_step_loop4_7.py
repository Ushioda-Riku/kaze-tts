import subprocess, sys
p = subprocess.Popen(
    [sys.executable, "-u", "-c", "import sys; sys.path.insert(0, '/content'); from scripts.colab_run_loop4_to_8 import run_loop4_and_7_utau_refiner; run_loop4_and_7_utau_refiner(steps_base=400, steps_ref=500)"],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
)
for line in p.stdout:
    print(line, end="", flush=True)
rc = p.wait()
if rc != 0:
    raise RuntimeError(f"Exit code {rc}")
