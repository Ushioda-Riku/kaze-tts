import subprocess, sys
subprocess.check_call([sys.executable, "/content/scripts/colab_export_e2e.py"])
subprocess.check_call([sys.executable, "-c", "import sys; sys.path.insert(0, '/content'); from scripts.colab_run_loop4_to_8 import run_loop5_compressed_vocoder; run_loop5_compressed_vocoder(steps=1500)"])
