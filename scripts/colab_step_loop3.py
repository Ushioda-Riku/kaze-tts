import sys, subprocess, zipfile
with zipfile.ZipFile("/content/code_bundle.zip", "r") as z:
    z.extractall("/content")
subprocess.check_call([sys.executable, "/content/scripts/colab_export_vocoder.py"])
subprocess.check_call([sys.executable, "/content/scripts/colab_train_acoustic.py", "--steps", "2500", "--batch_size", "16"])
subprocess.check_call([sys.executable, "/content/scripts/colab_export_e2e.py"])
