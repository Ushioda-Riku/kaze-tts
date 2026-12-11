import zipfile, subprocess, sys
with zipfile.ZipFile("/content/code_bundle.zip", "r") as z:
    z.extractall("/content")
subprocess.check_call([sys.executable, "/content/scripts/colab_train_vocoder.py", "--steps", "3000", "--batch_size", "16"])
