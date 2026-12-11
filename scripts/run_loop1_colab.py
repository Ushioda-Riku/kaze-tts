import zipfile, subprocess, sys
with zipfile.ZipFile("/content/kazetts_pkg.zip", "r") as z:
    z.extractall("/content")
print("Extracted kazetts/ to /content/kazetts/")
subprocess.check_call([sys.executable, "/content/colab_extract_features.py"])
