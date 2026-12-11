import zipfile
with zipfile.ZipFile("/content/code_bundle.zip", "r") as z:
    z.extractall("/content")
print("Extracted code_bundle.zip to /content")
