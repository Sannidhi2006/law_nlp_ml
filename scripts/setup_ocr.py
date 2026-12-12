"""Install the English language data for PyMuPDF's bundled Tesseract engine."""

import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

root = Path("artifacts/ocr/tessdata")
root.mkdir(parents=True, exist_ok=True)
url = "https://api.github.com/repos/tesseract-ocr/tessdata_fast/contents/eng.traineddata"
with urlopen(Request(url, headers={"User-Agent": "CaseScope-local-OCR-setup"}), timeout=30) as r:
    info = json.load(r)
download = info["download_url"]
assert download.startswith("https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/")
with urlopen(download, timeout=60) as r:
    data = r.read()
assert len(data) == info["size"]
assert hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() == info["sha"]
target = root / "eng.traineddata"
target.write_bytes(data)
(root.parent / "provenance.json").write_text(
    json.dumps(
        {
            "source": download,
            "git_blob_sha": info["sha"],
            "sha256": hashlib.sha256(data).hexdigest(),
            "language": "eng",
            "license": "Apache-2.0",
            "repository": "https://github.com/tesseract-ocr/tessdata_fast",
        },
        indent=2,
    )
)
print("Installed verified English OCR data:", len(data), "bytes")

with urlopen(
    "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/LICENSE", timeout=30
) as response:
    (root.parent / "LICENSE").write_bytes(response.read())
