"""Download the UCI Gas Sensor Array Drift dataset into data/raw/.

    python data/download.py

If the URL changes, download the zip manually from
https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset
and extract batch1.dat ... batch10.dat into data/raw/.
"""
import io
import shutil
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/224/gas+sensor+array+drift+dataset.zip"
RAW = Path(__file__).resolve().parent / "raw"


def _extract(zf: zipfile.ZipFile):
    for name in zf.namelist():
        base = Path(name).name
        if base.startswith("batch") and base.endswith(".dat"):
            with zf.open(name) as src, open(RAW / base, "wb") as dst:
                shutil.copyfileobj(src, dst)
        elif base.endswith(".zip"):  # nested archive
            _extract(zipfile.ZipFile(io.BytesIO(zf.read(name))))


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL} ...")
    with urllib.request.urlopen(URL) as r:
        payload = r.read()
    _extract(zipfile.ZipFile(io.BytesIO(payload)))
    found = sorted(p.name for p in RAW.glob("batch*.dat"))
    print(f"Extracted {len(found)} files to {RAW}: {found}")
    if len(found) != 10:
        raise SystemExit("Expected 10 batch files - check the archive layout.")


if __name__ == "__main__":
    main()
