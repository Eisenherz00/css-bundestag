"""Download the prepared data from the GitHub release instead of rebuilding it.

    python scripts/00_download_data.py          # data/processed/speeches.csv, debates.csv
    python scripts/00_download_data.py --raw    # also data/raw/dip*/ (DIP snapshots, input of 02)

With the processed tables, scripts 03-06 run directly. With --raw, 02_build_speeches.py
runs without a DIP API key. Files are checked against SHA-256 sums; existing files are kept.
"""

import argparse
import gzip
import hashlib
import shutil
import tarfile
import urllib.request
from pathlib import Path

TAG = "data-v2"
URL = f"https://github.com/Eisenherz00/css-bundestag/releases/download/{TAG}"
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SHA256 = {
    "speeches.csv.gz": "09497ac240484854c54c1a33b02fba23ef1796f8c74f1a4935ff5fd68dfe7542",
    "debates.csv.gz": "f3f1187b66355ffb2e186b97f86b087fee6b131bb08f17fb96e311ec14921617",
    "raw_dip.tar.gz": "537038f5caa406aef039554d8c24b9ec9d9c8e28b8424672e2b5c309c1c88f4c",
}


def fetch(name, tmp):
    dest = tmp / name
    print(f"downloading {name} ...")
    with urllib.request.urlopen(f"{URL}/{name}") as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)
    h = hashlib.sha256(dest.read_bytes()).hexdigest()
    if h != SHA256[name]:
        raise SystemExit(f"checksum mismatch for {name}")
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", action="store_true", help="also download the raw DIP snapshots")
    args = ap.parse_args()

    tmp = DATA / ".download"
    tmp.mkdir(parents=True, exist_ok=True)
    out = DATA / "processed"
    out.mkdir(parents=True, exist_ok=True)
    for name in ["speeches.csv.gz", "debates.csv.gz"]:
        target = out / name.removesuffix(".gz")
        if target.exists():
            print(f"{target.relative_to(ROOT)} exists, skipped")
            continue
        with gzip.open(fetch(name, tmp)) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)

    if args.raw:
        raw = DATA / "raw"
        if (raw / "dip").exists():
            print("data/raw/dip exists, skipped")
        else:
            raw.mkdir(parents=True, exist_ok=True)
            with tarfile.open(fetch("raw_dip.tar.gz", tmp)) as t:
                t.extractall(raw, filter="data")
    shutil.rmtree(tmp)
    print("done")


if __name__ == "__main__":
    main()
