"""
Download the ULB Credit Card Fraud dataset into data/creditcard.csv.

Option 1 (official): Kaggle API. Needs ~/.kaggle/kaggle.json
    (Kaggle -> Settings -> API -> Create New Token).
Option 2 (fallback): a public GitHub mirror of the same file.
The file is checked: 284,807 rows and 492 frauds.

Usage:  python scripts/download_data.py
"""
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "creditcard.csv"
MIRROR = "https://raw.githubusercontent.com/nsethi31/Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv"


def verify(path: Path) -> bool:
    import pandas as pd
    d = pd.read_csv(path, usecols=["Class"])
    ok = len(d) == 284_807 and int(d.Class.sum()) == 492
    print(f"Check: {len(d):,} rows, {int(d.Class.sum())} frauds -> {'OK' if ok else 'UNEXPECTED'}")
    return ok


def via_kaggle() -> bool:
    if not shutil.which("kaggle") or not (Path.home() / ".kaggle" / "kaggle.json").exists():
        return False
    print("Downloading with the Kaggle API...")
    r = subprocess.run(["kaggle", "datasets", "download", "-d", "mlg-ulb/creditcardfraud", "-p", str(DEST.parent)])
    z = DEST.parent / "creditcardfraud.zip"
    if r.returncode != 0 or not z.exists():
        return False
    with zipfile.ZipFile(z) as f:
        f.extract("creditcard.csv", DEST.parent)
    z.unlink()
    return DEST.exists()


def via_mirror() -> bool:
    print("Downloading from the GitHub mirror (about 100 MB)...")
    urllib.request.urlretrieve(MIRROR, DEST)
    return DEST.exists()


if __name__ == "__main__":
    DEST.parent.mkdir(exist_ok=True)
    if DEST.exists():
        print(f"{DEST} already exists.")
    elif not (via_kaggle() or via_mirror()):
        sys.exit("Download failed. Get creditcard.csv from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud "
                 "and put it in the data/ folder.")
    verify(DEST)
