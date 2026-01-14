"""
Optional helper.

Usage:
  python -m src.data.kaggle_download --dataset snehilsanyal/construction-site-safety-image-dataset-roboflow --out data/raw

Requires kaggle CLI configured (kaggle.json).
"""
from pathlib import Path
import argparse
import subprocess

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", default="data/raw")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cmd = ["kaggle", "datasets", "download", "-d", args.dataset, "-p", str(out), "--unzip"]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)

if __name__ == "__main__":
    main()
