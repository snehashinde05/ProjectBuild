from __future__ import annotations
import argparse
from ultralytics import YOLO

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--format", default="onnx", choices=["onnx", "torchscript"])
    args = ap.parse_args()

    model = YOLO(args.weights)
    model.export(format=args.format)

if __name__ == "__main__":
    main()
