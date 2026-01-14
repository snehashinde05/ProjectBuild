from __future__ import annotations
import argparse
from pathlib import Path
from ultralytics import YOLO
from src.core.config import load_yaml, ensure_dirs
from src.core.logger import get_logger

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="configs/data.yaml")
    ap.add_argument("--cfg", required=True, help="configs/yolo_train.yaml")
    args = ap.parse_args()

    log = get_logger("yolo-train")
    cfg = load_yaml(args.cfg)
    ensure_dirs(Path(cfg["project_dir"]))

    model = YOLO(cfg.get("model", "yolov8n.pt"))
    log.info("Starting YOLO training...")
    model.train(
        data=args.data,
        imgsz=cfg.get("imgsz", 640),
        epochs=cfg.get("epochs", 50),
        batch=cfg.get("batch", 16),
        workers=cfg.get("workers", 4),
        device=cfg.get("device", 0),
        patience=cfg.get("patience", 20),
        seed=cfg.get("seed", 42),
        project=cfg.get("project_dir", "runs/yolo"),
        name="exp",
        exist_ok=True,
    )

if __name__ == "__main__":
    main()
