from __future__ import annotations
import argparse
from pathlib import Path
import random
from collections import Counter
import cv2

from src.core.config import load_yaml
from src.core.logger import get_logger
from src.data.yolo_format import read_yolo_label_file, load_image_and_labels

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

def list_images(folder: Path):
    return sorted([p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to configs/data.yaml")
    ap.add_argument("--n", type=int, default=9, help="Number of train samples to visualize")
    ap.add_argument("--out", default="reports/figures/dataset_samples.jpg")
    args = ap.parse_args()

    log = get_logger("inspect")
    cfg = load_yaml(args.data)

    root = Path(cfg["path"])
    splits = {"train": cfg["train"], "val": cfg["val"], "test": cfg["test"]}

    for split, rel in splits.items():
        img_dir = root / rel
        label_dir = img_dir.parent / "labels"
        imgs = list_images(img_dir)
        log.info(f"{split}: images={len(imgs)}  img_dir={img_dir}")
        if not img_dir.exists():
            log.info(f"WARNING: {img_dir} does not exist. Check configs/data.yaml path.")
            continue

        c = Counter()
        empty = 0
        for imgp in imgs[: min(1000, len(imgs))]:
            lp = label_dir / (imgp.stem + ".txt")
            labs = read_yolo_label_file(lp)
            if not labs:
                empty += 1
            for cls, *_ in labs:
                c[cls] += 1

        log.info(f"{split}: empty_labels={empty} (checked up to 1000)")
        if c:
            log.info(f"{split}: class_counts=" + ", ".join([f"{k}:{c[k]}" for k in sorted(c)]))

    # Visual grid from train
    train_img_dir = root / splits["train"]
    train_label_dir = train_img_dir.parent / "labels"
    imgs = list_images(train_img_dir)
    if not imgs:
        log.info("No train images found. Check your dataset extraction and configs/data.yaml.")
        return

    random.shuffle(imgs)
    sample = imgs[: args.n]

    cols = 3
    rows = (len(sample) + cols - 1) // cols
    tile_w, tile_h = 480, 320
    canvas = 255 * (cv2.imread(str(sample[0])) * 0 + 1)
    canvas = canvas.astype("uint8")
    canvas = cv2.resize(canvas, (tile_w * cols, tile_h * rows))

    idx = 0
    for r in range(rows):
        for col in range(cols):
            if idx >= len(sample):
                break
            img, _ = load_image_and_labels(sample[idx], train_label_dir)
            img = cv2.resize(img, (tile_w, tile_h))
            cv2.putText(img, sample[idx].name, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 2)
            y0, y1 = r * tile_h, (r + 1) * tile_h
            x0, x1 = col * tile_w, (col + 1) * tile_w
            canvas[y0:y1, x0:x1] = img
            idx += 1

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, canvas)
    log.info(f"Saved sample grid: {args.out}")

if __name__ == "__main__":
    main()
