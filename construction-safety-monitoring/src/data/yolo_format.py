from __future__ import annotations
from pathlib import Path
from typing import List, Tuple
import cv2
from src.core.utils import xywhn_to_xyxy, clip_bbox

def read_yolo_label_file(label_path: Path) -> List[Tuple[int, float, float, float, float]]:
    items = []
    if not label_path.exists():
        return items
    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return items
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls = int(parts[0])
        xc, yc, w, h = map(float, parts[1:])
        items.append((cls, xc, yc, w, h))
    return items

def load_image_and_labels(img_path: Path, labels_dir: Path):
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")
    H, W = img.shape[:2]
    label_path = labels_dir / (img_path.stem + ".txt")
    labels = read_yolo_label_file(label_path)
    boxes = []
    for cls, xc, yc, w, h in labels:
        b = xywhn_to_xyxy(xc, yc, w, h, W, H)
        b = clip_bbox(b, W, H)
        boxes.append((cls, b))
    return img, boxes
