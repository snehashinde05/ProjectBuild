"""
Lightweight wrappers.

For YOLOv8: use Ultralytics built-in validation for mAP:
  yolo.val(data=..., ...)
For Faster R-CNN: implement COCO eval if needed later.
Here we provide simple precision/recall at a chosen IoU threshold for quick comparisons.
"""
from __future__ import annotations
from typing import List, Tuple
import numpy as np

def iou(boxA, boxB) -> float:
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB-xA) * max(0, yB-yA)
    areaA = max(0, boxA[2]-boxA[0]) * max(0, boxA[3]-boxA[1])
    areaB = max(0, boxB[2]-boxB[0]) * max(0, boxB[3]-boxB[1])
    union = areaA + areaB - inter + 1e-6
    return inter / union

def precision_recall(pred_boxes: List[Tuple[int,int,int,int]], gt_boxes: List[Tuple[int,int,int,int]], iou_thr: float = 0.5):
    matched = set()
    tp = 0
    for pb in pred_boxes:
        best = -1
        best_iou = 0.0
        for j, gb in enumerate(gt_boxes):
            if j in matched:
                continue
            v = iou(pb, gb)
            if v > best_iou:
                best_iou = v
                best = j
        if best >= 0 and best_iou >= iou_thr:
            tp += 1
            matched.add(best)
    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - tp
    prec = tp / (tp + fp + 1e-6)
    rec = tp / (tp + fn + 1e-6)
    return prec, rec, tp, fp, fn
