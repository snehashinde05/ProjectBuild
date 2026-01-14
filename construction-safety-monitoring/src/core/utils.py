from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple

@dataclass
class Det:
    cls: int
    conf: float
    bbox: Tuple[int, int, int, int]  # x1,y1,x2,y2

def xywhn_to_xyxy(xc: float, yc: float, w: float, h: float, W: int, H: int):
    x1 = int((xc - w / 2) * W)
    y1 = int((yc - h / 2) * H)
    x2 = int((xc + w / 2) * W)
    y2 = int((yc + h / 2) * H)
    return x1, y1, x2, y2

def clip_bbox(b, W, H):
    x1,y1,x2,y2 = b
    x1 = max(0, min(x1, W-1))
    y1 = max(0, min(y1, H-1))
    x2 = max(0, min(x2, W-1))
    y2 = max(0, min(y2, H-1))
    if x2 < x1: x1, x2 = x2, x1
    if y2 < y1: y1, y2 = y2, y1
    return x1,y1,x2,y2

def center_of_bbox(b):
    x1, y1, x2, y2 = b
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

def point_in_bbox(pt, b):
    x, y = pt
    x1, y1, x2, y2 = b
    return (x1 <= x <= x2) and (y1 <= y <= y2)
