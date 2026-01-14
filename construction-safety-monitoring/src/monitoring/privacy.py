from __future__ import annotations
import cv2
import numpy as np
from typing import Tuple

def blur_region(img: np.ndarray, bbox: Tuple[int,int,int,int], ksize: int = 31) -> np.ndarray:
    x1,y1,x2,y2 = bbox
    x1,y1 = max(0,x1), max(0,y1)
    x2,y2 = min(img.shape[1]-1,x2), min(img.shape[0]-1,y2)
    if x2 <= x1 or y2 <= y1:
        return img
    roi = img[y1:y2, x1:x2]
    roi = cv2.GaussianBlur(roi, (ksize|1, ksize|1), 0)
    img[y1:y2, x1:x2] = roi
    return img

def blur_upper_person(img: np.ndarray, person_bbox: Tuple[int,int,int,int], frac: float = 0.35) -> np.ndarray:
    x1,y1,x2,y2 = person_bbox
    h = y2 - y1
    blur_box = (x1, y1, x2, int(y1 + frac*h))
    return blur_region(img, blur_box)
