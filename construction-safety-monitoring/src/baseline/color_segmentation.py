from __future__ import annotations
import cv2
import numpy as np
from typing import Tuple, Dict

def hsv_mask(img_bgr: np.ndarray, lower: Tuple[int,int,int], upper: Tuple[int,int,int]) -> np.ndarray:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lo = np.array(lower, dtype=np.uint8)
    up = np.array(upper, dtype=np.uint8)
    mask = cv2.inRange(hsv, lo, up)
    return mask

def clean_mask(mask: np.ndarray, k: int = 5, it: int = 2) -> np.ndarray:
    kernel = np.ones((k,k), np.uint8)
    m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=it)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=it)
    return m

def helmet_and_vest_masks(person_roi: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Basic HSV ranges (tune for your dataset/site lighting).
    Helmets often: yellow/orange/white/blue
    Vests often: neon yellow-green or orange
    """
    # yellow helmet
    yellow = clean_mask(hsv_mask(person_roi, (15, 70, 70), (40, 255, 255)))
    orange = clean_mask(hsv_mask(person_roi, (5, 80, 80), (15, 255, 255)))
    blue   = clean_mask(hsv_mask(person_roi, (90, 60, 60), (130, 255, 255)))

    helmet_mask = cv2.bitwise_or(yellow, orange)
    helmet_mask = cv2.bitwise_or(helmet_mask, blue)

    # vest: neon yellow-green & orange
    vest_yellow = clean_mask(hsv_mask(person_roi, (20, 80, 80), (60, 255, 255)))
    vest_orange = clean_mask(hsv_mask(person_roi, (5, 100, 100), (20, 255, 255)))
    vest_mask = cv2.bitwise_or(vest_yellow, vest_orange)

    return {"helmet": helmet_mask, "vest": vest_mask}
