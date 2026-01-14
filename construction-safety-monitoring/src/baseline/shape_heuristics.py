from __future__ import annotations
import cv2
import numpy as np

def area_fraction(mask: np.ndarray) -> float:
    return float(cv2.countNonZero(mask)) / float(mask.shape[0] * mask.shape[1] + 1e-6)

def detect_helmet_vest_from_roi(person_roi: np.ndarray) -> tuple[bool, bool, dict]:
    """
    Heuristics:
    - Helmet: mask area in upper 35% of ROI
    - Vest:   mask area in mid 40% of ROI
    """
    from src.baseline.color_segmentation import helmet_and_vest_masks

    H, W = person_roi.shape[:2]
    masks = helmet_and_vest_masks(person_roi)

    top = person_roi[0:int(0.35*H), :]
    mid = person_roi[int(0.30*H):int(0.75*H), :]

    helmet_top = masks["helmet"][0:int(0.35*H), :]
    vest_mid   = masks["vest"][int(0.30*H):int(0.75*H), :]

    helmet_score = area_fraction(helmet_top)
    vest_score = area_fraction(vest_mid)

    helmet_present = helmet_score > 0.01  # tune
    vest_present = vest_score > 0.03      # tune

    debug = {"helmet_score": helmet_score, "vest_score": vest_score}
    return helmet_present, vest_present, debug
