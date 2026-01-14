from __future__ import annotations
import cv2
from typing import List, Tuple
from src.baseline.shape_heuristics import detect_helmet_vest_from_roi

def baseline_infer_frame(frame_bgr, person_boxes: List[Tuple[int,int,int,int]]):
    results = []
    for (x1,y1,x2,y2) in person_boxes:
        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        helmet_ok, vest_ok, dbg = detect_helmet_vest_from_roi(roi)
        results.append({"person_bbox": (x1,y1,x2,y2), "helmet_ok": helmet_ok, "vest_ok": vest_ok, "debug": dbg})
    return results
