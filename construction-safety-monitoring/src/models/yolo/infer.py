from __future__ import annotations
from ultralytics import YOLO
from typing import List, Dict, Any
from src.core.utils import Det

class YOLODetector:
    def __init__(self, weights: str, conf: float = 0.25, iou: float = 0.5):
        self.model = YOLO(weights)
        self.conf = conf
        self.iou = iou

    def infer(self, frame_bgr) -> List[Det]:
        res = self.model.predict(frame_bgr, conf=self.conf, iou=self.iou, verbose=False)[0]
        dets: List[Det] = []
        if res.boxes is None:
            return dets
        for b in res.boxes:
            cls = int(b.cls.item())
            conf = float(b.conf.item())
            x1,y1,x2,y2 = map(int, b.xyxy[0].tolist())
            dets.append(Det(cls=cls, conf=conf, bbox=(x1,y1,x2,y2)))
        return dets
