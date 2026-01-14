from __future__ import annotations
"""
Optional: simple inference API.
Run:
  uvicorn src.app.api_server:app --reload --port 8000
"""
from fastapi import FastAPI, UploadFile, File
import numpy as np
import cv2
from src.models.yolo.infer import YOLODetector

app = FastAPI(title="Construction Safety Monitoring API")
detector = None

@app.on_event("startup")
def startup():
    global detector
    # Update path if needed
    detector = YOLODetector(weights="runs/yolo/best.pt", conf=0.25, iou=0.5)

@app.post("/infer-image")
async def infer_image(file: UploadFile = File(...)):
    data = await file.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    dets = detector.infer(img)
    return {"detections": [{"cls": d.cls, "conf": d.conf, "bbox": d.bbox} for d in dets]}
