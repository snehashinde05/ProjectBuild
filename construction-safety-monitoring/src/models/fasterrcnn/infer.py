from __future__ import annotations
from typing import List
import torch
import cv2
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from src.core.utils import Det

class FasterRCNNDetector:
    def __init__(self, weights: str, num_classes: int, device: str = "cuda", score_thresh: float = 0.5, img_size: int = 640):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.score_thresh = score_thresh
        self.img_size = img_size

        model = fasterrcnn_resnet50_fpn(weights=None)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

        sd = torch.load(weights, map_location="cpu")
        model.load_state_dict(sd)
        model.to(self.device)
        model.eval()
        self.model = model

    def infer(self, frame_bgr) -> List[Det]:
        img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        img_r = cv2.resize(img, (self.img_size, self.img_size))
        t = torch.from_numpy(img_r).permute(2,0,1).float() / 255.0
        t = t.to(self.device)

        with torch.no_grad():
            out = self.model([t])[0]

        dets: List[Det] = []
        boxes = out.get("boxes", [])
        scores = out.get("scores", [])
        labels = out.get("labels", [])
        scale_x = W / self.img_size
        scale_y = H / self.img_size

        for b, s, c in zip(boxes, scores, labels):
            conf = float(s.item())
            if conf < self.score_thresh:
                continue
            x1,y1,x2,y2 = b.tolist()
            x1,y1,x2,y2 = int(x1*scale_x), int(y1*scale_y), int(x2*scale_x), int(y2*scale_y)
            dets.append(Det(cls=int(c.item()), conf=conf, bbox=(x1,y1,x2,y2)))
        return dets
