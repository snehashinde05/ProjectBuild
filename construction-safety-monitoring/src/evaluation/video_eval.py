from __future__ import annotations
import argparse
from pathlib import Path
import cv2
import json
from tqdm import tqdm
from src.core.config import load_yaml
from src.core.logger import get_logger
from src.evaluation.compliance import compliance_from_dets
from src.models.yolo.infer import YOLODetector

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="configs/data.yaml")
    ap.add_argument("--out", default="reports/results_tables/video_compliance.json")
    args = ap.parse_args()

    log = get_logger("video-eval")
    data_cfg = load_yaml(args.data)
    names = data_cfg["names"]
    inv = {v: int(k) for k, v in names.items()}

    person_cls = inv.get("person", 5)
    helmet_ok = inv.get("hardhat", 0)
    vest_ok = inv.get("safety-vest", 6)

    det = YOLODetector(args.weights)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError("Cannot open video")

    total_workers = 0
    total_compliant = 0
    frames = 0

    pbar = tqdm(total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames += 1
        dets = det.infer(frame)
        comp = compliance_from_dets(dets, person_cls, helmet_ok, vest_ok)
        total_workers += int(comp["total_workers"])
        total_compliant += int(comp["compliant_workers"])
        pbar.update(1)

    pbar.close()
    overall = total_compliant / (total_workers + 1e-6)
    result = {"frames": frames, "total_workers": total_workers, "total_compliant": total_compliant, "overall_compliance": overall}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    log.info(f"Saved: {args.out}")
    log.info(str(result))

if __name__ == "__main__":
    main()
