from __future__ import annotations
import argparse
from pathlib import Path
import cv2

from src.core.config import load_yaml, ensure_dirs
from src.core.logger import get_logger
from src.core.utils import Det

from src.models.yolo.infer import YOLODetector
from src.models.fasterrcnn.infer import FasterRCNNDetector
from src.baseline.baseline_infer import baseline_infer_frame
from src.evaluation.compliance import compliance_from_dets
from src.monitoring.alert_engine import AlertEngine
from src.monitoring.privacy import blur_upper_person

def draw_box(img, bbox, text: str):
    x1,y1,x2,y2 = bbox
    cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
    cv2.putText(img, text, (x1, max(20,y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["yolo", "fasterrcnn", "baseline"], required=True)
    ap.add_argument("--source", required=True, help="video path or webcam index (0)")
    ap.add_argument("--out", default="reports/figures/out.mp4")
    ap.add_argument("--data", default="configs/data.yaml")
    ap.add_argument("--alerts", default="configs/alerts.yaml")
    ap.add_argument("--weights", default="", help="YOLO .pt or FasterRCNN .pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--privacy_blur", type=int, default=0)
    args = ap.parse_args()

    log = get_logger("run-video")
    ensure_dirs(Path("reports/figures"))

    data_cfg = load_yaml(args.data)
    names = data_cfg["names"]
    inv = {v: int(k) for k, v in names.items()}

    person_cls = inv.get("person", 5)
    helmet_ok = inv.get("hardhat", 0)
    vest_ok = inv.get("safety-vest", 6)

    alert_cfg = load_yaml(args.alerts)
    engine = AlertEngine(
        min_violation_frames=int(alert_cfg.get("min_violation_frames", 10)),
        cooldown_seconds=int(alert_cfg.get("cooldown_seconds", 10)),
    )

    # Source
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {args.source}")

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (W, H))

    detector_yolo = None
    detector_frcnn = None

    if args.mode == "yolo":
        if not args.weights:
            raise ValueError("--weights required for yolo mode")
        detector_yolo = YOLODetector(args.weights, conf=args.conf, iou=args.iou)

    if args.mode == "fasterrcnn":
        if not args.weights:
            raise ValueError("--weights required for fasterrcnn mode")
        num_classes = len(names) + 1
        detector_frcnn = FasterRCNNDetector(args.weights, num_classes=num_classes, device="cuda", score_thresh=args.conf)

    frame_id = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_id += 1

        dets: list[Det] = []
        baseline_people = []

        if args.mode == "yolo":
            dets = detector_yolo.infer(frame)

        elif args.mode == "fasterrcnn":
            dets = detector_frcnn.infer(frame)

        elif args.mode == "baseline":
            # Baseline needs person boxes. Quick hack:
            # Use OpenCV HOG person detector (weak), or treat entire frame as one person.
            # Here: treat entire frame as one ROI for demo; you should replace with person detector.
            baseline_people = [(0, 0, frame.shape[1]-1, frame.shape[0]-1)]

        if args.mode in ["yolo", "fasterrcnn"]:
            # Draw detections
            for d in dets:
                label = names.get(d.cls, str(d.cls))
                draw_box(frame, d.bbox, f"{label} {d.conf:.2f}")

            comp = compliance_from_dets(dets, person_cls, helmet_ok, vest_ok, conf_min=args.conf)
            any_violation = (comp["total_workers"] > 0) and (comp["compliant_workers"] < comp["total_workers"])
            alert = engine.step(bool(any_violation))

            txt = f"Workers: {comp['total_workers']}  Compliant: {comp['compliant_workers']}  Rate: {comp['compliance_rate']:.2f}"
            cv2.putText(frame, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 3)

            if alert["alert"]:
                cv2.putText(frame, "ALERT: SAFETY VIOLATION", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 3)

            # Optional privacy blur: blur upper region of each detected person
            if args.privacy_blur:
                for d in dets:
                    if d.cls == person_cls:
                        frame = blur_upper_person(frame, d.bbox)

        else:
            # baseline
            res = baseline_infer_frame(frame, baseline_people)
            viol = False
            for r in res:
                pb = r["person_bbox"]
                draw_box(frame, pb, f"helmet={r['helmet_ok']} vest={r['vest_ok']}")
                if not (r["helmet_ok"] and r["vest_ok"]):
                    viol = True
                if args.privacy_blur:
                    frame = blur_upper_person(frame, pb)

            alert = engine.step(viol)
            if alert["alert"]:
                cv2.putText(frame, "ALERT: SAFETY VIOLATION", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 3)

        writer.write(frame)

    cap.release()
    writer.release()
    log.info(f"Saved output video: {out_path}")

if __name__ == "__main__":
    main()
