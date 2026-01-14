# Construction Site Safety Monitoring (Helmet + Vest Compliance)

Vision-based monitoring system to detect safety gear compliance at construction sites.

## Features
- Baseline: HSV color segmentation + heuristics
- YOLOv8: train + inference + export
- Faster R-CNN: train + inference (TorchVision)
- Compliance metrics: % workers compliant per frame / overall
- Alerting: debounced alerts for violations
- Privacy: optional face/upper-region blur

## Dataset
Required dataset:
https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow

This project assumes the dataset is in YOLO format (images + labels/*.txt) with train/valid/test splits.

## Setup

### 
1) Create environment
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
