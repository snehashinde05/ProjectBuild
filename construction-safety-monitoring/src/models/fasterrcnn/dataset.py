from __future__ import annotations
from pathlib import Path
from typing import Dict, Any, List, Tuple
import torch
from torch.utils.data import Dataset
import cv2
from src.core.config import load_yaml
from src.data.yolo_format import read_yolo_label_file
from src.core.utils import xywhn_to_xyxy, clip_bbox

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

def list_images(folder: Path) -> List[Path]:
    return sorted([p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS])

class YOLOToTorchDataset(Dataset):
    """
    Converts YOLO txt labels into TorchVision detection targets:
      target = {boxes: FloatTensor[N,4], labels: Int64Tensor[N]}
    """
    def __init__(self, data_yaml: str, split: str = "train", min_size: int = 640, max_size: int = 640):
        cfg = load_yaml(data_yaml)
        self.root = Path(cfg["path"])
        self.names = cfg.get("names", {})
        split_map = {"train": cfg["train"], "val": cfg["val"], "test": cfg["test"]}
        img_dir = self.root / split_map[split]
        self.label_dir = img_dir.parent / "labels"
        self.images = list_images(img_dir)
        self.min_size = min_size
        self.max_size = max_size

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx: int):
        img_path = self.images[idx]
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]

        label_path = self.label_dir / (img_path.stem + ".txt")
        labs = read_yolo_label_file(label_path)

        boxes = []
        labels = []
        for cls, xc, yc, w, h in labs:
            x1,y1,x2,y2 = xywhn_to_xyxy(xc, yc, w, h, W, H)
            x1,y1,x2,y2 = clip_bbox((x1,y1,x2,y2), W, H)
            if (x2-x1) < 2 or (y2-y1) < 2:
                continue
            boxes.append([x1,y1,x2,y2])
            labels.append(int(cls))

        boxes_t = torch.tensor(boxes, dtype=torch.float32)
        labels_t = torch.tensor(labels, dtype=torch.int64)

        # resize (simple)
        img_resized = cv2.resize(img, (self.max_size, self.max_size))
        scale_x = self.max_size / W
        scale_y = self.max_size / H
        if len(boxes) > 0:
            boxes_t[:, [0,2]] *= scale_x
            boxes_t[:, [1,3]] *= scale_y

        img_t = torch.from_numpy(img_resized).permute(2,0,1).float() / 255.0

        target: Dict[str, Any] = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor([idx]),
        }
        return img_t, target

def collate_fn(batch):
    return tuple(zip(*batch))
