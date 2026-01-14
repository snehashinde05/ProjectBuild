from __future__ import annotations
import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from tqdm import tqdm
from src.core.config import load_yaml, ensure_dirs
from src.core.logger import get_logger
from src.models.fasterrcnn.dataset import YOLOToTorchDataset, collate_fn

def build_model(num_classes: int):
    # num_classes includes background (0)
    model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="configs/data.yaml")
    ap.add_argument("--cfg", required=True, help="configs/fasterrcnn_train.yaml")
    args = ap.parse_args()

    log = get_logger("frcnn-train")
    cfg = load_yaml(args.cfg)
    ensure_dirs(Path(cfg["project_dir"]))

    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")

    data_cfg = load_yaml(args.data)
    num_classes = len(data_cfg.get("names", {})) + 1  # + background

    train_ds = YOLOToTorchDataset(args.data, split="train", min_size=cfg.get("min_size", 640), max_size=cfg.get("max_size", 640))
    train_dl = DataLoader(
        train_ds,
        batch_size=cfg.get("batch", 4),
        shuffle=True,
        num_workers=cfg.get("num_workers", 2),
        collate_fn=collate_fn
    )

    model = build_model(num_classes=num_classes)
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=cfg.get("lr", 0.005), momentum=cfg.get("momentum", 0.9), weight_decay=cfg.get("weight_decay", 0.0005))

    epochs = cfg.get("epochs", 10)
    model.train()

    for epoch in range(epochs):
        pbar = tqdm(train_dl, desc=f"Epoch {epoch+1}/{epochs}")
        epoch_loss = 0.0
        for images, targets in pbar:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            l = float(losses.item())
            epoch_loss += l
            pbar.set_postfix(loss=l)

        log.info(f"Epoch {epoch+1}: avg_loss={epoch_loss/len(train_dl):.4f}")

    out_path = Path(cfg["project_dir"]) / "model.pt"
    torch.save(model.state_dict(), out_path)
    log.info(f"Saved model: {out_path}")

if __name__ == "__main__":
    main()
