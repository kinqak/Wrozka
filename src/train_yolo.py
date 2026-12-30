"""Trains YOLO-pose, which finds 4 palm lines (10 points each).

    python src/train_yolo.py --name yolo_30             # new training
    python src/train_yolo.py --name yolo_30 --resume    # continue an interrupted one

Best model: results/<name>/weights/best.pt
"""
import argparse

import torch
from ultralytics import YOLO

from common import DATA, RESULTS, ROOT

p = argparse.ArgumentParser()
p.add_argument("--name", default="yolo_30")
p.add_argument("--weights", default=str(ROOT / "models" / "yolov8n.pt"), help="or 'none': train from scratch")
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--size", type=int, default=640, help="image side in pixels")
p.add_argument("--lr", type=float, default=0.001, help="learning rate")
p.add_argument("--rotation", type=float, default=20, help="random image rotation in degrees")
p.add_argument("--resume", action="store_true")
a = p.parse_args()

if a.resume:
    YOLO(RESULTS / a.name / "weights" / "last.pt").train(resume=True)
else:
    model = YOLO("yolov8n-pose.yaml")
    if a.weights != "none":
        model.load(a.weights)
    model.train(data=str(DATA / "data.yaml"), project=str(RESULTS), name=a.name, exist_ok=True,
                epochs=a.epochs, patience=a.epochs, imgsz=a.size, batch=16, optimizer="AdamW",
                lr0=a.lr, degrees=a.rotation, workers=4, seed=42,
                device="mps" if torch.backends.mps.is_available() else None)
