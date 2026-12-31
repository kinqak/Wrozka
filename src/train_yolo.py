"""Uczy sieć YOLO-pose, która znajduje 4 linie dłoni, każdą jako 10 punktów.

    python src/train_yolo.py --name yolo_30             # nowy trening
    python src/train_yolo.py --name yolo_30 --resume    # dokończenie przerwanego

Najlepszy model zapisuje się w results/<nazwa>/weights/best.pt
"""
import argparse

import torch
from ultralytics import YOLO

from common import DATA, RESULTS, ROOT

p = argparse.ArgumentParser()
p.add_argument("--name", default="yolo_30")
p.add_argument("--weights", default=str(ROOT / "models" / "yolov8n.pt"), help="albo 'none', czyli nauka od zera")
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--size", type=int, default=640, help="bok zdjęcia w pikselach")
p.add_argument("--lr", type=float, default=0.001, help="krok uczenia")
p.add_argument("--rotation", type=float, default=20, help="o ile stopni losowo obracać zdjęcia")
p.add_argument("--seed", type=int, default=42, help="ziarno losowości")
p.add_argument("--resume", action="store_true")
a = p.parse_args()

if a.resume:
    YOLO(RESULTS / a.name / "weights" / "last.pt").train(resume=True)
else:
    model = YOLO("yolov8n-pose.yaml")  # sama budowa sieci, bez wag
    if a.weights != "none":
        model.load(a.weights)  # zaczynamy od wag nauczonych na zwykłych zdjęciach (COCO)
    model.train(data=str(DATA / "data.yaml"), project=str(RESULTS), name=a.name, exist_ok=True,
                epochs=a.epochs, patience=a.epochs, imgsz=a.size, batch=16, optimizer="AdamW",
                lr0=a.lr, degrees=a.rotation, workers=4, seed=a.seed,
                device="mps" if torch.backends.mps.is_available() else None)
