"""Uruchamia po kolei wszystkie treningi, a na końcu porównuje modele.

    python src/experiments.py

Można przerwać (Ctrl+C) i włączyć jeszcze raz, gotowe treningi są pomijane.
Każdy eksperyment z YOLO zmienia jedną rzecz względem yolo_30.
"""
import subprocess
import sys

from common import RESULTS, ROOT

# nazwa: (podpis w raporcie, plik z treningiem, dodatkowe ustawienia)
EXPERIMENTS = {
    "yolo_60": ("YOLOv8-pose, 60 epok", "train_yolo.py", ["--epochs", "60"]),
    "yolo_30": ("YOLOv8-pose, 30 epok (bazowy)", "train_yolo.py", []),
    "unet": ("U-Net", "unet.py", []),
    "yolo_scratch": ("YOLOv8-pose, bez transferu wiedzy", "train_yolo.py", ["--weights", "none"]),
    "yolo_320": ("YOLOv8-pose, obraz 320×320", "train_yolo.py", ["--size", "320"]),
    "yolo_lr_high": ("YOLOv8-pose, wsp. uczenia 0,01", "train_yolo.py", ["--lr", "0.01"]),
    "yolo_lr_low": ("YOLOv8-pose, wsp. uczenia 0,0001", "train_yolo.py", ["--lr", "0.0001"]),
    "yolo_no_rotation": ("YOLOv8-pose, bez obrotu", "train_yolo.py", ["--rotation", "0"]),
}


def main():
    for name, (label, script, extra) in EXPERIMENTS.items():
        done = RESULTS / name / "done.txt"
        if done.exists():
            print("Done:", name)
            continue
        print("\n=====", name, "=====", flush=True)
        if script == "train_yolo.py" and (RESULTS / name / "weights" / "last.pt").exists():
            extra = ["--resume"]  # trening był przerwany, więc go kończymy
        subprocess.run([sys.executable, ROOT / "src" / script, "--name", name, "--epochs", "30", *extra],
                       check=True)
        done.touch()  # pusty plik, znak że ten trening jest skończony
    subprocess.run([sys.executable, ROOT / "src" / "evaluate.py"], check=True)


if __name__ == "__main__":
    main()
