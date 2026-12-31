"""Uruchamia po kolei wszystkie treningi, a na końcu porównuje modele.

    python src/experiments.py

Można przerwać (Ctrl+C) i włączyć jeszcze raz, gotowe treningi są pomijane.
Każdy eksperyment zmienia jedną rzecz względem modelu bazowego: yolo_30 albo unet.
Modele bazowe trenujemy po 3 razy (seed), żeby zobaczyć, ile w wyniku jest przypadku.
"""
import subprocess
import sys

from common import RESULTS, ROOT

# nazwa: (podpis w raporcie, plik z treningiem, dodatkowe ustawienia)
EXPERIMENTS = {
    "yolo_60": ("YOLOv8-pose, 60 epok", "train_yolo.py", ["--epochs", "60"]),
    "yolo_30": ("YOLOv8-pose, 30 epok (bazowy)", "train_yolo.py", []),
    "yolo_scratch": ("YOLOv8-pose, bez transferu wiedzy", "train_yolo.py", ["--weights", "none"]),
    "yolo_320": ("YOLOv8-pose, obraz 320×320", "train_yolo.py", ["--size", "320"]),
    "yolo_lr_high": ("YOLOv8-pose, wsp. uczenia 0,01", "train_yolo.py", ["--lr", "0.01"]),
    "yolo_lr_low": ("YOLOv8-pose, wsp. uczenia 0,0001", "train_yolo.py", ["--lr", "0.0001"]),
    "yolo_no_rotation": ("YOLOv8-pose, bez obrotu", "train_yolo.py", ["--rotation", "0"]),
    "unet": ("U-Net (bazowy)", "unet.py", []),
    "unet_seed1": ("U-Net, powtórzenie 2", "unet.py", ["--seed", "1"]),
    "unet_seed2": ("U-Net, powtórzenie 3", "unet.py", ["--seed", "2"]),
    "yolo_30_seed1": ("YOLOv8-pose, powtórzenie 2", "train_yolo.py", ["--seed", "1"]),
    "yolo_30_seed2": ("YOLOv8-pose, powtórzenie 3", "train_yolo.py", ["--seed", "2"]),
    "unet_lr_high": ("U-Net, wsp. uczenia 0,01", "unet.py", ["--lr", "0.01"]),
    "unet_lr_low": ("U-Net, wsp. uczenia 0,0001", "unet.py", ["--lr", "0.0001"]),
    "unet_sgd": ("U-Net, optymalizator SGD", "unet.py", ["--optimizer", "sgd", "--lr", "0.01"]),
    "unet_no_augment": ("U-Net, bez augmentacji", "unet.py", ["--no-augment"]),
    "unet_no_dice": ("U-Net, strata tylko BCE", "unet.py", ["--no-dice"]),
    "unet_480": ("U-Net, obraz 480×480", "unet.py", ["--size", "480"]),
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
