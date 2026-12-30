"""Runs all trainings one by one and compares the models at the end.

    python src/experiments.py

You can stop it (Ctrl+C) and run it again: finished trainings are skipped.
Each YOLO experiment changes one thing compared to yolo_30.
"""
import subprocess
import sys

from common import RESULTS, ROOT

# name: (label shown in the report, script, extra arguments)
EXPERIMENTS = {
    "yolo_60": ("YOLO, 60 epok", "train_yolo.py", ["--epochs", "60"]),
    "yolo_30": ("YOLO, 30 epok (odniesienie)", "train_yolo.py", []),
    "unet": ("U-Net od zera", "unet.py", []),
    "yolo_scratch": ("YOLO bez wag startowych", "train_yolo.py", ["--weights", "none"]),
    "yolo_320": ("YOLO, zdjęcia 320", "train_yolo.py", ["--size", "320"]),
    "yolo_lr_high": ("YOLO, krok uczenia 0,01", "train_yolo.py", ["--lr", "0.01"]),
    "yolo_lr_low": ("YOLO, krok uczenia 0,0001", "train_yolo.py", ["--lr", "0.0001"]),
    "yolo_no_rotation": ("YOLO bez obracania", "train_yolo.py", ["--rotation", "0"]),
}


def main():
    for name, (label, script, extra) in EXPERIMENTS.items():
        done = RESULTS / name / "done.txt"
        if done.exists():
            print("Done:", name)
            continue
        print("\n=====", name, "=====", flush=True)
        if script == "train_yolo.py" and (RESULTS / name / "weights" / "last.pt").exists():
            extra = ["--resume"]
        subprocess.run([sys.executable, ROOT / "src" / script, "--name", name, "--epochs", "30", *extra],
                       check=True)
        done.touch()
    subprocess.run([sys.executable, ROOT / "src" / "evaluate.py"], check=True)


if __name__ == "__main__":
    main()
