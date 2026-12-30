"""Fortune teller: palm photo -> lines found by the network -> features -> fortune.

    python main.py my_palm.jpg --age 24 --day 5
"""
import argparse
import sys
from pathlib import Path

from PIL import Image, ImageOps
from ultralytics import YOLO

sys.path += ["src", "fortunes"]
from common import RESULTS, draw, yolo_lines
from features import REQUIRED, palm_features
from fortune_teller import tell_fortune

p = argparse.ArgumentParser()
p.add_argument("photo", type=Path, help="JPG, PNG or HEIC file")
p.add_argument("--age", type=int, default=0)
p.add_argument("--day", type=int, choices=range(1, 32), help="day of birth")
a = p.parse_args()

image = ImageOps.exif_transpose(Image.open(a.photo)).convert("RGB")
lines = yolo_lines(YOLO(RESULTS / "yolo_60" / "weights" / "best.pt"), image)
if any(n not in lines for n in REQUIRED):
    sys.exit("Wróżka nie widzi linii. Zrób zdjęcie całej otwartej dłoni, z bliska i w dobrym świetle.")

features, life_length = palm_features(lines)
for line, values in features.items():
    print(f"{line}: " + ", ".join(f"{k} = {v.replace('_', ' ')}" for k, v in values.items()))
print("\n" + tell_fortune(features, life_length, a.age, a.day))

(RESULTS / "fortunes").mkdir(exist_ok=True)
draw(image, lines).save(RESULTS / "fortunes" / f"{a.photo.stem}.jpg")
print(f"\nPhoto with lines: results/fortunes/{a.photo.stem}.jpg")
