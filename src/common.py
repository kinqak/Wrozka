"""Helpers shared by several files: paths, reading lines, measuring and drawing."""
from pathlib import Path

import numpy as np
from PIL import ImageDraw
from pillow_heif import register_heif_opener

register_heif_opener()  # Pillow can now open HEIC photos from iPhone

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "prepared"
RESULTS = ROOT / "results"
LINES = ["fate", "head", "heart", "life"]
COLORS = {"fate": "#ffd400", "head": "#00b4ff", "heart": "#ff3b6b", "life": "#35e05a"}


def resample(points, count=100):
    """Points spread evenly along a polyline."""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    t = np.linspace(0, d[-1], count)
    return np.c_[np.interp(t, d, points[:, 0]), np.interp(t, d, points[:, 1])]


def length(points):
    return np.linalg.norm(np.diff(points, axis=0), axis=1).sum()


def read_label(path, width, height):
    """YOLO label file -> {line: 10 points in pixels}."""
    lines = {}
    for row in path.read_text().splitlines():
        v = [float(x) for x in row.split()]
        lines[LINES[int(v[0])]] = np.array(v[5:]).reshape(-1, 3)[:, :2] * [width, height]
    return lines


def yolo_lines(model, image, size=640):
    """Most confident detection of each line. The threshold is low, because YOLO is unsure about the fate line."""
    r = model.predict(image, imgsz=size, conf=0.01, device="cpu", verbose=False)[0]
    lines = {}
    for i in r.boxes.conf.argsort().tolist():  # from the least confident, so the best one stays
        lines[LINES[int(r.boxes.cls[i])]] = r.keypoints.xy[i].cpu().numpy()
    return lines


def draw(image, lines, truth=None):
    """Colored lines are predictions, white dots are the ground truth."""
    image = image.copy()
    d = ImageDraw.Draw(image)
    w = max(3, max(image.size) // 200)
    for name, p in lines.items():
        d.line([tuple(x) for x in p.tolist()], fill=COLORS[name], width=w, joint="curve")
    for p in (truth or {}).values():
        for x, y in resample(p, 30):
            d.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill="white")
    return image
