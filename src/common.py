"""Funkcje, z których korzysta kilka plików: ścieżki, odczyt linii, mierzenie i rysowanie."""
from pathlib import Path

import numpy as np
from PIL import ImageDraw
from pillow_heif import register_heif_opener

register_heif_opener()  # dzięki temu otwierają się też zdjęcia HEIC z iPhone'a

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "prepared"
RESULTS = ROOT / "results"
LINES = ["fate", "head", "heart", "life"]
COLORS = {"fate": "#ffd400", "head": "#00b4ff", "heart": "#ff3b6b", "life": "#35e05a"}


def resample(points, count=100):
    """Rozkłada punkty równo wzdłuż linii (z 10 punktów robi np. 100)."""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    t = np.linspace(0, d[-1], count)
    return np.c_[np.interp(t, d, points[:, 0]), np.interp(t, d, points[:, 1])]


def length(points):
    """Długość linii, czyli suma odległości między kolejnymi punktami."""
    return np.linalg.norm(np.diff(points, axis=0), axis=1).sum()


def read_label(path, width, height):
    """Czyta plik z etykietą i zwraca 10 punktów w pikselach dla każdej linii."""
    lines = {}
    for row in path.read_text().splitlines():
        v = [float(x) for x in row.split()]
        lines[LINES[int(v[0])]] = np.array(v[5:]).reshape(-1, 3)[:, :2] * [width, height]
    return lines


def yolo_lines(model, image, size=640):
    """Dla każdej linii bierze to wykrycie, którego YOLO jest najbardziej pewne.

    Próg pewności jest niski (0.01), bo przy linii losu sieć rzadko jest czegoś pewna.
    """
    r = model.predict(image, imgsz=size, conf=0.01, device="cpu", verbose=False)[0]
    lines = {}
    for i in r.boxes.conf.argsort().tolist():  # od najmniej pewnych, więc na końcu zostaje najlepsze
        lines[LINES[int(r.boxes.cls[i])]] = r.keypoints.xy[i].cpu().numpy()
    return lines


def draw(image, lines, truth=None):
    """Rysuje linie na zdjęciu. Kolorowe to wynik sieci, białe kropki to wzór."""
    image = image.copy()
    d = ImageDraw.Draw(image)
    w = max(3, max(image.size) // 200)
    for name, p in lines.items():
        d.line([tuple(x) for x in p.tolist()], fill=COLORS[name], width=w, joint="curve")
    for p in (truth or {}).values():
        for x, y in resample(p, 30):
            d.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill="white")
    return image
