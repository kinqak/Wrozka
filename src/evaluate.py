"""Ocenia wszystkie modele tak samo. Tabela i wykresy trafiają do results/comparison.

    python src/evaluate.py             # ocena (kilka minut) i wykresy
    python src/evaluate.py --charts    # same wykresy z zapisanej tabeli

Co liczymy (w procentach):
    hit        czy linia jest na swoim miejscu, czyli średni błąd jest mniejszy niż 5%
    f1         czy narysowane linie zgadzają się ze wzorem (tolerancja 2%), bez pytania,
               która jest która, dzięki czemu można ocenić też metodę bez sieci
    features   ile cech do wróżby wyszło tak samo jak ze wzoru
               (tylko YOLO, bo U-Net nie mówi, gdzie linia się zaczyna)
Modele porównujemy na walidacji, a końcowy wynik podajemy na teście.
"""
import csv
import random
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

from classic import find_creases
from common import DATA, LINES, RESULTS, draw, read_label, resample, yolo_lines
from experiments import EXPERIMENTS
from features import REQUIRED, palm_features

OUT = RESULTS / "comparison"
LABELS = {"classic": "Metoda klasyczna"} | {n: e[0] for n, e in EXPERIMENTS.items()}
FEATURES = [("heart", "start"), ("heart", "length"), ("heart", "position"), ("head", "start"),
            ("head", "slope"), ("life", "length"), ("life", "shape"), ("life", "start"),
            ("fate", "start"), ("fate", "end")]


def load_detector(name):
    """Wczytuje model i zwraca funkcję, która na zdjęciu znajduje linie."""
    weights = RESULTS / name / "weights" / "best.pt"
    if name.startswith("unet"):
        from unet import load_model, unet_lines
        model = load_model(weights)
        return lambda bgr: unet_lines(model, bgr, 480 if name == "unet_480" else 320)
    from ultralytics import YOLO
    model = YOLO(weights)
    return lambda bgr: yolo_lines(model, bgr, 320 if name == "yolo_320" else 640)


def nearest(a, b):
    """Dla każdego punktu z a odległość do najbliższego punktu z b, i na odwrót."""
    d = np.linalg.norm(a[:, None] - b[None], axis=2)
    return d.min(1), d.min(0)


def evaluate(name, split):
    """Liczy wyniki jednego modelu. Dla sieci zapisuje też przykładowe zdjęcia."""
    detect = None if name == "classic" else load_detector(name)
    f1, errors, same, photos = [], [], [], []
    for path in sorted((DATA / split / "images").iterdir()):
        bgr = cv2.imread(str(path))
        truth = read_label(DATA / split / "labels" / f"{path.stem}.txt", bgr.shape[1], bgr.shape[0])
        # wielkość układu linii na zdjęciu, względem niej mierzymy błędy
        size = np.linalg.norm(np.ptp(np.concatenate(list(truth.values())), axis=0))
        lines = detect(bgr) if detect else {}
        points = [resample(p) for p in lines.values()] if detect else [find_creases(bgr)]
        if sum(map(len, points)):
            d1, d2 = nearest(np.concatenate(points), np.concatenate([resample(p) for p in truth.values()]))
            # precision: ile z tego, co narysował model, jest dobre; recall: ile wzoru znalazł
            precision, recall = (d1 < 0.02 * size).mean(), (d2 < 0.02 * size).mean()
            f1.append(2 * precision * recall / max(precision + recall, 1e-9))
        else:
            f1.append(0)
        if not detect:
            continue
        # średnia odległość od wzoru, a gdy linii nie ma, to błąd jest nieskończony
        error = [np.mean([d.mean() for d in nearest(resample(truth[n]), resample(lines[n]))]) / size
                 if n in lines else np.inf for n in LINES]
        errors.append(error)
        if name.startswith("yolo") and all(n in lines for n in REQUIRED):
            t, m = palm_features(truth)[0], palm_features(lines)[0]
            same.append([t[line].get(k) == m[line].get(k) for line, k in FEATURES])
        photos.append((np.mean(error), path, lines, truth))

    result = {"f1": np.mean(f1)}
    if detect:
        errors = np.array(errors)
        hit = errors < 0.05
        result |= {"hit": hit.mean(), "all_4": hit.all(1).mean()}
        result |= {f"hit_{n}": hit[:, i].mean() for i, n in enumerate(LINES)}
        result["median_error"] = np.median(errors[np.isfinite(errors)])
    if same:
        result["features"] = np.mean(same)
        result |= {f"feature_{line}_{k}": v for (line, k), v in zip(FEATURES, np.mean(same, axis=0))}
    if photos and split == "test":
        save_board(random.Random(42).sample(photos, 8), OUT / f"examples_{name}.jpg")
        save_board(sorted(photos, key=lambda p: -p[0])[:8], OUT / f"worst_{name}.jpg")
    return {k: round(100 * float(v), 2) for k, v in result.items()}


def save_board(photos, path, side=420):
    """Skleja 8 zdjęć w jeden obrazek."""
    board = Image.new("RGB", (4 * side, 2 * side))
    for i, (_, photo, lines, truth) in enumerate(photos):
        tile = ImageOps.pad(draw(Image.open(photo), lines, truth), (side, side))
        board.paste(tile, (i % 4 * side, i // 4 * side))
    board.save(path)


def bar_chart(filename, title, table, columns):
    """Wykres słupkowy, osobna część dla każdej kolumny z tabeli."""
    fig, axes = plt.subplots(1, len(columns), figsize=(5 + 2.2 * len(columns), 5.5), sharey=True, squeeze=False)
    for ax, (panel, column) in zip(axes[0], columns.items()):
        rows = [r for r in table if r["split"] == "test" and r[column] and "seed" not in r["model"]]
        bars = ax.barh([LABELS[r["model"]] for r in rows], [float(r[column]) for r in rows],
                       height=0.55, color="#257de0")
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
        ax.set(title=panel, xlim=(0, 118), xticks=[0, 50, 100])
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].invert_yaxis()
    fig.suptitle(title, y=1.02)
    fig.savefig(OUT / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def learning_curves(filename, title, series, column="metrics/mAP50-95(P)", ylabel="mAP50-95"):
    """Pokazuje, jak sieć uczyła się z epoki na epokę."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for (label, name), color in zip(series.items(), ["#257de0", "#f47230", "#00b894", "#8e44ad"]):
        with open(RESULTS / name / "results.csv") as f:
            y = [float(r[column]) for r in csv.DictReader(f)]
        ax.plot(range(1, len(y) + 1), y, label=label, color=color, lw=2)
    ax.set(title=title, xlabel="epoka", ylabel=f"{ylabel} (walidacja)", ylim=0)
    ax.grid(axis="y", color="#e6e6e6")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(OUT / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_charts(table):
    """Rysuje wszystkie wykresy do raportu."""
    bar_chart("hit.png", "Odsetek poprawnie wykrytych linii, zbiór testowy (%)", table,
              {"serce": "hit_heart", "głowa": "hit_head", "życie": "hit_life", "los": "hit_fate", "razem": "hit"})
    bar_chart("f1_and_features.png", "Miara F1 i zgodność cech, zbiór testowy (%)", table,
              {"F1": "f1", "zgodność cech": "features"})
    learning_curves("curves_lr.png", "Wpływ współczynnika uczenia",
                    {"0,001": "yolo_30", "0,01": "yolo_lr_high", "0,0001": "yolo_lr_low"})
    learning_curves("curves_start.png", "Wpływ wag początkowych i rozdzielczości",
                    {"model bazowy": "yolo_30", "bez transferu wiedzy": "yolo_scratch", "obraz 320×320": "yolo_320"})
    learning_curves("curves_rotation.png", "Wpływ augmentacji obrotem",
                    {"obrót ±20°": "yolo_30", "bez obrotu": "yolo_no_rotation"})
    learning_curves("curves_unet_optimizer.png", "U-Net: optymalizator i współczynnik uczenia",
                    {"AdamW 0,001 (bazowy)": "unet", "AdamW 0,01": "unet_lr_high", "AdamW 0,0001": "unet_lr_low",
                     "SGD 0,01": "unet_sgd"}, "val_dice", "Dice")
    learning_curves("curves_unet_setup.png", "U-Net: augmentacja, funkcja straty i rozdzielczość",
                    {"model bazowy": "unet", "bez augmentacji": "unet_no_augment", "strata tylko BCE": "unet_no_dice",
                     "obraz 480×480": "unet_480"}, "val_dice", "Dice")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if "--charts" not in sys.argv:
        table = []
        for name in LABELS:
            for split in ("valid", "test"):
                table.append({"model": name, "split": split, **evaluate(name, split)})
                print({k: table[-1].get(k) for k in ("model", "split", "hit", "f1", "features")}, flush=True)
        with open(OUT / "table.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, max(table, key=len))
            writer.writeheader()
            writer.writerows(table)
    with open(OUT / "table.csv") as f:
        make_charts(list(csv.DictReader(f)))
    print("Table and charts: results/comparison")


if __name__ == "__main__":
    main()
