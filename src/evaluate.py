"""Evaluates all models in the same way, saves a table and charts in results/comparison.

    python src/evaluate.py             # evaluation (a few minutes) and charts
    python src/evaluate.py --charts    # only charts from the saved table

Metrics (in %):
    hit        line found with a mean error below 5% of the size of the line layout
    f1         agreement of drawn lines without asking which line is which (2% tolerance),
               so the method without a network can be compared too
    features   how many fortune features are the same as those read from the ground truth
               (YOLO only, because U-Net does not say where a line starts)
The best model is chosen on valid and its result is reported on test.
"""
import csv
import random
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

from classic import find_creases
from common import DATA, LINES, RESULTS, draw, length, read_label, resample, yolo_lines
from experiments import EXPERIMENTS
from features import REQUIRED, palm_features

OUT = RESULTS / "comparison"
LABELS = {"classic": "Metoda klasyczna"} | {n: e[0] for n, e in EXPERIMENTS.items()}
FEATURES = [("heart", "start"), ("heart", "length"), ("heart", "position"), ("head", "start"),
            ("head", "slope"), ("life", "length"), ("life", "shape"), ("life", "start"),
            ("fate", "start"), ("fate", "end")]


def load_detector(name):
    """Returns a function: image -> {line: points}."""
    weights = RESULTS / name / "weights" / "best.pt"
    if name == "unet":
        from unet import load_model, unet_lines
        model = load_model(weights)
        return lambda bgr: unet_lines(model, bgr)
    from ultralytics import YOLO
    model = YOLO(weights)
    return lambda bgr: yolo_lines(model, bgr, 320 if name == "yolo_320" else 640)


def nearest(a, b):
    """For each point of a the distance to the nearest point of b, and the other way round."""
    d = np.linalg.norm(a[:, None] - b[None], axis=2)
    return d.min(1), d.min(0)


def evaluate(name, split):
    """Returns the model's metrics; for networks it also saves example photos."""
    detect = None if name == "classic" else load_detector(name)
    f1, errors, length_errors, same, photos = [], [], [], [], []
    for path in sorted((DATA / split / "images").iterdir()):
        bgr = cv2.imread(str(path))
        truth = read_label(DATA / split / "labels" / f"{path.stem}.txt", bgr.shape[1], bgr.shape[0])
        size = np.linalg.norm(np.ptp(np.concatenate(list(truth.values())), axis=0))
        lines = detect(bgr) if detect else {}
        points = [resample(p) for p in lines.values()] if detect else [find_creases(bgr)]
        if sum(map(len, points)):
            d1, d2 = nearest(np.concatenate(points), np.concatenate([resample(p) for p in truth.values()]))
            precision, recall = (d1 < 0.02 * size).mean(), (d2 < 0.02 * size).mean()
            f1.append(2 * precision * recall / max(precision + recall, 1e-9))
        else:
            f1.append(0)
        if not detect:
            continue
        error = [np.mean([d.mean() for d in nearest(resample(truth[n]), resample(lines[n]))]) / size
                 if n in lines else np.inf for n in LINES]
        errors.append(error)
        length_errors += [abs(length(lines[n]) / length(truth[n]) - 1) for n in lines]
        if name != "unet" and all(n in lines for n in REQUIRED):
            t, m = palm_features(truth)[0], palm_features(lines)[0]
            same.append([t[line].get(k) == m[line].get(k) for line, k in FEATURES])
        photos.append((np.mean(error), path, lines, truth))

    result = {"f1": np.mean(f1)}
    if detect:
        errors = np.array(errors)
        hit = errors < 0.05
        result |= {"hit": hit.mean(), "all_4": hit.all(1).mean()}
        result |= {f"hit_{n}": hit[:, i].mean() for i, n in enumerate(LINES)}
        result |= {"median_error": np.median(errors[np.isfinite(errors)]),
                   "median_length_error": np.median(length_errors)}
    if same:
        result["features"] = np.mean(same)
        result |= {f"feature_{line}_{k}": v for (line, k), v in zip(FEATURES, np.mean(same, axis=0))}
    if photos and split == "test":
        save_board(random.Random(42).sample(photos, 8), OUT / f"examples_{name}.jpg")
        save_board(sorted(photos, key=lambda p: -p[0])[:8], OUT / f"worst_{name}.jpg")
    return {k: round(100 * float(v), 2) for k, v in result.items()}


def save_board(photos, path, side=420):
    board = Image.new("RGB", (4 * side, 2 * side))
    for i, (_, photo, lines, truth) in enumerate(photos):
        tile = ImageOps.pad(draw(Image.open(photo), lines, truth), (side, side))
        board.paste(tile, (i % 4 * side, i // 4 * side))
    board.save(path)


def bar_chart(filename, title, table, columns):
    """Horizontal bars, one panel per column {panel title: table column}."""
    fig, axes = plt.subplots(1, len(columns), figsize=(5 + 2.2 * len(columns), 4), sharey=True, squeeze=False)
    for ax, (panel, column) in zip(axes[0], columns.items()):
        rows = [r for r in table if r["split"] == "test" and r[column]]
        bars = ax.barh([LABELS[r["model"]] for r in rows], [float(r[column]) for r in rows],
                       height=0.55, color="#257de0")
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
        ax.set(title=panel, xlim=(0, 118), xticks=[0, 50, 100])
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].invert_yaxis()
    fig.suptitle(title, y=1.02)
    fig.savefig(OUT / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def learning_curves(filename, title, series):
    """YOLO training progress: {label: experiment name}."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for (label, name), color in zip(series.items(), ["#257de0", "#f47230", "#00b894"]):
        with open(RESULTS / name / "results.csv") as f:
            y = [float(r["metrics/mAP50-95(P)"]) for r in csv.DictReader(f)]
        ax.plot(range(1, len(y) + 1), y, label=label, color=color, lw=2)
    ax.set(title=title, xlabel="epoka", ylabel="mAP50-95 (walidacja)", ylim=0)
    ax.grid(axis="y", color="#e6e6e6")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(OUT / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_charts(table):
    """Chart texts are in Polish, because the report is in Polish."""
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


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if "--charts" not in sys.argv:
        table = []
        for name in LABELS:
            for split in ("valid", "test"):
                table.append({"model": name, "split": split, **evaluate(name, split)})
                print({k: table[-1].get(k) for k in ("model", "split", "hit", "f1", "features")}, flush=True)
        with open(OUT / "table.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, table[-1])
            writer.writeheader()
            writer.writerows(table)
    with open(OUT / "table.csv") as f:
        make_charts(list(csv.DictReader(f)))
    print("Table and charts: results/comparison")


if __name__ == "__main__":
    main()
