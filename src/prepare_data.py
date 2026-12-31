"""Krok 1: poprawia etykiety i dzieli zdjęcia na trening, walidację i test.

Potrzebne: data/Palm lines recognition (z Roboflow) i data/HandInfo.csv (kto jest na zdjęciu)
Wynik:     data/prepared
"""
import csv
import random
import re
from collections import defaultdict

import numpy as np
from PIL import Image

from common import DATA, LINES, ROOT

SOURCE = ROOT / "data" / "Palm lines recognition"
SHARES = {"train": 0.70, "valid": 0.15, "test": 0.15}


def source_and_number(name):
    """Z nazwy pliku odczytuje, skąd jest zdjęcie i jaki ma numer."""
    for source, pattern in {"11k_hands": r"Hand_(\d+)", "FIMG": r"FIMG_(\d+)",
                            "IMG": r"IMG_(\d+)_JPG", "image_palm": r"(\d+)_image_palm"}.items():
        if m := re.match(pattern, name):
            return source, int(m[1])
    return "other", 0


def is_rotated(source, number, label):
    """Sprawdza, czy etykieta jest obrócona o 90 stopni względem zdjęcia.

    W serii IMG obrócone są wszystkie. W serii FIMG tylko te, w których linie losu i życia
    biegną w dół, choć nadgarstek jest po prawej (zdjęcie 355 to wyjątek, sprawdzony ręcznie).
    """
    if source == "FIMG" and number != 355:
        rows = label[np.isin(label[:, 0], [LINES.index("fate"), LINES.index("life")])]
        dx, dy = (rows[:, -3:-1] - rows[:, 5:7]).sum(0)  # ostatni punkt minus pierwszy
        return dy > dx
    return source == "IMG"


def rotate_back(label):
    """Cofa obrót: punkt (x, y) zamienia się w (y, 1 - x)."""
    label = label.copy()
    label[:, [1, 2, 3, 4]] = np.c_[label[:, 2], 1 - label[:, 1], label[:, 4], label[:, 3]]
    x, y = label[:, 5::3].copy(), label[:, 6::3].copy()
    label[:, 5::3], label[:, 6::3] = y, 1 - x
    return label


def make_groups(photos):
    """Łączy zdjęcia w grupy, żeby jedna osoba nie trafiła i do treningu, i do testu.

    Inaczej test byłby za łatwy. W 11k Hands wiemy, kto jest na zdjęciu.
    W pozostałych źródłach tego nie wiemy, więc grupa to około 25 zdjęć z rzędu.
    """
    with open(ROOT / "data" / "HandInfo.csv", encoding="utf-8-sig") as f:
        people = {int(re.search(r"\d+", r["imageName"])[0]): r["id"] for r in csv.DictReader(f)}
    groups = defaultdict(list)
    last = defaultdict(lambda: (0, 0, 0))  # źródło: (numer grupy, ile ma zdjęć, poprzedni numer)
    for photo in sorted(photos, key=lambda p: p["number"]):
        source, number = photo["source"], photo["number"]
        if source == "11k_hands":
            groups[source, f"person_{people[number]}"].append(photo)
            continue
        block, count, previous = last[source]
        if source != "other" and (count >= 50 or (count >= 25 and number - previous > 1)):
            block, count = block + 1, 0
        groups[source, f"{block:03d}"].append(photo)
        last[source] = block, count + 1, number
    return groups


def assign_sets(groups):
    """Miesza grupy i każdą dokłada tam, gdzie najbardziej brakuje zdjęć."""
    rng = random.Random(42)
    for source in ["11k_hands", "FIMG", "IMG", "image_palm", "other"]:
        group_list = [groups[k] for k in sorted(groups) if k[0] == source]
        rng.shuffle(group_list)
        total, state = sum(map(len, group_list)), dict.fromkeys(SHARES, 0)
        for group in group_list:
            best = max(SHARES, key=lambda s: SHARES[s] - state[s] / total)
            state[best] += len(group)
            for photo in group:
                photo["set"] = best


def main():
    photos, seen = [], set()
    for path in sorted(SOURCE.glob("*/images/*")):
        text = (path.parent.parent / "labels" / f"{path.stem}.txt").read_text().split("\n")
        label = np.array([row.split() for row in text if row.strip()], dtype=float)
        original = path.name.split(".rf.")[0]
        # pomijamy powtórki i zdjęcia, które nie mają wszystkich 4 linii
        if len(label) != 4 or set(label[:, 0]) != {0, 1, 2, 3} or original in seen:
            continue
        seen.add(original)
        source, number = source_and_number(path.name)
        if is_rotated(source, number, label):
            label = rotate_back(label)
        photos.append({"path": path, "source": source, "number": number, "label": label})

    assign_sets(make_groups(photos))
    for photo in photos:
        folder = DATA / photo["set"]
        (folder / "images").mkdir(parents=True, exist_ok=True)
        (folder / "labels").mkdir(exist_ok=True)
        image = Image.open(photo["path"]).convert("RGB")
        image.thumbnail((1024, 1024))
        image.save(folder / "images" / f"{photo['path'].stem}.jpg", quality=92)
        np.savetxt(folder / "labels" / f"{photo['path'].stem}.txt", photo["label"], fmt="%g")

    (DATA / "data.yaml").write_text(
        f'path: "{DATA}"\ntrain: train/images\nval: valid/images\ntest: test/images\n'
        f"kpt_shape: [10, 3]\nflip_idx: {list(range(10))}\nnames: {LINES}\n", encoding="utf-8")
    print({s: sum(p["set"] == s for p in photos) for s in SHARES})


if __name__ == "__main__":
    main()
