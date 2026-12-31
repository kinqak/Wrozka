"""Nasza mała sieć U-Net, uczona od zera. Dla każdego piksela mówi, na której linii leży.

    python src/unet.py

Sieć ma 4 wyjścia, po jednym na linię, bo linie mogą się przecinać.
"""
import argparse
import csv
import random
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import DATA, LINES, RESULTS, read_label

SIZE = 320  # bok zdjęcia w pikselach
BATCH = 16


def block(n_in, n_out):
    """Klocek, z którego zbudowana jest cała sieć: dwa razy konwolucja, BatchNorm i ReLU."""
    return nn.Sequential(nn.Conv2d(n_in, n_out, 3, padding=1, bias=False), nn.BatchNorm2d(n_out), nn.ReLU(True),
                         nn.Conv2d(n_out, n_out, 3, padding=1, bias=False), nn.BatchNorm2d(n_out), nn.ReLU(True))


class UNet(nn.Module):
    def __init__(self, channels=(24, 48, 96, 192, 384)):
        super().__init__()
        self.down = nn.ModuleList(block(a, b) for a, b in zip((3,) + channels[:-1], channels))
        pairs = list(zip(channels[:0:-1], channels[-2::-1]))
        self.upsample = nn.ModuleList(nn.ConvTranspose2d(a, b, 2, 2) for a, b in pairs)
        self.up = nn.ModuleList(block(2 * b, b) for _, b in pairs)
        self.output = nn.Conv2d(channels[0], len(LINES), 1)
        # linia to mniej niż 1% pikseli, więc na start sieć zakłada, że nigdzie jej nie ma
        nn.init.constant_(self.output.bias, -4.6)

    def forward(self, x):
        # w dół: zdjęcie się zmniejsza, a wyniki po drodze zapamiętujemy
        skips = []
        for i, layer in enumerate(self.down):
            x = layer(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        # w górę: powiększamy i dokładamy zapamiętane szczegóły (połączenia skrótowe)
        for upsample, layer, skip in zip(self.upsample, self.up, skips[-2::-1]):
            x = layer(torch.cat([upsample(x), skip], 1))
        return self.output(x)


def to_square(bgr, size=SIZE):
    """Zmniejsza zdjęcie do kwadratu z szarym marginesem. Zwraca je razem ze skalą."""
    s = size / max(bgr.shape[:2])
    small = cv2.resize(bgr, (min(size, round(bgr.shape[1] * s)), min(size, round(bgr.shape[0] * s))),
                       interpolation=cv2.INTER_AREA)
    square = np.full((size, size, 3), 114, np.uint8)
    square[:small.shape[0], :small.shape[1]] = small
    return square, s


def load_set(name, size=SIZE):
    """Wczytuje do pamięci wszystkie zdjęcia i punkty z jednego zbioru."""
    images, points = [], []
    for path in sorted((DATA / name / "images").iterdir()):
        bgr = cv2.imread(str(path))
        image, s = to_square(bgr, size)
        label = read_label(DATA / name / "labels" / f"{path.stem}.txt", bgr.shape[1], bgr.shape[0])
        images.append(image)
        points.append(np.stack([label[n] * s for n in LINES]).astype(np.float32))
    return np.stack(images), np.stack(points)


def make_batch(images, points, indices, rng=None):
    """Przygotowuje porcję zdjęć i masek, czyli obrazków z narysowanymi liniami.

    Gdy podamy `rng`, zdjęcia są losowo obracane, odbijane, skalowane, przesuwane i rozjaśniane.
    """
    xs, ys = [], []
    size = images.shape[1]
    for i in indices:
        image, p = images[i], points[i]
        if rng is not None:
            m = cv2.getRotationMatrix2D((size / 2, size / 2), rng.uniform(-20, 20), rng.uniform(0.8, 1.3))
            if rng.random() < 0.5:
                m = m @ np.array([[-1, 0, size], [0, 1, 0], [0, 0, 1.0]])
            m[:, 2] += [rng.uniform(-0.1, 0.1) * size, rng.uniform(-0.1, 0.1) * size]
            image = cv2.warpAffine(image, m, (size, size), borderValue=(114, 114, 114))
            image = cv2.convertScaleAbs(image, alpha=rng.uniform(0.7, 1.3), beta=rng.uniform(-20, 20))
            p = p @ m[:, :2].T + m[:, 2]
        mask = np.zeros((4, size, size), np.uint8)
        for k in range(4):
            cv2.polylines(mask[k], [np.round(p[k]).astype(np.int32)], False, 1, thickness=round(3 * size / SIZE))
        xs.append(image)
        ys.append(mask)
    x = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).float() / 255
    return x, torch.from_numpy(np.stack(ys)).float()


def dice(p, y):
    """Jak bardzo wynik pokrywa się ze wzorem: 0 to wcale, 1 to idealnie."""
    return ((2 * (p * y).sum((2, 3)) + 1) / (p.sum((2, 3)) + y.sum((2, 3)) + 1)).mean()


def loss_fn(output, y, with_dice=True):
    """Strata: BCE ocenia każdy piksel osobno, a Dice całą linię naraz."""
    # piksele linii liczą się 10 razy mocniej, bo jest ich bardzo mało
    weight = torch.full((1, 1, 1), 10.0, device=y.device)
    bce = F.binary_cross_entropy_with_logits(output, y, pos_weight=weight)
    return bce + 1 - dice(output.sigmoid(), y) if with_dice else bce


def map_to_line(prob):
    """Zamienia mapę od sieci na punkty biegnące środkiem linii."""
    y, x = np.nonzero(prob > 0.5)
    if len(x) < 10:
        return None  # za mało pikseli, uznajemy, że linii nie ma
    p = np.c_[x, y].astype(float)
    direction = np.linalg.svd(p - p.mean(0), full_matrices=False)[2][0]  # główny kierunek linii
    piece = (p @ direction) // 4  # tniemy linię co 4 piksele i bierzemy środek każdego kawałka
    return np.array([p[piece == k].mean(0) for k in np.unique(piece)])


def load_model(path):
    """Wczytuje nauczoną sieć z pliku."""
    model = UNet()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    return model.eval()


@torch.no_grad()
def unet_lines(model, bgr, size=SIZE):
    """Znajduje linie na jednym zdjęciu i przelicza je na jego oryginalny rozmiar."""
    image, s = to_square(bgr, size)
    maps = model(torch.from_numpy(image).permute(2, 0, 1)[None].float() / 255).sigmoid()[0].numpy()
    lines = {n: map_to_line(m) for n, m in zip(LINES, maps)}
    return {n: p / s for n, p in lines.items() if p is not None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="unet")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--size", type=int, default=SIZE, help="bok zdjęcia w pikselach")
    p.add_argument("--lr", type=float, default=0.001, help="krok uczenia")
    p.add_argument("--optimizer", choices=["adamw", "sgd"], default="adamw")
    p.add_argument("--no-augment", action="store_true", help="bez losowych zmian zdjęć")
    p.add_argument("--no-dice", action="store_true", help="strata tylko BCE")
    p.add_argument("--seed", type=int, default=42, help="ziarno losowości")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    folder = RESULTS / a.name
    (folder / "weights").mkdir(parents=True, exist_ok=True)
    print("Loading images...")
    train_x, train_p = load_set("train", a.size)
    valid_x, valid_p = load_set("valid", a.size)
    model = UNet().to(device)
    if a.optimizer == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9, weight_decay=1e-4)
    # krok uczenia maleje z każdą epoką, żeby pod koniec sieć uczyła się ostrożniej
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, a.epochs, eta_min=0.00001)
    best, history = -1.0, []

    for epoch in range(a.epochs):
        start, rng = time.time(), random.Random(1000 * a.seed + epoch)
        order = rng.sample(range(len(train_x)), len(train_x))
        # nauka na zbiorze treningowym
        model.train()
        losses = []
        for i in range(0, len(train_x) - BATCH + 1, BATCH):
            x, y = make_batch(train_x, train_p, order[i:i + BATCH], None if a.no_augment else rng)
            loss = loss_fn(model(x.to(device)), y.to(device), not a.no_dice)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()

        # sprawdzenie na walidacji, tu sieć już się nie uczy
        model.eval()
        valid = []
        with torch.no_grad():
            for i in range(0, len(valid_x), BATCH):
                x, y = make_batch(valid_x, valid_p, range(i, min(i + BATCH, len(valid_x))))
                output, y = model(x.to(device)), y.to(device)
                valid += [(loss_fn(output, y, not a.no_dice).item(), dice(output.sigmoid(), y).item())] * len(x)
        valid_loss, valid_dice = np.mean(valid, axis=0)
        history.append([epoch + 1, np.mean(losses), valid_loss, valid_dice])
        with open(folder / "results.csv", "w", newline="") as f:
            csv.writer(f).writerows([["epoch", "train_loss", "val_loss", "val_dice"], *history])
        # zapisujemy tylko najlepszą epokę
        if valid_dice > best:
            best = valid_dice
            torch.save({"model": model.state_dict()}, folder / "weights" / "best.pt")
        print(f"epoch {epoch + 1}/{a.epochs}  loss {np.mean(losses):.3f}  dice {valid_dice:.3f}  "
              f"{time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
