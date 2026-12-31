"""Metoda bez sieci neuronowej: szuka ciemnych i cienkich bruzd na środku dłoni.

Nie wie, która linia jest która. Zwraca tylko punkty, które leżą na bruzdach.
Liczby 0.9, 0.16 i 0.4 dobraliśmy na 80 zdjęciach z walidacji.
"""
import cv2
import numpy as np


def find_creases(bgr):
    s = 640 / max(bgr.shape[:2])
    bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

    # 1. dłoń to piksele w kolorze skóry, a jej środek to punkt najdalej od brzegu
    skin = cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb), (30, 135, 75), (255, 185, 130))
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    _, radius, _, center = cv2.minMaxLoc(cv2.distanceTransform(skin, cv2.DIST_L2, 5))
    palm = cv2.circle(np.zeros_like(skin), center, int(0.9 * radius), 255, -1) > 0
    if radius < 15:
        return np.empty((0, 2))

    # 2. black-hat zostawia miejsca ciemne i cienkie, bierzemy 16% najmocniejszych
    k = int(radius / 6) | 1
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    creases = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    mask = ((creases >= np.quantile(creases[palm], 1 - 0.16)) & palm).astype(np.uint8)

    # 3. krótkie kawałki to zwykle śmieci, więc je wyrzucamy
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    long_ones = [i for i in range(1, len(stats)) if np.hypot(stats[i, 2], stats[i, 3]) > 0.4 * radius]
    y, x = np.nonzero(np.isin(labels, long_ones))
    return np.c_[x, y] / s
