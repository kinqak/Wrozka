"""Zamienia linie dłoni na cechy, np. "linia życia krótka", z których powstaje wróżba.

Najpierw przeliczamy punkty na układ samej dłoni. Dzięki temu nieważne, czy zdjęcie jest
obrócone, zrobione z daleka i czy to lewa, czy prawa ręka:
    punkt zero = początek linii życia (między kciukiem a palcem wskazującym),
    oś x = w stronę końca linii serca (brzeg dłoni pod małym palcem), tam x = 1,
    oś y = w stronę palców (nadgarstek ma y ujemne).

Progi dobraliśmy sami. Książka mówi tylko "krótka" albo "szeroko oddzielona", więc liczby
wzięliśmy z tego, jak długie i jak ułożone są linie na zdjęciach treningowych.
"""
import numpy as np

from common import length, resample

REQUIRED = ("head", "heart", "life")


def distance(point, line):
    """Odległość punktu od najbliższego miejsca na linii."""
    return np.linalg.norm(resample(line) - point, axis=1).min()


def to_palm_system(lines):
    """Przelicza punkty z pikseli na układ dłoni opisany na górze pliku."""
    origin, edge, bottom = lines["life"][0], lines["heart"][-1], lines["life"][-1]
    width = np.linalg.norm(edge - origin)
    x = (edge - origin) / width
    y = np.array([-x[1], x[0]])
    if (bottom - origin) @ y > 0:  # oś y ma patrzeć w stronę palców, a nie nadgarstka
        y = -y
    return {n: np.c_[(p - origin) @ x, (p - origin) @ y] / width for n, p in lines.items()}


def pick(value, thresholds, names):
    """Zamienia liczbę na nazwę, np. poniżej pierwszego progu bierze pierwszą nazwę."""
    return names[int(np.searchsorted(thresholds, value, side="right"))]


def palm_features(lines):
    """Z linii robi cechy. Zwraca też długość linii życia w skali od 0 do 1."""
    palm = to_palm_system(lines)
    head, heart, life = palm["head"], palm["heart"], palm["life"]
    f = {"heart": {}, "head": {}, "life": {}, "fate": {}}

    # serce: sprawdzamy, czy zaczyna się pod palcem wskazującym (Jowisz), czy środkowym (Saturn)
    if distance(heart[0], head) < 0.12:
        f["heart"]["start"] = "drooping"
    else:
        f["heart"]["start"] = pick(heart[0][0], [0.15, 0.22, 0.29],
                                   ["jupiter_edge", "jupiter_center", "between_fingers", "saturn"])
    f["heart"]["length"] = pick(length(heart), [0.69, 0.93], ["short", None, "very_long"])
    if min(distance(p, head) for p in resample(heart, 30)) < 0.10:
        f["heart"]["position"] = "low"

    # głowa: czy początek łączy się z linią życia i jak mocno linia opada
    gap = distance(head[0], life)
    if gap > 0.02 and head[0][1] < -0.02:
        f["head"]["start"] = "inside_life_line"
    else:
        f["head"]["start"] = pick(gap, [0.03, 0.09],
                                  ["joined_with_life_line", "slightly_separated", "widely_separated"])
    dx, dy = head[-1] - head[0]
    angle = np.degrees(np.arctan2(-dy, dx))
    f["head"]["slope"] = pick(angle, [17, 23.5], ["straight", "gently_sloping", "steeply_sloping"])

    # życie: długość, łuk i to, jak wysoko się zaczyna
    life_length = float(np.clip((length(life) - 0.64) / (1.12 - 0.64), 0, 1))
    f["life"]["length"] = pick(life_length, [1 / 3, 2 / 3], ["short", "medium", "long"])
    d = life - life[0]
    chord = d[-1] / max(np.linalg.norm(d[-1]), 1e-9)
    arc = np.abs(d[:, 0] * chord[1] - d[:, 1] * chord[0]).max()  # jak daleko linia odchodzi od prostej
    f["life"]["shape"] = pick(arc, [0.10, 0.16], ["flat", None, "wide_arc"])
    # im bliżej początku linii serca, tym wyżej zaczyna się linia życia
    f["life"]["start"] = pick(heart[0][1], [0.14, 0.30], ["high", None, "low"])

    # los: w danych biegnie od góry, a książka czyta go od nadgarstka, więc odwracamy
    if "fate" not in palm:
        f["fate"]["presence"] = "absent"
    else:
        bottom, top = palm["fate"][-1], palm["fate"][0]
        if distance(bottom, head) < 0.15:
            f["fate"]["start"] = "from_head_line"
        elif distance(bottom, life) < 0.07:
            f["fate"]["start"] = "from_life_line"
        elif bottom[0] > 0.75:
            f["fate"]["start"] = "from_moon_mount"
        elif bottom[1] < -0.60:
            f["fate"]["start"] = "from_wrist"
        else:
            f["fate"]["start"] = "mid_palm"
        if distance(top, heart) < 0.03:
            f["fate"]["end"] = "with_heart_line_to_jupiter" if top[0] < 0.35 else "at_heart_line"
        elif distance(top, head) < 0.03:
            f["fate"]["end"] = "at_head_line"

    return {line: {k: v for k, v in w.items() if v is not None} for line, w in f.items()}, life_length
