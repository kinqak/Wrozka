"""Turns palm lines (10 points each) into features from the fortune database.

Points are converted to the palm's own coordinate system, so photo rotation, distance
from the camera and left/right hand do not matter:
    origin = start of the life line (between the thumb and the index finger),
    x axis = towards the end of the heart line (edge below the little finger), where x = 1,
    y axis = towards the fingers (the wrist has negative y).

The thresholds are our choice: the book uses words ("short", "widely separated"),
and we picked the numbers from the distribution of measurements in the training set.
"""
import numpy as np

from common import length, resample

REQUIRED = ("head", "heart", "life")


def distance(point, line):
    return np.linalg.norm(resample(line) - point, axis=1).min()


def to_palm_system(lines):
    origin, edge, bottom = lines["life"][0], lines["heart"][-1], lines["life"][-1]
    width = np.linalg.norm(edge - origin)
    x = (edge - origin) / width
    y = np.array([-x[1], x[0]])
    if (bottom - origin) @ y > 0:
        y = -y
    return {n: np.c_[(p - origin) @ x, (p - origin) @ y] / width for n, p in lines.items()}


def pick(value, thresholds, names):
    """Thresholds are increasing; there is one more name than thresholds."""
    return names[int(np.searchsorted(thresholds, value, side="right"))]


def palm_features(lines):
    """lines: {fate/head/heart/life: array (n, 2)} -> (features, relative life length 0-1)."""
    palm = to_palm_system(lines)
    head, heart, life = palm["head"], palm["heart"], palm["life"]
    f = {"heart": {}, "head": {}, "life": {}, "fate": {}}

    # heart: starts below the index finger (Mount of Jupiter) or the middle finger (Saturn)
    if distance(heart[0], head) < 0.12:
        f["heart"]["start"] = "drooping"
    else:
        f["heart"]["start"] = pick(heart[0][0], [0.15, 0.22, 0.29],
                                   ["jupiter_edge", "jupiter_center", "between_fingers", "saturn"])
    f["heart"]["length"] = pick(length(heart), [0.69, 0.93], ["short", None, "very_long"])
    if min(distance(p, head) for p in resample(heart, 30)) < 0.10:
        f["heart"]["position"] = "low"

    # head
    gap = distance(head[0], life)
    if gap > 0.02 and head[0][1] < -0.02:
        f["head"]["start"] = "inside_life_line"
    else:
        f["head"]["start"] = pick(gap, [0.03, 0.09],
                                  ["joined_with_life_line", "slightly_separated", "widely_separated"])
    dx, dy = head[-1] - head[0]
    angle = np.degrees(np.arctan2(-dy, dx))
    f["head"]["slope"] = pick(angle, [17, 23.5], ["straight", "gently_sloping", "steeply_sloping"])

    # life
    life_length = float(np.clip((length(life) - 0.64) / (1.12 - 0.64), 0, 1))
    f["life"]["length"] = pick(life_length, [1 / 3, 2 / 3], ["short", "medium", "long"])
    d = life - life[0]
    chord = d[-1] / max(np.linalg.norm(d[-1]), 1e-9)
    arc = np.abs(d[:, 0] * chord[1] - d[:, 1] * chord[0]).max()  # farthest point from the chord
    f["life"]["shape"] = pick(arc, [0.10, 0.16], ["flat", None, "wide_arc"])
    # the closer it is to the start of the heart line, the higher the life line starts
    f["life"]["start"] = pick(heart[0][1], [0.14, 0.30], ["high", None, "low"])

    # fate: in the data it goes from the top, but the book reads it from the wrist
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
