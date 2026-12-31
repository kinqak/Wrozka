"""Strona internetowa z wróżką.

    python -m streamlit run app.py
"""
import sys
from datetime import date
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

sys.path += ["src", "fortunes"]
from common import COLORS, RESULTS, draw, yolo_lines
from features import REQUIRED, palm_features
from fortune_teller import tell_fortune


@st.cache_resource  # model wczytuje się raz, a nie po każdym kliknięciu
def load_model():
    return YOLO(RESULTS / "yolo_60" / "weights" / "best.pt")


def count_age(born, today):
    """Liczy wiek. Jeśli urodziny w tym roku dopiero będą, odejmuje rok."""
    return today.year - born.year - ((today.month, today.day) < (born.month, born.day))


st.set_page_config(page_title="Wróżka", page_icon="🔮", layout="wide")
st.html(Path("style/style.css"))
st.html("<div class='title'><div class='moon'></div><h1>Wróżka</h1><p>Pokaż mi dłoń, a powiem Ci, co skrywa.</p></div>")

left, right = st.columns(2, gap="medium")
photo = left.file_uploader("Zdjęcie otwartej dłoni (JPG, PNG lub HEIC)", type=["jpg", "jpeg", "png", "heic"])
left.caption("Zdjęcie służy tylko do wróżby i nie jest zapisywane.")
born = right.date_input("Data urodzenia", value=None, min_value=date(1920, 1, 1), max_value="today",
                        format="DD.MM.YYYY")

if right.button("Odczytaj moją dłoń", width="stretch"):
    if photo is None or born is None:
        st.warning("Dodaj zdjęcie dłoni i wybierz datę urodzenia.")
        st.stop()

    # exif_transpose obraca zdjęcie tak, jak było zrobione telefonem
    image = ImageOps.exif_transpose(Image.open(photo)).convert("RGB")
    with st.spinner("Wróżka patrzy na Twoją dłoń..."):
        lines = yolo_lines(load_model(), image)
    if any(n not in lines for n in REQUIRED):
        st.warning("Wróżka nie widzi linii. Zrób zdjęcie całej otwartej dłoni, z bliska i w dobrym świetle.")
        st.stop()

    features, life_length = palm_features(lines)
    fortune = tell_fortune(features, life_length, count_age(born, date.today()), born.day)

    # po lewej zdjęcie z liniami, po prawej wróżba
    left.image(draw(image, lines))
    names = {"heart": "serce", "head": "głowa", "life": "życie", "fate": "los"}
    left.html("<div class='legend'>" + "".join(
        f"<i style='background:{COLORS[n]}'></i>{name}" for n, name in names.items()) + "</div>")
    sentences = "".join(f"<p>{s}</p>" for s in fortune.split("\n"))
    right.html(f"<div class='card'><h2>Twoja wróżba</h2>{sentences}</div>")
    right.caption("Tylko dla zabawy. Chiromancja nie jest nauką.")
