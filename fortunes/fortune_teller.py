"""Układa wróżbę z cech dłoni. Gotowe zdania są w pliku fortunes.json."""
import json
import random
from pathlib import Path

BASE = json.loads((Path(__file__).parent / "fortunes.json").read_text(encoding="utf-8"))
ENTRIES = {(e["line"], e["feature"], e["value"]): e for e in BASE["entries"]}


def get_death_age(life_length, age):
    """Z długości linii życia robi wiek śmierci, od 49 do 98 lat.

    Wynik to wielokrotność 7, bo Cheiro dzieli życie na okresy po siedem lat.
    Samo przeliczenie wymyśliliśmy my. Wiek śmierci zawsze jest wyższy niż obecny.
    """
    result = round((49 + 49 * life_length) / 7) * 7
    while result <= age:
        result += 7
    return result


def get_turning_year(day, age):
    """Najbliższy ważny rok życia, zależny od dnia urodzenia (Cheiro, s. 112-115)."""
    years = BASE["turning_years"][str((day - 1) % 9 + 1)]
    return next((y for y in years if y > age), None)


def tell_fortune(features, life_length, age=0, day=None):
    """Składa całą wróżbę: powitanie, ważny rok, zdanie dla każdej cechy i pożegnanie."""
    death_age = get_death_age(life_length, age)
    sentences = [random.choice(BASE["greetings"])]
    year = get_turning_year(day, age) if day else None
    if year and year < death_age:
        sentences.append(f"Ważny będzie dla Ciebie wiek: {year}. Los odwróci wtedy kartę i czeka Cię wielka zmiana.")
    entries = [ENTRIES[line, k, v] for line in features for k, v in features[line].items()]
    for entry in sorted(entries, key=lambda e: e.get("death", False)):  # śmierć na końcu
        sentences.append(random.choice(entry["fortunes"]).format(death_age=death_age))
    sentences.append(random.choice(BASE["farewells"]))
    return "\n".join(sentences)
