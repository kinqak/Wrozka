# Wróżka: rozpoznawanie linii dłoni sieciami neuronowymi

Projekt na przedmiot „Sieci neuronowe i uczenie głębokie”. Sieć znajduje na zdjęciu dłoni
4 linie (serca, głowy, życia i losu), program zamienia je na cechy, a z cech układa wróżbę.
To zabawa: chiromancja nie jest nauką.

**Raport: [raport.ipynb](raport.ipynb)**

## Uruchomienie

Potrzebny jest Python 3.11.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m streamlit run app.py
```

Wersja w terminalu: `python main.py zdjecie.jpg --age 24 --day 5`

## Pliki

| Plik | Co robi |
|---|---|
| `app.py`, `main.py` | wróżka na stronie i w terminalu |
| `src/prepare_data.py` | poprawia etykiety i dzieli zdjęcia na zbiory |
| `src/train_yolo.py`, `src/unet.py` | trening sieci YOLO i U-Net |
| `src/classic.py` | metoda bez sieci, do porównania |
| `src/experiments.py`, `src/evaluate.py` | eksperymenty, tabela wyników i wykresy |
| `src/features.py` | zamienia linie na cechy |
| `fortunes/` | baza wróżb i układanie tekstu |

## Trening od początku

Zdjęć nie ma w repozytorium. Trzeba pobrać do folderu `data`:

- zbiór „Palm lines recognition” w formacie YOLOv8 (rozpakowany do `data/Palm lines recognition`),
- plik `HandInfo.csv` ze zbioru 11k Hands.

Potem uruchomić `python src/prepare_data.py`, usunąć pliki `done.txt` i foldery `weights` z `results`
i uruchomić `python src/experiments.py`.

## Źródła

- Zdjęcia: [Palm lines recognition](https://universe.roboflow.com/dstu-dfliv/palm-lines-recognition), DSTU, licencja CC BY 4.0
- Podział na osoby: [11k Hands](https://sites.google.com/view/11khands), M. Afifi
- Znaczenia linii: Cheiro, [Palmistry for All](https://www.gutenberg.org/ebooks/20480), 1916
- Sieć YOLOv8: [Ultralytics](https://github.com/ultralytics/ultralytics), licencja AGPL-3.0
