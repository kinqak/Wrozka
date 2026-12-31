# Wróżka: automatyczna detekcja głównych linii dłoni

Projekt zrealizowany w ramach przedmiotu „Sieci neuronowe i uczenie głębokie”.

System wyznacza na zdjęciu dłoni przebieg czterech głównych linii (serca, głowy, życia i losu),
odczytuje ich cechy geometryczne i na tej podstawie generuje wróżbę zgodną z zasadami chiromancji.
Część dotycząca wróżenia ma charakter wyłącznie rozrywkowy.

- **Aplikacja:** [Wróżka w przeglądarce](https://wrozka-lzn5jwypeu6qhsxxfz9um2.streamlit.app)
- **Raport:** [raport.ipynb](raport.ipynb)

![Linie wyznaczone przez sieć U-Net na zdjęciach testowych](results/comparison/examples_unet.jpg)

*Predykcje sieci U-Net na zdjęciach testowych. Białe punkty oznaczają linie referencyjne.*

## Wyniki

Porównano detekcję punktów kluczowych (YOLOv8-pose), segmentację (własna implementacja sieci U-Net)
oraz klasyczną metodę przetwarzania obrazu. Zbiór testowy liczy 429 zdjęć.

| Model | F1 | Linie wykryte poprawnie |
|---|---|---|
| U-Net (średnia z 3 treningów) | **90,1%** | 96,4% |
| YOLOv8-pose, 30 epok (średnia z 3 treningów) | 86,2% | 96,2% |
| YOLOv8-pose, 60 epok (użyty w aplikacji) | 86,4% | 96,0% |
| Metoda klasyczna | 49,3% | – |

Łącznie wytrenowano 18 modeli. Definicje miar, pozostałe eksperymenty i analizę błędów zawiera raport.

## Uruchomienie

Wymagany jest Python 3.11.

**macOS i Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m streamlit run app.py
```

**Windows** (wiersz poleceń `cmd`)

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
python -m streamlit run app.py
```

Wersja działająca w terminalu (wiek i dzień urodzenia są opcjonalne):

```bash
python main.py zdjecie.jpg --age 24 --day 5
```

Obsługiwane formaty zdjęć: JPG, PNG i HEIC.

## Struktura projektu

| Plik | Opis |
|---|---|
| `app.py`, `main.py` | aplikacja internetowa i wersja terminalowa |
| `src/prepare_data.py` | korekta adnotacji i podział danych |
| `src/train_yolo.py`, `src/unet.py` | trening modeli YOLOv8-pose i U-Net |
| `src/classic.py` | klasyczna metoda przetwarzania obrazu |
| `src/experiments.py`, `src/evaluate.py` | eksperymenty, ocena modeli i wykresy |
| `src/features.py` | ekstrakcja cech linii |
| `src/common.py` | funkcje wspólne |
| `fortunes/` | baza opisów i generowanie wróżby |
| `results/` | wyniki wszystkich eksperymentów i wagi 8 modeli (wagi pozostałych pominięto ze względu na rozmiar) |

## Odtworzenie treningu

Dane nie są częścią repozytorium ze względu na rozmiar. W folderze `data` należy umieścić:

- zbiór *Palm lines recognition* w formacie YOLOv8, rozpakowany do `data/Palm lines recognition`,
- plik `HandInfo.csv` ze zbioru 11k Hands.

Następnie należy przygotować dane:

```bash
python src/prepare_data.py
```

Zakończone treningi są pomijane, dlatego przed ponownym uczeniem trzeba usunąć z podfolderów `results`
pliki `done.txt` i foldery `weights`. Wszystkie eksperymenty uruchamia polecenie:

```bash
python src/experiments.py
```

## Źródła

- Zdjęcia: [Palm lines recognition](https://universe.roboflow.com/dstu-dfliv/palm-lines-recognition), DSTU, licencja CC BY 4.0
- Identyfikatory osób: [11k Hands](https://sites.google.com/view/11khands), M. Afifi
- Znaczenia linii: Cheiro, [*Palmistry for All*](https://www.gutenberg.org/ebooks/20480), 1916
- Model YOLOv8: [Ultralytics](https://github.com/ultralytics/ultralytics), licencja AGPL-3.0
