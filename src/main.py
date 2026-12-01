from pathlib import Path
import numpy as np


def _parsuj_wiersz_csi(tekst_wiersza: str) -> np.ndarray | None:
    """
    Parsuje pojedynczy wiersz z danymi CSI (format CSV lub linia CSI_DATA z ESP32)
    do jednowymiarowej tablicy float64. Zwraca None, jeśli wiersz nie ma liczb.
    """
    oczyszczony = tekst_wiersza.strip()
    if not oczyszczony:
        return None

    if oczyszczony.startswith("#"):
        return None

    # Obsługa linii z prefiksem CSI_DATA,... z terminala szeregowego ESP32
    if "CSI_DATA" in oczyszczony:
        czesc_po_tagu = oczyszczony.split("CSI_DATA", 1)[1].lstrip(",")
        pola = czesc_po_tagu.split(",")
    else:
        pola = oczyszczony.split(",")

    wartosci = []
    for pole in pola:
        fragment = pole.strip()
        if not fragment:
            continue
        try:
            liczba = float(fragment)
            wartosci.append(liczba)
        except ValueError:
            continue

    if len(wartosci) == 0:
        return None

    return np.asarray(wartosci, dtype=np.float64)


def load_csi_csv(sciezka_csv: str | Path) -> dict[str, np.ndarray]:
    """
    Wczytuje macierz CSI z pliku CSV i zwraca słownik {"csi": macierz_2d}.
    Jeśli wiersze mają różną długość, przycina do wspólnej minimalnej liczby kolumn.
    """
    sciezka = Path(sciezka_csv)
    if not sciezka.exists():
        return {"csi": np.empty((0, 0), dtype=np.float64)}

    wiersze = []
    with sciezka.open("r", encoding="utf-8", errors="replace") as plik:
        for linia in plik:
            wektor = _parsuj_wiersz_csi(linia)
            if wektor is not None and wektor.size > 0:
                wiersze.append(wektor)

    if len(wiersze) == 0:
        return {"csi": np.empty((0, 0), dtype=np.float64)}

    min_dlugosc = len(wiersze[0])
    for wektor in wiersze:
        if len(wektor) < min_dlugosc:
            min_dlugosc = len(wektor)

    if min_dlugosc <= 0:
        return {"csi": np.empty((0, 0), dtype=np.float64)}

    macierz = np.empty((len(wiersze), min_dlugosc), dtype=np.float64)
    for indeks, wektor in enumerate(wiersze):
        macierz[indeks, :] = wektor[:min_dlugosc]

    return {"csi": macierz}


def read_csi_frame(port) -> np.ndarray | None:
    """
    Czyta jedną linię z otwartego portu szeregowego (pyserial) i zwraca wektor
    próbek CSI (np.ndarray float64) albo None, gdy brak poprawnej ramki.
    """
    if port is None:
        return None

    try:
        surowe_bajty = port.readline()
    except Exception:
        return None

    if not surowe_bajty:
        return None

    tekst = surowe_bajty.decode("utf-8", errors="ignore")
    if "CSI_DATA" not in tekst:
        return None

    return _parsuj_wiersz_csi(tekst)