from pathlib import Path
import time
import numpy as np
import serial

import config


def _pobierz_port_szeregowy() -> str:
    """Zwraca nazwę portu szeregowego z config (z bezpiecznym fallbackiem)."""
    wartosc = getattr(config, "PORT", None)
    if wartosc is not None and str(wartosc).strip():
        return str(wartosc).strip()

    wartosc_rx = getattr(config, "RX_SERIAL_PORT", None)
    if wartosc_rx is not None and str(wartosc_rx).strip():
        return str(wartosc_rx).strip()

    return "COM6"


def _pobierz_baudrate() -> int:
    """Zwraca prędkość transmisji UART z config (z bezpiecznym fallbackiem)."""
    wartosc = getattr(config, "BAUD", None)
    if wartosc is not None:
        return int(wartosc)

    wartosc_rx = getattr(config, "RX_BAUD_RATE", None)
    if wartosc_rx is not None:
        return int(wartosc_rx)

    return 115200


def _pobierz_aktywne_podnosne() -> list[int] | None:
    """Zwraca listę indeksów aktywnych podnośnych lub None (wszystkie)."""
    wartosc = getattr(config, "ACTIVE_SUBCARRIERS", None)
    if wartosc is None:
        return None

    indeksy = []
    for element in wartosc:
        indeksy.append(int(element))
    return indeksy


def _przygotuj_plik_csv(sciezka_csv: str | Path):
    """Tworzy katalog docelowy, otwiera plik CSV i dopisuje nagłówek, jeśli plik jest nowy."""
    sciezka = Path(sciezka_csv)
    sciezka.parent.mkdir(parents=True, exist_ok=True)
    plik_istnial = sciezka.exists() and sciezka.stat().st_size > 0
    uchwyt = sciezka.open("a", encoding="utf-8", newline="")
    if not plik_istnial:
        uchwyt.write("timestamp_s,raw_csi\n")
        uchwyt.flush()
    return uchwyt


def parsuj_ramke_csi(linia_tekstu: str) -> np.ndarray | None:
    """
    Parsuje pojedynczą linię z portu szeregowego (np. zawierającą CSI_DATA)
    do jednowymiarowej tablicy wartości liczbowych float64.
    """
    oczyszczona = linia_tekstu.strip()
    if not oczyszczona:
        return None

    if "CSI_DATA" in oczyszczona:
        czesc_danych = oczyszczona.split("CSI_DATA", 1)[1].lstrip(",")
        pola = czesc_danych.split(",")
    else:
        pola = oczyszczona.split(",")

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


def filtruj_podnosne(
    probki_csi: np.ndarray,
    aktywne_podnosne: list[int] | None,
) -> np.ndarray:
    """Wybiera wskazane indeksy podnośnych, jeśli zdefiniowano ich listę."""
    wektor = np.asarray(probki_csi, dtype=np.float64).ravel()
    if wektor.size == 0:
        return wektor

    if aktywne_podnosne is None or len(aktywne_podnosne) == 0:
        return wektor

    wybrane = []
    for indeks in aktywne_podnosne:
        if 0 <= indeks < wektor.size:
            wybrane.append(wektor[indeks])

    if len(wybrane) == 0:
        return wektor

    return np.asarray(wybrane, dtype=np.float64)


def odbieraj_ramki_csi(
    sciezka_zapisu_csv: str | Path | None = None,
    max_ramek: int | None = None,
) -> list[np.ndarray]:
    """
    Czyta ramki CSI z portu szeregowego ESP32 RX, opcjonalnie dopisuje je do CSV
    i zwraca listę odebranych wektorów próbek.
    """
    port_nazwa = _pobierz_port_szeregowy()
    baudrate = _pobierz_baudrate()
    aktywne_podnosne = _pobierz_aktywne_podnosne()

    plik_csv = None
    if sciezka_zapisu_csv is not None:
        plik_csv = _przygotuj_plik_csv(sciezka_zapisu_csv)

    odebrane_ramki: list[np.ndarray] = []
    czas_startu = time.monotonic()

    print(f"Otwieranie portu {port_nazwa} ({baudrate} baud)...")
    port = serial.Serial(port_nazwa, baudrate, timeout=1.0)

    try:
        while True:
            if max_ramek is not None and len(odebrane_ramki) >= int(max_ramek):
                break

            try:
                surowe_bajty = port.readline()
            except serial.SerialException as blad_portu:
                print(f"Błąd odczytu z portu szeregowego: {blad_portu}")
                break

            if not surowe_bajty:
                continue

            linia = surowe_bajty.decode("utf-8", errors="ignore")
            ramka = parsuj_ramke_csi(linia)
            if ramka is None:
                continue

            ramka_filtrowana = filtruj_podnosne(ramka, aktywne_podnosne)
            odebrane_ramki.append(ramka_filtrowana)

            if plik_csv is not None:
                znacznik_czasu = time.monotonic() - czas_startu
                tekst_probek = ";".join(str(float(x)) for x in ramka_filtrowana)
                plik_csv.write(f"{znacznik_czasu:.4f},{tekst_probek}\n")
                plik_csv.flush()

    except KeyboardInterrupt:
        print("Zatrzymano odbiór ramek (Ctrl+C).")
    finally:
        if plik_csv is not None:
            plik_csv.flush()
            plik_csv.close()
        if port.is_open:
            port.close()
        print("Port szeregowy zamknięty.")

    return odebrane_ramki


if __name__ == "__main__":
    domyslny_zapis = getattr(config, "DEFAULT_IDLE_CSV", Path("data/default/idle.csv"))
    odbieraj_ramki_csi(sciezka_zapisu_csv=domyslny_zapis)