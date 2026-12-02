from pathlib import Path
import numpy as np

try:
    import serial
except ImportError:
    serial = None


def _parsuj_tablice_iq(tekst_tablicy: str) -> np.ndarray | None:
    """
    Zamienia zawartość nawiasów [...] z ramki ESP32 CSI_DATA
    (pary [imag, real, imag, real, ...]) na wektor liczb zespolonych complex128.
    """
    oczyszczony = tekst_tablicy.replace(",", " ").strip()
    if not oczyszczony:
        return None

    liczby = []
    for token in oczyszczony.split():
        try:
            liczby.append(float(token))
        except ValueError:
            continue

    liczba_par = len(liczby) // 2
    if liczba_par == 0:
        return None

    wynik = np.empty((liczba_par,), dtype=np.complex128)
    for i in range(liczba_par):
        czesc_urojona = liczby[2 * i]
        czesc_rzeczywista = liczby[2 * i + 1]
        wynik[i] = complex(czesc_rzeczywista, czesc_urojona)

    return wynik


def parsuj_linie_csi(linia: str, docelowy_mac: str = "") -> np.ndarray | None:
    """
    Parsuje pojedynczą linię CSI:
      - format ESP32: CSI_DATA,...,[i0 q0 i1 q1 ...]
      - format prostego CSV z liczbami (rzeczywistymi lub zespolonymi)
    Zwraca tablicę 1D complex128 albo None, gdy linia nie zawiera poprawnych danych.
    """
    oczyszczona = linia.strip()
    if not oczyszczona:
        return None
    if oczyszczona.startswith("#"):
        return None

    if docelowy_mac:
        if docelowy_mac.lower() not in oczyszczona.lower():
            return None

    # Przypadek 1: linia z ESP32-CSI-Tool zawierająca tablicę w nawiasach [...]
    poczatek_nawiasu = oczyszczona.find("[")
    koniec_nawiasu = oczyszczona.rfind("]")
    if poczatek_nawiasu != -1 and koniec_nawiasu > poczatek_nawiasu:
        wnetrze = oczyszczona[poczatek_nawiasu + 1 : koniec_nawiasu]
        return _parsuj_tablice_iq(wnetrze)

    # Ucięta linia CSI_DATA bez pełnej pary [...] nie może wpadać do zwykłego CSV
    if "CSI_DATA" in oczyszczona:
        return None

    # Przypadek 2: zwykły wiersz CSV z liczbami
    pola = oczyszczona.split(",")

    wartosci = []
    for pole in pola:
        fragment = pole.strip()
        if not fragment:
            continue
        try:
            wartosci.append(complex(fragment))
        except ValueError:
            continue

    if len(wartosci) == 0:
        return None

    return np.asarray(wartosci, dtype=np.complex128)


def load_csi_csv(
    sciezka_csv: str | Path,
    docelowy_mac: str = "",
) -> dict[str, np.ndarray]:
    """
    Wczytuje plik CSV z danymi CSI i zwraca słownik {"csi": macierz_2d_complex}.
    Jeśli wiersze mają różne długości, przycina do wspólnej minimalnej liczby podnośnych.
    """
    sciezka = Path(sciezka_csv)
    if not sciezka.exists():
        return {"csi": np.empty((0, 0), dtype=np.complex128)}

    wiersze = []
    with sciezka.open("r", encoding="utf-8", errors="replace") as plik:
        for linia in plik:
            wektor = parsuj_linie_csi(linia, docelowy_mac=docelowy_mac)
            if wektor is not None and wektor.size > 0:
                wiersze.append(wektor)

    if len(wiersze) == 0:
        return {"csi": np.empty((0, 0), dtype=np.complex128)}

    min_dlugosc = len(wiersze[0])
    for wektor in wiersze:
        if len(wektor) < min_dlugosc:
            min_dlugosc = len(wektor)

    if min_dlugosc <= 0:
        return {"csi": np.empty((0, 0), dtype=np.complex128)}

    macierz = np.empty((len(wiersze), min_dlugosc), dtype=np.complex128)
    for indeks, wektor in enumerate(wiersze):
        macierz[indeks, :] = wektor[:min_dlugosc]

    return {"csi": macierz}


def otworz_port_szeregowy(
    port: str,
    baud_rate: int = 115200,
    timeout_s: float = 1.0,
):
    """Otwiera port szeregowy ESP32 bez wymuszania resetu przez DTR/RTS."""
    if serial is None:
        raise ImportError(
            "Brak biblioteki pyserial. Zainstaluj ją poleceniem: pip install pyserial"
        )
    polaczenie = serial.Serial()
    polaczenie.port = port
    polaczenie.baudrate = int(baud_rate)
    polaczenie.timeout = float(timeout_s)
    polaczenie.dtr = False
    polaczenie.rts = False
    polaczenie.open()
    return polaczenie


def read_csi_frame(
    port,
    docelowy_mac: str = "",
    sciezka_zapisu_raw: str | Path | None = None,
) -> np.ndarray | None:
    """
    Odczytuje jedną ramkę CSI_DATA z otwartego portu szeregowego.
    Opcjonalnie dopisuje poprawną ramkę do pliku CSV (sciezka_zapisu_raw).
    """
    if port is None:
        return None

    try:
        surowe_bajty = port.readline()
    except Exception as exc:
        print(f"[Błąd odczytu portu szeregowego]: {exc}")
        return None

    if not surowe_bajty:
        return None

    tekst = surowe_bajty.decode("utf-8", errors="ignore").strip()
    if "CSI_DATA" not in tekst:
        return None

    wektor_csi = parsuj_linie_csi(tekst, docelowy_mac=docelowy_mac)
    if wektor_csi is None or wektor_csi.size == 0:
        return None

    if sciezka_zapisu_raw is not None:
        try:
            sciezka = Path(sciezka_zapisu_raw)
            sciezka.parent.mkdir(parents=True, exist_ok=True)
            with sciezka.open("a", encoding="utf-8") as plik:
                plik.write(tekst + "\n")
        except Exception as exc:
            print(f"[Ostrzeżenie zapisu CSV]: {exc}")

    return wektor_csi
