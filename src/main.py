from collections import deque
import csv
from datetime import datetime
from pathlib import Path
import time
import numpy as np

from src import config
from src import csi_reader
from src import denoise
from src import detectors
from src import features
from src import plots_events

EVENTS_CSV_PATH = Path("events.csv")


def zapisz_zdarzenie_csv(
    czy_obecny: bool,
    stan_ruchu: str,
    stan_oddechu: str,
    bpm: float,
    ost_war: float,
    poprzedni_stan: str,
    sciezka_csv: Path = EVENTS_CSV_PATH,
) -> str:
    aktualny_stan = f"{czy_obecny}|{stan_ruchu}|{stan_oddechu}"
    if aktualny_stan == poprzedni_stan:
        return poprzedni_stan

    nowy_plik = not sciezka_csv.exists()
    sciezka_csv.parent.mkdir(parents=True, exist_ok=True)

    with sciezka_csv.open("a", newline="", encoding="utf-8") as plik:
        writer = csv.writer(plik)
        if nowy_plik:
            writer.writerow([
                "timestamp",
                "obecny",
                "ruch",
                "oddech",
                "bpm",
                "wariancja",
            ])
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            int(czy_obecny),
            stan_ruchu,
            stan_oddechu,
            round(float(bpm), 2),
            round(float(ost_war), 4),
        ])

    print(f"[CSV] Nowy stan: {aktualny_stan} (var={ost_war:.3f}, bpm={bpm:.1f})")
    return aktualny_stan


def _zbuduj_macierz_z_bufora(bufor: deque[np.ndarray]) -> np.ndarray:
    """
    Wybiera najczęstszą długość ramek w buforze i składa z nich macierz 2D complex128.
    Pojedyncze ucięte ramki z UART są automatycznie pomijane.
    """
    lista_ramek = list(bufor)
    if len(lista_ramek) == 0:
        return np.empty((0, 0), dtype=np.complex128)

    licznik_dlugosci: dict[int, int] = {}
    for ramka in lista_ramek:
        dlugosc = int(ramka.size)
        if dlugosc <= 0:
            continue
        if dlugosc in licznik_dlugosci:
            licznik_dlugosci[dlugosc] += 1
        else:
            licznik_dlugosci[dlugosc] = 1

    if len(licznik_dlugosci) == 0:
        return np.empty((0, 0), dtype=np.complex128)

    najczestsza_dlugosc = 0
    maks_wystapien = 0
    for dlugosc, liczba in licznik_dlugosci.items():
        if liczba > maks_wystapien:
            maks_wystapien = liczba
            najczestsza_dlugosc = dlugosc
        elif liczba == maks_wystapien and dlugosc > najczestsza_dlugosc:
            najczestsza_dlugosc = dlugosc

    pasujace_ramki: list[np.ndarray] = []
    for ramka in lista_ramek:
        if int(ramka.size) == najczestsza_dlugosc:
            pasujace_ramki.append(ramka)

    macierz = np.empty((len(pasujace_ramki), najczestsza_dlugosc), dtype=np.complex128)
    for indeks, ramka in enumerate(pasujace_ramki):
        macierz[indeks, :] = ramka

    return macierz


def uruchom_na_zywo() -> None:
    """Uruchamia odbiór CSI z ESP32 oraz okno wykresu na żywo."""
    czestotliwosc_hz = float(config.SAMPLE_RATE_HZ)
    dlugosc_bufora = int(round(max(float(config.BREATH_WINDOW_SEC), 10.0) * czestotliwosc_hz))
    if dlugosc_bufora < 32:
        dlugosc_bufora = 32

    bufor_ramek: deque[np.ndarray] = deque(maxlen=dlugosc_bufora)

    if config.SAVE_RAW_CSV:
        sciezka_raw = config.RAW_CSV_PATH
    else:
        sciezka_raw = None

    timeout_odczytu = float(config.SERIAL_TIMEOUT_S)
    if timeout_odczytu > 1.0:
        timeout_odczytu = 1.0

    print(f"Otwieram port {config.RX_SERIAL_PORT} ({config.RX_BAUD_RATE} baud), TX_MAC='{config.TX_MAC}'...")
    port = csi_reader.otworz_port_szeregowy(
        port=config.RX_SERIAL_PORT,
        baud_rate=config.RX_BAUD_RATE,
        timeout_s=timeout_odczytu,
    )

    # Czyszczenie śmieci z bufora UART i pominięcie pierwszej potencjalnie uciętej linii
    try:
        port.reset_input_buffer()
        port.readline()
    except Exception:
        pass

    okno = plots_events.WykresNaZywo(
        prog_obecnosci=config.PRESENCE_VAR_THRESHOLD,
        prog_skoku=config.SUDDEN_VAR_THRESHOLD,
        czestotliwosc_hz=czestotliwosc_hz,
        pasmo_hz=config.BREATH_BAND_HZ,
    )
    okno.aktualizuj([], [], opis_stanu="Czekam na ramki CSI_DATA z ESP32...")

    ostatnie_odswiezenie = 0.0
    ostatni_wydruk = 0.0
    licznik_ramek = 0
    poprzedni_stan = ""

    print("Start! Zamknij okno wykresu lub naciśnij Ctrl+C, aby zakończyć.")

    try:
        while okno.czy_otwarte():
            ramka = csi_reader.read_csi_frame(
                port=port,
                docelowy_mac=config.TX_MAC,
                sciezka_zapisu_raw=sciezka_raw,
            )

            teraz = time.time()

            if ramka is not None and ramka.size > 0:
                bufor_ramek.append(ramka)
                licznik_ramek += 1

            # Odświeżanie okna co ~0.25 s, żeby wykres nie zacinał odbioru
            if (teraz - ostatnie_odswiezenie) >= 0.25:
                ostatnie_odswiezenie = teraz
                macierz_csi = _zbuduj_macierz_z_bufora(bufor_ramek)

                if macierz_csi.shape[0] >= 16:
                    odszumione = denoise.denoise_csi(macierz_csi, config)
                    cechy = features.extract_features(odszumione, config)

                    wariancja = cechy["variance"]
                    sygnal_oddechu = cechy["primary_signal"]

                    czy_obecny, ost_war = detectors.wykryj_obecnosc(
                        wariancja,
                        config.PRESENCE_VAR_THRESHOLD,
                    )
                    stan_ruchu, _ = detectors.wykryj_gwaltowny_ruch(
                        wariancja,
                        config.SUDDEN_VAR_THRESHOLD,
                        czestotliwosc_hz=czestotliwosc_hz,
                        okno_sekundy=config.VARIANCE_WINDOW_SEC,
                    )

                    if not czy_obecny:
                        stan_oddechu = "brak (pusto)"
                        bpm = 0.0
                    elif stan_ruchu != "spokoj":
                        stan_oddechu = "ruch (wstrzymano)"
                        bpm = 0.0
                    else:
                        stan_oddechu, _, bpm = detectors.wykryj_oddech(
                            sygnal_oddechu,
                            czestotliwosc_hz=czestotliwosc_hz,
                            okno_sekundy=config.BREATH_WINDOW_SEC,
                            pasmo_hz=config.BREATH_BAND_HZ,
                            prog_amplitudy=0.5,
                        )

                    poprzedni_stan = zapisz_zdarzenie_csv(
                        czy_obecny=czy_obecny,
                        stan_ruchu=stan_ruchu,
                        stan_oddechu=stan_oddechu,
                        bpm=bpm,
                        ost_war=ost_war,
                        poprzedni_stan=poprzedni_stan,
                    )

                    if czy_obecny:
                        tekst_obecnosci = "OBECNY"
                    else:
                        tekst_obecnosci = "PUSTO"

                    opis = (
                        f"Stan: {tekst_obecnosci} | Ruch: {stan_ruchu} | "
                        f"Oddech: {stan_oddechu} ({bpm:.1f} /min) | War: {ost_war:.3f}"
                    )
                    okno.aktualizuj(wariancja, sygnal_oddechu, opis_stanu=opis)

                    if (teraz - ostatni_wydruk) >= float(config.PRINT_INTERVAL_S):
                        ostatni_wydruk = teraz
                        print(f"[Ramki: {licznik_ramek} | Podnośne: {macierz_csi.shape[1]}] {opis}")
                else:
                    liczba_spojnych = int(macierz_csi.shape[0])
                    okno.aktualizuj(
                        [],
                        [],
                        opis_stanu=f"Zbieram bufor startowy: {liczba_spojnych}/16 ramek...",
                    )
                    if (teraz - ostatni_wydruk) >= float(config.PRINT_INTERVAL_S):
                        ostatni_wydruk = teraz
                        print(
                            f"[Oczekiwanie] Spójne ramki: {liczba_spojnych}/16 | "
                            f"Odebrano łącznie: {licznik_ramek}"
                        )
    except KeyboardInterrupt:
        print("\nZatrzymano przez użytkownika.")
    finally:
        okno.zamknij()
        port.close()
        print("Port zamknięty.")


if __name__ == "__main__":
    uruchom_na_zywo()
