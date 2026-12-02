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
    """Dopisuje nowy wpis do CSV wyłącznie przy zmianie złożonego stanu."""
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
    Pojedyncze ucięte ramki o innej liczbie podnośnych są pomijane.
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


def _oproznij_bufor_uart(
    port,
    bufor_ramek: deque[np.ndarray],
    docelowy_mac: str,
    sciezka_raw: Path | None,
    maks_ramek_na_obieg: int = 250,
) -> int:
    """
    Odczytuje wszystkie ramki aktualnie oczekujące w buforze UART,
    aby zapobiec narastaniu opóźnień czasowych.
    """
    dodane = 0
    for _ in range(maks_ramek_na_obieg):
        ramka = csi_reader.read_csi_frame(
            port=port,
            docelowy_mac=docelowy_mac,
            sciezka_zapisu_raw=sciezka_raw,
        )
        if ramka is not None and ramka.size > 0:
            bufor_ramek.append(ramka)
            dodane += 1

        try:
            oczekujace = int(port.in_waiting)
        except Exception:
            oczekujace = 0

        if oczekujace <= 0:
            break

    return dodane


def uruchom_na_zywo() -> None:
    """Uruchamia odbiór CSI z ESP32, analizę DSP/detektorów oraz okno na żywo."""
    czestotliwosc_hz = float(config.SAMPLE_RATE_HZ)
    if czestotliwosc_hz <= 0.0:
        czestotliwosc_hz = 20.0

    dlugosc_bufora = int(round(max(float(config.BREATH_WINDOW_SEC), 10.0) * czestotliwosc_hz))
    if dlugosc_bufora < 32:
        dlugosc_bufora = 32

    bufor_ramek: deque[np.ndarray] = deque(maxlen=dlugosc_bufora)

    if config.SAVE_RAW_CSV:
        sciezka_raw = config.RAW_CSV_PATH
    else:
        sciezka_raw = None

    timeout_odczytu = float(config.SERIAL_TIMEOUT_S)
    if timeout_odczytu > 0.25:
        timeout_odczytu = 0.25
    if timeout_odczytu <= 0.0:
        timeout_odczytu = 0.1

    print(
        f"Otwieram port {config.RX_SERIAL_PORT} ({config.RX_BAUD_RATE} baud), "
        f"TX_MAC='{config.TX_MAC}'..."
    )
    port = csi_reader.otworz_port_szeregowy(
        port=config.RX_SERIAL_PORT,
        baud_rate=config.RX_BAUD_RATE,
        timeout_s=timeout_odczytu,
    )

    # Czyszczenie starych danych z wejścia i odrzucenie potencjalnie uciętej pierwszej linii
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
    poprzedni_ruch = "spokoj"
    licznik_obecnosci = 0

    okno_szarpaniny_s = max(1.2, float(config.VARIANCE_WINDOW_SEC) * 1.5)
    min_probek_szarpaniny = max(6, int(round(0.65 * czestotliwosc_hz)))
    prog_amplitudy_oddechu = float(getattr(config, "BREATH_AMP_THRESHOLD", 0.15))
    prog_powtarzalnosci_oddechu = float(getattr(config, "BREATH_REPEAT_THRESHOLD", 0.25))

    print("Start! Zamknij okno wykresu lub naciśnij Ctrl+C, aby zakończyć.")

    try:
        while okno.czy_otwarte():
            dodane = _oproznij_bufor_uart(
                port=port,
                bufor_ramek=bufor_ramek,
                docelowy_mac=config.TX_MAC,
                sciezka_raw=sciezka_raw,
            )
            licznik_ramek += dodane

            teraz = time.time()

            # Odświeżanie co ~0.4 s zapewnia szybki czas reakcji bez zapychania CPU
            if (teraz - ostatnie_odswiezenie) >= 0.4:
                ostatnie_odswiezenie = teraz
                macierz_csi = _zbuduj_macierz_z_bufora(bufor_ramek)

                if macierz_csi.shape[0] >= 16:
                    odszumione = denoise.denoise_csi(macierz_csi, config)
                    cechy = features.extract_features(odszumione, config)

                    wariancja = cechy["variance"]
                    sygnal_oddechu = cechy["primary_signal"]

                    surowa_obecnosc, ost_war = detectors.wykryj_obecnosc(
                        wariancja,
                        config.PRESENCE_VAR_THRESHOLD,
                    )

                    # Krótka histereza obecności: szybkie wejście (2 odczyty), spokojne zejście (3)
                    if surowa_obecnosc:
                        if licznik_obecnosci < 2:
                            licznik_obecnosci += 1
                    else:
                        if licznik_obecnosci > -3:
                            licznik_obecnosci -= 1

                    if licznik_obecnosci > 0:
                        czy_obecny = True
                    else:
                        czy_obecny = False

                    stan_ruchu, _ = detectors.wykryj_gwaltowny_ruch(
                        wariancja,
                        config.SUDDEN_VAR_THRESHOLD,
                        czestotliwosc_hz=czestotliwosc_hz,
                        okno_sekundy=okno_szarpaniny_s,
                        min_probek_skoku=min_probek_szarpaniny,
                        poprzedni_stan=poprzedni_ruch,
                    )
                    poprzedni_ruch = stan_ruchu

                    if not czy_obecny:
                        stan_oddechu = "brak (pusto)"
                        bpm = 0.0
                    elif stan_ruchu == "szarpanina":
                        stan_oddechu = "ruch (wstrzymano)"
                        bpm = 0.0
                    else:
                        stan_oddechu, _, bpm = detectors.wykryj_oddech(
                            sygnal_oddechu,
                            czestotliwosc_hz=czestotliwosc_hz,
                            okno_sekundy=config.BREATH_WINDOW_SEC,
                            pasmo_hz=config.BREATH_BAND_HZ,
                            prog_amplitudy=prog_amplitudy_oddechu,
                            prog_powtarzalnosci=prog_powtarzalnosci_oddechu,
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
                        print(
                            f"[Ramki: {licznik_ramek} | Podnośne: {macierz_csi.shape[1]}] {opis}"
                        )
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