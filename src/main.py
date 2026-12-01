from collections import deque
import time
import numpy as np

from src import config
from src import csi_reader
from src import denoise
from src import detectors
from src import features
from src import plots_events


def uruchom_na_zywo() -> None:
    """Uruchamia odbiór CSI z ESP32 oraz okno wykresu na żywo."""
    czestotliwosc_hz = float(config.SAMPLE_RATE_HZ)
    dlugosc_bufora = int(round(max(float(config.BREATH_WINDOW_SEC), 10.0) * czestotliwosc_hz))
    if dlugosc_bufora < 32:
        dlugosc_bufora = 32

    bufor_ramek: deque[np.ndarray] = deque(maxlen=dlugosc_bufora)
    oczekiwana_dlugosc = 0

    if config.SAVE_RAW_CSV:
        sciezka_raw = config.RAW_CSV_PATH
    else:
        sciezka_raw = None

    print(f"Otwieram port {config.RX_SERIAL_PORT} ({config.RX_BAUD_RATE} baud)...")
    port = csi_reader.otworz_port_szeregowy(
        port=config.RX_SERIAL_PORT,
        baud_rate=config.RX_BAUD_RATE,
        timeout_s=config.SERIAL_TIMEOUT_S,
    )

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
                if oczekiwana_dlugosc == 0:
                    oczekiwana_dlugosc = int(ramka.size)

                if int(ramka.size) == oczekiwana_dlugosc:
                    bufor_ramek.append(ramka)
                    licznik_ramek += 1

            # Odświeżanie okna co ~0.25 s, żeby wykres nie zacinał odbioru
            if (teraz - ostatnie_odswiezenie) >= 0.25:
                ostatnie_odswiezenie = teraz

                if len(bufor_ramek) >= 16:
                    macierz_csi = np.asarray(list(bufor_ramek), dtype=np.complex128)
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
                        print(f"[Ramki: {licznik_ramek}] {opis}")
                else:
                    okno.aktualizuj(
                        [],
                        [],
                        opis_stanu=f"Zbieram bufor startowy: {len(bufor_ramek)}/16 ramek...",
                    )
    except KeyboardInterrupt:
        print("\nZatrzymano przez użytkownika.")
    finally:
        okno.zamknij()
        port.close()
        print("Port zamknięty.")


if __name__ == "__main__":
    uruchom_na_zywo()