import time
import numpy as np

import config
from csi_reader import load_csi_csv
from denoise import denoise_csi
from features import extract_features
from detectors import wykryj_obecnosc, wykryj_gwaltowny_ruch, wykryj_oddech
from plots_events import WykresNaZywo, rysuj_wariancje_i_progi, rysuj_widmo_oddechu

# 50 ms między próbkami = 20.0 Hz
CZESTOTLIWOSC_HZ = 20.0


def przetworz_okno_csi(macierz_csi):
    """
    Przepuszcza wycinek danych CSI przez oba tory:
    1. Tor ruchu/obecności (z filtrem górnoprzepustowym).
    2. Tor oddechu (bez filtra górnoprzepustowego, żeby nie wyciąć 0.1-0.6 Hz).
    """
    okno_war_probki = int(round(config.VARIANCE_WINDOW_SEC * CZESTOTLIWOSC_HZ))
    if okno_war_probki < 1:
        okno_war_probki = 1

    # 1. Tor ruchu (obecność, upadek, szarpanina)
    csi_ruch = denoise_csi(
        macierz_csi,
        window_size=config.HAMPEL_WINDOW,
        n_sigmas=config.HAMPEL_SIGMA,
        use_highpass=True,
    )
    cechy_ruch = extract_features(
        csi_ruch,
        n_components=config.PCA_COMPONENTS,
        var_window_len=okno_war_probki,
    )
    wariancja_1d = cechy_ruch["variance"]

    # 2. Tor oddechu (bez górnoprzepustowego)
    csi_oddech = denoise_csi(
        macierz_csi,
        window_size=config.HAMPEL_WINDOW,
        n_sigmas=config.HAMPEL_SIGMA,
        use_highpass=False,
    )
    cechy_oddech = extract_features(
        csi_oddech,
        n_components=config.PCA_COMPONENTS,
        var_window_len=okno_war_probki,
    )
    sygnal_oddechu_1d = cechy_oddech["primary_signal"]

    # 3. Detekcja zdarzeń
    obecnosc, ostatnia_war = wykryj_obecnosc(
        wariancja_1d,
        config.PRESENCE_VAR_THRESHOLD,
    )
    zdarzenie, _ = wykryj_gwaltowny_ruch(
        wariancja_1d,
        prog_skoku=config.SUDDEN_VAR_THRESHOLD,
        czestotliwosc_hz=CZESTOTLIWOSC_HZ,
        okno_sekundy=1.0,
        min_probek_skoku=5,
    )
    stan_oddechu, oddech_hz, oddechy_min = wykryj_oddech(
        sygnal_oddechu_1d,
        czestotliwosc_hz=CZESTOTLIWOSC_HZ,
        okno_sekundy=config.BREATH_WINDOW_SEC,
        pasmo_hz=config.BREATH_BAND_HZ,
    )

    return {
        "obecnosc": obecnosc,
        "wariancja_ostatnia": ostatnia_war,
        "zdarzenie": zdarzenie,
        "stan_oddechu": stan_oddechu,
        "oddech_hz": oddech_hz,
        "oddechy_min": oddechy_min,
        "wariancja_1d": wariancja_1d,
        "sygnal_oddechu_1d": sygnal_oddechu_1d,
    }


def sformatuj_opis_stanu(wynik):
    if wynik["obecnosc"]:
        tekst_ob = "KTOS JEST"
    else:
        tekst_ob = "PUSTO"

    return (
        f"{tekst_ob} | Ruch: {wynik['zdarzenie']} | "
        f"War: {wynik['wariancja_ostatnia']:.3f} | "
        f"Oddech: {wynik['stan_oddechu']} ({wynik['oddechy_min']:.1f}/min)"
    )


def uruchom_z_csv(sciezka_csv):
    """Tryb offline: wczytuje gotowy CSV, wypisuje stan i zapisuje wykresy PNG."""
    dane = load_csi_csv(sciezka_csv)
    csi = dane["csi"]

    if csi.size == 0:
        print("Plik CSV jest pusty:", sciezka_csv)
        return

    wynik = przetworz_okno_csi(csi)
    print(sformatuj_opis_stanu(wynik))

    rysuj_wariancje_i_progi(
        wynik["wariancja_1d"],
        prog_obecnosci=config.PRESENCE_VAR_THRESHOLD,
        prog_skoku=config.SUDDEN_VAR_THRESHOLD,
        sciezka_wyjsciowa=config.PLOTS_DIR / "wynik_wariancja.png",
        czestotliwosc_hz=CZESTOTLIWOSC_HZ,
    )
    rysuj_widmo_oddechu(
        wynik["sygnal_oddechu_1d"],
        sciezka_wyjsciowa=config.PLOTS_DIR / "wynik_oddech_fft.png",
        czestotliwosc_hz=CZESTOTLIWOSC_HZ,
        pasmo_hz=config.BREATH_BAND_HZ,
    )
    print("Zapisano wykresy w:", config.PLOTS_DIR)


def uruchom_na_zywo():
    """
    Tryb na żywo: czyta kolejne ramki z ESP32 RX, trzyma bufor (8 s = 160 próbek)
    i odświeża okno WykresNaZywo co 5 próbek.
    """
    import serial
    from csi_reader import read_csi_frame

    dlugosc_bufora = int(round(config.BREATH_WINDOW_SEC * CZESTOTLIWOSC_HZ))
    if dlugosc_bufora < 20:
        dlugosc_bufora = 20

    bufor_csi = []
    wykres = WykresNaZywo(
        prog_obecnosci=config.PRESENCE_VAR_THRESHOLD,
        prog_skoku=config.SUDDEN_VAR_THRESHOLD,
        czestotliwosc_hz=CZESTOTLIWOSC_HZ,
        pasmo_hz=config.BREATH_BAND_HZ,
    )

    port = serial.Serial(config.RX_SERIAL_PORT, config.RX_BAUD_RATE, timeout=1.0)
    licznik_ramek = 0

    try:
        print("Nasłuch na porcie:", config.RX_SERIAL_PORT)
        while wykres.czy_otwarte():
            ramka = read_csi_frame(port)
            if ramka is None:
                continue

            bufor_csi.append(ramka)
            if len(bufor_csi) > dlugosc_bufora:
                bufor_csi.pop(0)

            licznik_ramek += 1

            # Liczymy i odświeżamy wykres co 5 próbek (ok. 4 razy/s), gdy mamy min. 20 próbek
            if len(bufor_csi) >= 20 and licznik_ramek % 5 == 0:
                macierz = np.asarray(bufor_csi, dtype=np.float64)
                wynik = przetworz_okno_csi(macierz)
                opis = sformatuj_opis_stanu(wynik)
                print(opis)
                wykres.aktualizuj(
                    wynik["wariancja_1d"],
                    wynik["sygnal_oddechu_1d"],
                    opis_stanu=opis,
                )
    except KeyboardInterrupt:
        print("Zatrzymano ręcznie (Ctrl+C).")
    finally:
        port.close()
        wykres.zamknij()


if __name__ == "__main__":
    # Zmień na "na_zywo", gdy Osoba 1 dopisze read_csi_frame() i podepniesz ESP32
    TRYB = "csv"

    if TRYB == "csv":
        plik_testowy = config.DEFAULT_IDLE_CSV
        if plik_testowy.exists():
            uruchom_z_csv(plik_testowy)
        else:
            print("Brak pliku CSV:", plik_testowy)
    elif TRYB == "na_zywo":
        uruchom_na_zywo()
    else:
        print("Nieznany tryb:", TRYB)