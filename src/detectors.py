import numpy as np


def wykryj_obecnosc(wariancja_1d, prog):
    """
    Sprawdza, czy ktoś jest w pomieszczeniu na podstawie ostatniej wariancji.
    Zwraca: (czy_ktos_jest: bool, ostatnia_wariancja: float).
    """
    tablica = np.asarray(wariancja_1d, dtype=np.float64)

    if tablica.size == 0:
        return False, 0.0

    ostatnia_wariancja = float(tablica[-1])

    if ostatnia_wariancja >= float(prog):
        return True, ostatnia_wariancja
    else:
        return False, ostatnia_wariancja


def wykryj_gwaltowny_ruch(
    wariancja_1d,
    prog_skoku,
    czestotliwosc_hz=20.0,
    okno_sekundy=1.0,
    min_probek_skoku=5,
):
    """
    Rozpoznaje stan: brak_danych, spokoj, upadek lub szarpanina.
    Zwraca: (stan: str, ostatnia_wariancja: float).
    """
    tablica = np.asarray(wariancja_1d, dtype=np.float64)

    if tablica.size == 0:
        return "brak_danych", 0.0

    ostatnia_wariancja = float(tablica[-1])

    dlugosc_okna = int(round(okno_sekundy * czestotliwosc_hz))
    if dlugosc_okna < 1:
        dlugosc_okna = 1

    fragment = tablica[-dlugosc_okna:]

    licznik_skokow = 0
    for wartosc in fragment:
        if float(wartosc) >= float(prog_skoku):
            licznik_skokow += 1

    if licznik_skokow >= min_probek_skoku:
        return "szarpanina", ostatnia_wariancja
    elif ostatnia_wariancja >= float(prog_skoku):
        return "upadek", ostatnia_wariancja
    else:
        return "spokoj", ostatnia_wariancja


def wykryj_oddech(
    sygnal_1d,
    czestotliwosc_hz=20.0,
    okno_sekundy=8.0,
    pasmo_hz=(0.1, 0.6),
    prog_amplitudy=0.05,
):
    """
    Szuka częstotliwości oddechu w paśmie 0.1-0.6 Hz za pomocą FFT.
    Zwraca: (stan: str, czestotliwosc_hz: float, oddechy_na_min: float).
    """
    tablica = np.asarray(sygnal_1d, dtype=np.float64)

    dlugosc_okna = int(round(okno_sekundy * czestotliwosc_hz))
    if tablica.size < 16:
        return "za_malo_danych", 0.0, 0.0

    if tablica.size > dlugosc_okna:
        fragment = tablica[-dlugosc_okna:]
    else:
        fragment = tablica

    n = fragment.size
    wycentrowany = fragment - np.mean(fragment)
    okno = np.hanning(n)

    widmo = np.abs(np.fft.rfft(wycentrowany * okno)) / (n / 2.0)
    czestotliwosci = np.fft.rfftfreq(n, d=1.0 / czestotliwosc_hz)

    najlepsza_czestotliwosc = 0.0
    najlepsza_amplituda = 0.0

    for i in range(czestotliwosci.size):
        f = float(czestotliwosci[i])
        if f >= pasmo_hz[0] and f <= pasmo_hz[1]:
            amp = float(widmo[i])
            if amp > najlepsza_amplituda:
                najlepsza_amplituda = amp
                najlepsza_czestotliwosc = f

    if najlepsza_amplituda < float(prog_amplitudy):
        return "brak_oddechu", 0.0, 0.0

    oddechy_na_min = najlepsza_czestotliwosc * 60.0
    return "oddech_ok", najlepsza_czestotliwosc, oddechy_na_min


if __name__ == "__main__":
    prog_obecnosci = 0.5
    prog_skoku = 5.0

    test_pusto = np.array([0.05, 0.08, 0.04, 0.06])
    test_upadek = np.array([0.1, 0.2, 0.3, 0.2, 6.8])
    test_szarpanina = np.array([0.2, 6.1, 5.5, 7.2, 5.9, 6.4, 5.1])

    print("Obecnosc (pusto):", wykryj_obecnosc(test_pusto, prog_obecnosci))
    print("Zdarzenie (spokoj):", wykryj_gwaltowny_ruch(test_pusto, prog_skoku))
    print("Zdarzenie (upadek):", wykryj_gwaltowny_ruch(test_upadek, prog_skoku))
    print("Zdarzenie (szarpanina):", wykryj_gwaltowny_ruch(test_szarpanina, prog_skoku))

    # Test oddechu: 8 sekund przy 20 Hz (160 próbek), sinusoida 0.25 Hz = 15 oddechów/min
    czas = np.arange(0, 8.0, 0.05)
    test_oddech = np.sin(2.0 * np.pi * 0.25 * czas)
    test_bezdech = np.zeros_like(czas)

    print("Oddech (0.25 Hz):", wykryj_oddech(test_oddech))
    print("Oddech (brak):", wykryj_oddech(test_bezdech))