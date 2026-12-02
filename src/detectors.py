import numpy as np


def wykryj_obecnosc(wariancja_1d, prog):
    """
    Sprawdza, czy ktoś znajduje się w obszarze nasłuchu na podstawie
    ostatniej próbki wariancji kroczącej.
    Zwraca: (czy_ktos_jest: bool, ostatnia_wariancja: float).
    """
    tablica = np.asarray(wariancja_1d, dtype=np.float64).ravel()

    if tablica.size == 0:
        return False, 0.0

    ostatnia_wariancja = float(tablica[-1])
    prog_wartosc = float(prog)

    if ostatnia_wariancja >= prog_wartosc:
        return True, ostatnia_wariancja
    else:
        return False, ostatnia_wariancja


def _liczba_zmian_trendu(fragment_1d: np.ndarray, tolerancja: float) -> int:
    """
    Liczy istotne odwrócenia kierunku (górka/dołek) w oknie sygnału,
    co pomaga odróżnić oscylujący trend (szarpaninę) od pojedynczego skoku.
    """
    n = fragment_1d.size
    if n < 3:
        return 0

    zmiany_znaku = 0
    poprzedni_kierunek = 0  # -1 spadek, +1 wzrost, 0 brak istotnej zmiany

    for i in range(1, n):
        roznica = float(fragment_1d[i]) - float(fragment_1d[i - 1])
        if roznica > tolerancja:
            biezacy_kierunek = 1
        elif roznica < -tolerancja:
            biezacy_kierunek = -1
        else:
            biezacy_kierunek = 0

        if biezacy_kierunek != 0:
            if poprzedni_kierunek != 0 and biezacy_kierunek != poprzedni_kierunek:
                zmiany_znaku += 1
            poprzedni_kierunek = biezacy_kierunek

    return zmiany_znaku


def wykryj_gwaltowny_ruch(
    wariancja_1d,
    prog_skoku,
    czestotliwosc_hz=20.0,
    okno_sekundy=1.5,
    min_probek_skoku=6,
    poprzedni_stan="spokoj",
):
    """
    Klasyfikuje gwałtowny ruch na podstawie poziomu, powtarzalności i trendu:
      - brak_danych: pusta tablica
      - szarpanina: powtarzające się przekroczenia progu + oscylacyjny trend w oknie
      - upadek: wyraźny, pojedynczy impuls powyżej progu bez długotrwałej szarpaniny
        (bez fałszywego upadku na zejściu z zakończonej szarpaniny)
      - spokoj: brak przekroczenia progu gwałtownego ruchu
    Zwraca: (stan: str, ostatnia_wariancja: float).
    """
    tablica = np.asarray(wariancja_1d, dtype=np.float64).ravel()

    if tablica.size == 0:
        return "brak_danych", 0.0

    fs = float(czestotliwosc_hz)
    if fs <= 0.0:
        fs = 20.0

    prog = float(prog_skoku)
    ostatnia_wariancja = float(tablica[-1])

    dlugosc_okna = int(round(float(okno_sekundy) * fs))
    if dlugosc_okna < 3:
        dlugosc_okna = 3

    if tablica.size > dlugosc_okna:
        fragment = tablica[-dlugosc_okna:]
    else:
        fragment = tablica

    licznik_skokow = 0
    for wartosc in fragment:
        if float(wartosc) >= prog:
            licznik_skokow += 1

    prog_szarpaniny = int(min_probek_skoku)
    if prog_szarpaniny < 3:
        prog_szarpaniny = 3
    if prog_szarpaniny > dlugosc_okna:
        prog_szarpaniny = max(1, dlugosc_okna - 1)

    # Tolerancja trendu skalowana względem progu, aby nie reagować na mikrodrgania
    tolerancja_trendu = max(0.05 * prog, 1e-6)
    zmiany_trendu = _liczba_zmian_trendu(fragment, tolerancja_trendu)

    # Szarpanina: utrzymujący się wysoki poziom lub powtarzające się skoki ze zmiennym trendem
    if licznik_skokow >= prog_szarpaniny:
        return "szarpanina", ostatnia_wariancja

    if licznik_skokow >= 3 and zmiany_trendu >= 2:
        return "szarpanina", ostatnia_wariancja

    # Po zakończeniu szarpaniny, gdy bieżąca próbka już spadła poniżej progu,
    # nie zgłaszaj samego opadania jako upadku.
    if poprzedni_stan == "szarpanina" and ostatnia_wariancja < prog:
        return "spokoj", ostatnia_wariancja

    # Upadek: krótki, wyraźny skok (1-2 próbki powyżej progu w świeżej końcówce okna)
    n_ogona = min(4, fragment.size)
    ogon = fragment[-n_ogona:]
    skok_w_ogonie = False
    for wartosc in ogon:
        if float(wartosc) >= prog:
            skok_w_ogonie = True
            break

    if skok_w_ogonie and licznik_skokow >= 1 and licznik_skokow < prog_szarpaniny:
        return "upadek", ostatnia_wariancja

    return "spokoj", ostatnia_wariancja


def _wygladz_sygna_1d(fragment: np.ndarray, dlugosc_okna: int) -> np.ndarray:
    """Wygładza sygnał 1D średnią kroczącą o zadanej długości okna (tryb valid)."""
    okno = int(dlugosc_okna)
    if okno < 1:
        okno = 1
    if okno > fragment.size:
        okno = fragment.size

    if okno <= 1 or fragment.size <= 1:
        return fragment.copy()

    jadro = np.ones(okno, dtype=np.float64) / float(okno)
    return np.convolve(fragment, jadro, mode="valid")


def _najlepsza_autokorelacja_w_pasmie(
    sygnal_wycentrowany: np.ndarray,
    fs: float,
    f_min: float,
    f_max: float,
) -> tuple[float, int]:
    """
    Szuka najsilniejszego powtarzającego się okresu w zakresie odpowiadającym [f_min, f_max].
    Zwraca: (najlepsza_korelacja, najlepszy_lag).
    """
    n = sygnal_wycentrowany.size
    if n < 16:
        return -1.0, 0

    f_high = max(float(f_max), 0.05)
    f_low = max(float(f_min), 0.02)
    if f_low >= f_high:
        return -1.0, 0

    lag_min = max(1, int(round(fs / f_high)))
    lag_max = int(round(fs / f_low))
    maks_dozwolony_lag = int(n * 0.70)

    if lag_max > maks_dozwolony_lag:
        lag_max = maks_dozwolony_lag

    if lag_min >= lag_max or lag_max <= 0:
        return -1.0, 0

    najlepsza_korelacja = -1.0
    najlepszy_lag = 0

    for lag in range(lag_min, lag_max + 1):
        a = sygnal_wycentrowany[:-lag]
        b = sygnal_wycentrowany[lag:]
        if a.size == 0 or b.size == 0:
            continue

        energia_a = float(np.sum(a * a))
        energia_b = float(np.sum(b * b))
        mianownik = np.sqrt(energia_a * energia_b)
        if mianownik <= 1e-12:
            continue

        korelacja = float(np.sum(a * b)) / mianownik
        if korelacja > najlepsza_korelacja:
            najlepsza_korelacja = korelacja
            najlepszy_lag = lag

    return najlepsza_korelacja, najlepszy_lag


def wykryj_oddech(
    sygnal_1d,
    czestotliwosc_hz=20.0,
    okno_sekundy=10.0,
    pasmo_hz=(0.1, 0.6),
    prog_amplitudy=0.15,
    prog_powtarzalnosci=0.25,
):
    """
    Analizuje sygnał oddechowy pod kątem:
      1. wygładzenia szybkiego szumu,
      2. obecności piku widmowego (FFT) w pasmie oddechu (domyślnie 0.1-0.6 Hz),
      3. powtarzalności cyklu w czasie (unormowana autokorelacja).
    Zwraca: (stan: str, czestotliwosc_hz: float, oddechy_na_min: float).
    """
    tablica = np.asarray(sygnal_1d, dtype=np.float64).ravel()

    fs = float(czestotliwosc_hz)
    if fs <= 0.0:
        fs = 20.0

    min_wymaganych_probek = max(40, int(round(2.5 * fs)))
    if tablica.size < min_wymaganych_probek:
        return "za_malo_danych", 0.0, 0.0

    dlugosc_okna = int(round(float(okno_sekundy) * fs))
    if dlugosc_okna < min_wymaganych_probek:
        dlugosc_okna = min_wymaganych_probek

    if tablica.size > dlugosc_okna:
        fragment = tablica[-dlugosc_okna:]
    else:
        fragment = tablica

    okno_gladzace = max(3, int(round(0.6 * fs)))
    if okno_gladzace >= fragment.size:
        okno_gladzace = max(1, fragment.size // 2)

    wygladzony = _wygladz_sygna_1d(fragment, okno_gladzace)
    n = wygladzony.size
    if n < 24:
        return "za_malo_danych", 0.0, 0.0

    wycentrowany = wygladzony - np.mean(wygladzony)
    energia = float(np.sum(wycentrowany * wycentrowany))
    if energia <= 1e-12:
        return "brak_oddechu", 0.0, 0.0

    # 1. Ocena amplitudy widmowej w zadanym paśmie oddechu
    okno_hann = np.hanning(n)
    widmo = np.abs(np.fft.rfft(wycentrowany * okno_hann)) / (float(n) / 2.0)
    czestotliwosci = np.fft.rfftfreq(n, d=1.0 / fs)

    f_min = float(pasmo_hz[0])
    f_max = float(pasmo_hz[1])

    najlepsza_amp_fft = 0.0
    for i in range(czestotliwosci.size):
        f = float(czestotliwosci[i])
        if f >= f_min and f <= f_max:
            amp = float(widmo[i])
            if amp > najlepsza_amp_fft:
                najlepsza_amp_fft = amp

    if najlepsza_amp_fft < float(prog_amplitudy):
        return "brak_oddechu", 0.0, 0.0

    # 2. Ocena powtarzalności cyklu przez autokorelację
    korelacja, najlepszy_lag = _najlepsza_autokorelacja_w_pasmie(
        sygnal_wycentrowany=wycentrowany,
        fs=fs,
        f_min=f_min,
        f_max=f_max,
    )

    if najlepszy_lag <= 0 or korelacja < float(prog_powtarzalnosci):
        return "brak_oddechu", 0.0, 0.0

    czestotliwosc_oddechu = fs / float(najlepszy_lag)
    oddechy_na_min = czestotliwosc_oddechu * 60.0

    return "oddech_ok", czestotliwosc_oddechu, oddechy_na_min


if __name__ == "__main__":
    prog_obecnosci = 10.0
    prog_skoku = 15.0

    test_pusto = np.array([1.2, 1.5, 1.1, 1.4, 1.3])
    test_upadek = np.array([2.0, 2.5, 3.0, 18.5, 4.0])
    test_szarpanina = np.array([
        2.0, 17.5, 6.0, 18.2, 5.5, 19.0, 7.0, 18.0, 6.5, 17.8, 8.0, 18.5,
    ])
    test_po_szarpaninie = np.array([
        18.0, 17.5, 18.2, 17.0, 16.5, 11.0, 6.0, 3.0,
    ])

    print("Obecność (pusto):", wykryj_obecnosc(test_pusto, prog_obecnosci))
    print("Ruch (spokoj):", wykryj_gwaltowny_ruch(test_pusto, prog_skoku))
    print("Ruch (upadek):", wykryj_gwaltowny_ruch(test_upadek, prog_skoku))
    print(
        "Ruch (szarpanina):",
        wykryj_gwaltowny_ruch(test_szarpanina, prog_skoku, min_probek_skoku=6),
    )
    print(
        "Ruch (po szarpaninie):",
        wykryj_gwaltowny_ruch(
            test_po_szarpaninie,
            prog_skoku,
            min_probek_skoku=6,
            poprzedni_stan="szarpanina",
        ),
    )

    czas = np.arange(0.0, 10.0, 0.05)
    test_oddech = 1.5 * np.sin(2.0 * np.pi * 0.25 * czas)
    test_szum = np.random.default_rng(42).normal(0.0, 0.4, size=czas.shape)

    print("Oddech (0.25 Hz -> ~15/min):", wykryj_oddech(test_oddech))
    print("Oddech (losowy szum):", wykryj_oddech(test_szum))