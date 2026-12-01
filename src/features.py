from typing import Optional
import numpy as np


def select_subcarriers(
    signal_2d: np.ndarray,
    amplitude_2d: Optional[np.ndarray] = None,
    min_keep: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Wybiera najbardziej informatywne podnośne (kolumny w axis=1) na podstawie
    zmienności (odchylenia standardowego) po czasie, z opcjonalnym ważeniem
    stabilnością/energią amplitudy.
    Zwraca:
      - wybrany_sygnal: tablica 2D [liczba_pakietow, liczba_wybranych]
      - wybrane_indeksy: tablica 1D int64 z indeksami wybranych podnośnych
    """
    tablica_sygnalu = np.asarray(signal_2d, dtype=np.float64)
    if tablica_sygnalu.ndim != 2:
        raise ValueError(
            f"Oczekiwano tablicy 2D [liczba_pakietow, liczba_podnosnych], otrzymano {tablica_sygnalu.ndim}D"
        )

    liczba_pakietow = tablica_sygnalu.shape[0]
    liczba_podnosnych = tablica_sygnalu.shape[1]

    if liczba_podnosnych == 0:
        pusty_sygnal = np.empty((liczba_pakietow, 0), dtype=np.float64)
        puste_indeksy = np.empty((0,), dtype=np.int64)
        return pusty_sygnal, puste_indeksy

    liczba_do_zachowania = int(min_keep)
    if liczba_do_zachowania < 1:
        liczba_do_zachowania = 1
    if liczba_do_zachowania > liczba_podnosnych:
        liczba_do_zachowania = liczba_podnosnych

    if liczba_pakietow <= 1:
        indeksy_poczatkowe = np.arange(liczba_do_zachowania, dtype=np.int64)
        return tablica_sygnalu[:, indeksy_poczatkowe], indeksy_poczatkowe

    oceny_podnosnych = np.std(tablica_sygnalu, axis=0)

    if amplitude_2d is not None:
        tablica_amplitudy = np.asarray(amplitude_2d, dtype=np.float64)
        if tablica_amplitudy.ndim == 1 and liczba_podnosnych == 1:
            tablica_amplitudy = tablica_amplitudy[:, np.newaxis]

        if tablica_amplitudy.shape == tablica_sygnalu.shape:
            srednia_amplitudy = np.mean(tablica_amplitudy, axis=0)
            odchylenie_amplitudy = np.std(tablica_amplitudy, axis=0) + 1e-9
            waga_stabilnosci = srednia_amplitudy / odchylenie_amplitudy
            oceny_podnosnych = oceny_podnosnych * waga_stabilnosci

    kolejnosc_malejaco = np.argsort(oceny_podnosnych)[::-1]
    wybrane_indeksy = np.sort(kolejnosc_malejaco[:liczba_do_zachowania]).astype(np.int64)
    wybrany_sygnal = tablica_sygnalu[:, wybrane_indeksy]
    return wybrany_sygnal, wybrane_indeksy


def compute_pca(
    signal_2d: np.ndarray,
    n_components: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Wykonuje kompresję PCA po podnośnych (kolumnach) dla sygnału 2D [liczba_pakietow, liczba_cech].
    Zwraca:
      - rzutowanie: tablica 2D [liczba_pakietow, k] rzutowanych składowych głównych
      - najlepsze_wektory: macierz 2D [liczba_cech, k] wektorów własnych (kolumny)
      - najlepsze_wartosci: tablica 1D [k] wariancji wyjaśnionych przez składowe
    """
    tablica_danych = np.asarray(signal_2d, dtype=np.float64)
    if tablica_danych.ndim != 2:
        raise ValueError(f"Oczekiwano tablicy 2D dla PCA, otrzymano {tablica_danych.ndim}D")

    liczba_probek = tablica_danych.shape[0]
    liczba_cech = tablica_danych.shape[1]

    if liczba_probek == 0 or liczba_cech == 0:
        puste_rzutowanie = np.empty((liczba_probek, 0), dtype=np.float64)
        puste_wektory = np.empty((liczba_cech, 0), dtype=np.float64)
        puste_wariancje = np.empty((0,), dtype=np.float64)
        return puste_rzutowanie, puste_wektory, puste_wariancje

    liczba_skladowych = int(n_components)
    if liczba_skladowych < 1:
        liczba_skladowych = 1
    if liczba_skladowych > liczba_cech:
        liczba_skladowych = liczba_cech

    srednie_kolumn = np.mean(tablica_danych, axis=0, keepdims=True)
    dane_wycentrowane = tablica_danych - srednie_kolumn

    if liczba_probek > 1:
        mianownik = float(liczba_probek - 1)
    else:
        mianownik = 1.0

    macierz_kowariancji = (dane_wycentrowane.T @ dane_wycentrowane) / mianownik
    wartosci_wlasne, wektory_wlasne = np.linalg.eigh(macierz_kowariancji)

    kolejnosc_malejaco = np.argsort(wartosci_wlasne)[::-1]
    wartosci_posortowane = np.maximum(wartosci_wlasne[kolejnosc_malejaco], 0.0)
    wektory_posortowane = wektory_wlasne[:, kolejnosc_malejaco]

    najlepsze_wartosci = wartosci_posortowane[:liczba_skladowych]
    najlepsze_wektory = wektory_posortowane[:, :liczba_skladowych].copy()

    # Ustalenie deterministycznego znaku kolumny po elemencie o największym module
    for indeks_kolumny in range(najlepsze_wektory.shape[1]):
        kolumna = najlepsze_wektory[:, indeks_kolumny]
        indeks_maks_wiersza = int(np.argmax(np.abs(kolumna)))
        if najlepsze_wektory[indeks_maks_wiersza, indeks_kolumny] < 0.0:
            najlepsze_wektory[:, indeks_kolumny] = -najlepsze_wektory[:, indeks_kolumny]

    rzutowanie = dane_wycentrowane @ najlepsze_wektory
    return rzutowanie, najlepsze_wektory, najlepsze_wartosci


def rolling_window_1d(
    series_1d: np.ndarray,
    window_size: int,
) -> np.ndarray:
    """
    Buduje okna kroczące wzdłuż tablicy 1D o długości N (w porządku chronologicznym).
    Zwraca tablicę 2D [N, rozmiar_okna], gdzie dla początkowych indeksów
    brakujące próbki po lewej są dopełniane pierwszą dostępną próbką.
    """
    szereg = np.asarray(series_1d, dtype=np.float64).ravel()
    liczba_probek = szereg.shape[0]
    rozmiar_okna = int(window_size)
    if rozmiar_okna < 1:
        rozmiar_okna = 1

    if liczba_probek == 0:
        return np.empty((0, rozmiar_okna), dtype=np.float64)

    okna = np.empty((liczba_probek, rozmiar_okna), dtype=np.float64)
    for indeks_probki in range(liczba_probek):
        poczatek = indeks_probki - rozmiar_okna + 1
        if poczatek >= 0:
            okna[indeks_probki, :] = szereg[poczatek : indeks_probki + 1]
        else:
            liczba_brakujacych = -poczatek
            wartosc_uzupelnienia = szereg[0]
            for indeks_uzupelnienia in range(liczba_brakujacych):
                okna[indeks_probki, indeks_uzupelnienia] = wartosc_uzupelnienia
            okna[indeks_probki, liczba_brakujacych:] = szereg[0 : indeks_probki + 1]

    return okna


def rolling_variance_1d(
    series_1d: np.ndarray,
    window_size: int,
) -> np.ndarray:
    """
    Liczy wariancję kroczącą w oknie `window_size` dla sygnału 1D.
    Zwraca tablicę 1D [N] w porządku chronologicznym (od najstarszej do najnowszej próbki).
    """
    szereg = np.asarray(series_1d, dtype=np.float64).ravel()
    liczba_probek = szereg.shape[0]
    if liczba_probek == 0:
        return np.empty((0,), dtype=np.float64)

    okna = rolling_window_1d(szereg, window_size=window_size)
    wariancje = np.empty((liczba_probek,), dtype=np.float64)
    for indeks_probki in range(liczba_probek):
        wariancje[indeks_probki] = float(np.var(okna[indeks_probki, :]))

    return wariancje


def extract_features(denoised: dict, cfg) -> dict:
    """
    Buduje cechy z wyjścia modułu denoise.py zgodnie ze stałymi w config.py:
      - `variance`: tablica 1D np.ndarray z wariancją ruchu (po filtrze górnoprzepustowym)
      - `primary_signal`: tablica 1D np.ndarray pod oddech (bez filtra górnoprzepustowego,
        chronologicznie od najstarszej do najnowszej próbki)
      - `breath_signal`: alias na `primary_signal` dla zgodności z ewentualnym odczytem pod oddech
    """
    sygnal_ruchu = np.asarray(denoised["motion_signal"], dtype=np.float64)
    sygnal_oddechu = np.asarray(denoised["breath_signal"], dtype=np.float64)
    amplituda_oczyszczona = denoised.get("amplitude_clean", None)

    if sygnal_ruchu.ndim == 1:
        sygnal_ruchu = sygnal_ruchu[:, np.newaxis]
    elif sygnal_ruchu.ndim != 2:
        raise ValueError(f"Nieprawidłowy wymiar motion_signal: {sygnal_ruchu.ndim}D")

    if sygnal_oddechu.ndim == 1:
        sygnal_oddechu = sygnal_oddechu[:, np.newaxis]
    elif sygnal_oddechu.ndim != 2:
        raise ValueError(f"Nieprawidłowy wymiar breath_signal: {sygnal_oddechu.ndim}D")

    if sygnal_ruchu.shape[0] != sygnal_oddechu.shape[0]:
        raise ValueError(
            "Niezgodna liczba pakietów między motion_signal a breath_signal: "
            f"{sygnal_ruchu.shape[0]} vs {sygnal_oddechu.shape[0]}"
        )

    if amplituda_oczyszczona is not None:
        amplituda_tablica = np.asarray(amplituda_oczyszczona, dtype=np.float64)
        if amplituda_tablica.ndim == 1:
            amplituda_tablica = amplituda_tablica[:, np.newaxis]
    else:
        amplituda_tablica = None

    liczba_pakietow = sygnal_ruchu.shape[0]
    if liczba_pakietow == 0:
        return {
            "variance": np.empty((0,), dtype=np.float64),
            "primary_signal": np.empty((0,), dtype=np.float64),
            "breath_signal": np.empty((0,), dtype=np.float64),
            "pca_motion": np.empty((0, 0), dtype=np.float64),
            "pca_breath": np.empty((0, 0), dtype=np.float64),
            "selected_indices": np.empty((0,), dtype=np.int64),
            "selected_breath_indices": np.empty((0,), dtype=np.int64),
            "explained_variance_motion": np.empty((0,), dtype=np.float64),
            "explained_variance_breath": np.empty((0,), dtype=np.float64),
        }

    liczba_skladowych_pca = int(cfg.PCA_COMPONENTS)
    if liczba_skladowych_pca < 1:
        liczba_skladowych_pca = 1

    minimalna_liczba_podnosnych = 4
    if liczba_skladowych_pca > minimalna_liczba_podnosnych:
        minimalna_liczba_podnosnych = liczba_skladowych_pca

    # Niezależna selekcja podnośnych pod ruch (po HPF) i pod oddech (bez HPF)
    wybrany_ruch, wybrane_indeksy_ruchu = select_subcarriers(
        signal_2d=sygnal_ruchu,
        amplitude_2d=amplituda_tablica,
        min_keep=minimalna_liczba_podnosnych,
    )
    wybrany_oddech, wybrane_indeksy_oddechu = select_subcarriers(
        signal_2d=sygnal_oddechu,
        amplitude_2d=amplituda_tablica,
        min_keep=minimalna_liczba_podnosnych,
    )

    pca_ruchu, _, wyjasniona_wariancja_ruchu = compute_pca(
        signal_2d=wybrany_ruch,
        n_components=liczba_skladowych_pca,
    )
    pca_oddechu, _, wyjasniona_wariancja_oddechu = compute_pca(
        signal_2d=wybrany_oddech,
        n_components=liczba_skladowych_pca,
    )

    # Suma wariancji w oknie kroczącym po głównych składowych ruchu
    rozmiar_okna_wariancji = int(
        round(float(cfg.VARIANCE_WINDOW_SEC) * float(cfg.SAMPLE_RATE_HZ))
    )
    if rozmiar_okna_wariancji < 1:
        rozmiar_okna_wariancji = 1

    wariancja_calkowita = np.zeros((liczba_pakietow,), dtype=np.float64)
    for indeks_skladowej in range(pca_ruchu.shape[1]):
        wariancja_skladowej = rolling_variance_1d(
            series_1d=pca_ruchu[:, indeks_skladowej],
            window_size=rozmiar_okna_wariancji,
        )
        wariancja_calkowita = wariancja_calkowita + wariancja_skladowej

    # Pierwsza składowa główna toru oddechowego (bez HPF) jako sygnał 1D chronologicznie
    if pca_oddechu.shape[1] > 0:
        sygnal_glowny = pca_oddechu[:, 0].astype(np.float64)
    else:
        sygnal_glowny = np.mean(wybrany_oddech, axis=1).astype(np.float64)

    return {
        "variance": wariancja_calkowita,
        "primary_signal": sygnal_glowny,
        "breath_signal": sygnal_glowny,
        "pca_motion": pca_ruchu,
        "pca_breath": pca_oddechu,
        "selected_indices": wybrane_indeksy_ruchu,
        "selected_breath_indices": wybrane_indeksy_oddechu,
        "explained_variance_motion": wyjasniona_wariancja_ruchu,
        "explained_variance_breath": wyjasniona_wariancja_oddechu,
    }