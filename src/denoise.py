import numpy as np


def extract_amplitude_and_phase(csi_complex: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Przyjmuje tablicę CSI (2D: [liczba_pakietow, liczba_podnosnych] lub 1D: [liczba_podnosnych]).
    Zwraca:
      - amplituda: |CSI| jako np.ndarray float64
      - faza_odwinieta: odwiniętą fazę wzdłuż osi pakietów (axis=0)
    """
    tablica_csi = np.asarray(csi_complex, dtype=np.complex128)
    czy_wejscie_1d = False

    if tablica_csi.ndim == 1:
        tablica_csi = tablica_csi[np.newaxis, :]
        czy_wejscie_1d = True
    elif tablica_csi.ndim != 2:
        raise ValueError(
            f"Nieprawidłowy wymiar tablicy CSI: {tablica_csi.ndim} (oczekiwano 1 lub 2)"
        )

    amplituda = np.abs(tablica_csi).astype(np.float64)
    faza_surowa = np.angle(tablica_csi).astype(np.float64)

    if tablica_csi.shape[0] > 1:
        faza_odwinieta = np.unwrap(faza_surowa, axis=0)
    else:
        faza_odwinieta = faza_surowa.copy()

    if czy_wejscie_1d:
        return amplituda[0], faza_odwinieta[0]

    return amplituda, faza_odwinieta


def neighbor_phase_diff(phase: np.ndarray, unwrap_first: bool = True) -> np.ndarray:
    """
    Oblicza różnicę fazy między sąsiednimi pakietami wzdłuż osi czasu (axis=0),
    aby zredukować wolnozmienne błędy sprzętowe (STO, SFO, CFO).
    Zwraca tablicę o tym samym kształcie co wejście (pierwszy wiersz to zera).
    """
    tablica_fazy = np.asarray(phase, dtype=np.float64)
    czy_wejscie_1d = False

    if tablica_fazy.ndim == 1:
        tablica_fazy = tablica_fazy[:, np.newaxis]
        czy_wejscie_1d = True
    elif tablica_fazy.ndim != 2:
        raise ValueError(
            f"Nieprawidłowy wymiar fazy: {tablica_fazy.ndim} (oczekiwano 1 lub 2)"
        )

    if unwrap_first and tablica_fazy.shape[0] > 1:
        faza_robocza = np.unwrap(tablica_fazy, axis=0)
    else:
        faza_robocza = tablica_fazy.copy()

    roznica_faz = np.zeros_like(faza_robocza, dtype=np.float64)
    liczba_pakietow = faza_robocza.shape[0]
    liczba_podnosnych = faza_robocza.shape[1]

    if liczba_pakietow > 1:
        for indeks_pakietu in range(1, liczba_pakietow):
            for indeks_podnosnej in range(liczba_podnosnych):
                roznica_faz[indeks_pakietu, indeks_podnosnej] = (
                    faza_robocza[indeks_pakietu, indeks_podnosnej]
                    - faza_robocza[indeks_pakietu - 1, indeks_podnosnej]
                )

    if czy_wejscie_1d:
        return roznica_faz[:, 0]

    return roznica_faz


def _hampel_1d(
    szereg_czasowy: np.ndarray,
    promien_okna: int,
    liczba_sigma: float,
) -> np.ndarray:
    """Filtr Hampela dla pojedynczego szeregu czasowego 1D."""
    liczba_probek = szereg_czasowy.shape[0]
    wynik = szereg_czasowy.copy()

    if liczba_probek == 0 or promien_okna <= 0:
        return wynik

    wspolczynnik_skali = 1.4826
    for indeks_probki in range(liczba_probek):
        poczatek = indeks_probki - promien_okna
        if poczatek < 0:
            poczatek = 0

        koniec = indeks_probki + promien_okna + 1
        if koniec > liczba_probek:
            koniec = liczba_probek

        okno = szereg_czasowy[poczatek:koniec]
        mediana = float(np.median(okno))
        odchylenia_bezwzgledne = np.abs(okno - mediana)
        mad = float(np.median(odchylenia_bezwzgledne))
        odchylenie_szacowane = wspolczynnik_skali * mad
        prog = float(liczba_sigma) * odchylenie_szacowane
        odchylenie_biezace = abs(float(szereg_czasowy[indeks_probki]) - mediana)

        if odchylenie_szacowane > 0.0:
            if odchylenie_biezace > prog:
                wynik[indeks_probki] = mediana
        else:
            if odchylenie_biezace > 0.0:
                wynik[indeks_probki] = mediana

    return wynik


def hampel_filter(signal: np.ndarray, window_radius: int, n_sigma: float) -> np.ndarray:
    """
    Usuwa gwałtowne spajki/outliery wzdłuż osi czasu (axis=0) dla sygnału 1D lub 2D.
    """
    tablica_sygnalu = np.asarray(signal, dtype=np.float64)
    promien = int(window_radius)
    prog_sigma = float(n_sigma)

    if tablica_sygnalu.ndim == 1:
        return _hampel_1d(
            szereg_czasowy=tablica_sygnalu,
            promien_okna=promien,
            liczba_sigma=prog_sigma,
        )

    if tablica_sygnalu.ndim == 2:
        wynik = np.empty_like(tablica_sygnalu, dtype=np.float64)
        liczba_podnosnych = tablica_sygnalu.shape[1]
        for indeks_podnosnej in range(liczba_podnosnych):
            wynik[:, indeks_podnosnej] = _hampel_1d(
                szereg_czasowy=tablica_sygnalu[:, indeks_podnosnej],
                promien_okna=promien,
                liczba_sigma=prog_sigma,
            )
        return wynik

    raise ValueError(
        f"Nieprawidłowy wymiar sygnału dla filtra Hampela: {tablica_sygnalu.ndim}"
    )


def _highpass_1d(
    szereg_czasowy: np.ndarray,
    czestotliwosc_odciecia_hz: float,
    czestotliwosc_probkowania_hz: float,
) -> np.ndarray:
    """
    Filtr górnoprzepustowy IIR pierwszego rzędu w dziedzinie dyskretnej
    wzdłuż osi czasu (odcina składowe stałe i wolne tło).
    """
    liczba_probek = szereg_czasowy.shape[0]
    if liczba_probek == 0:
        return szereg_czasowy.copy()

    if czestotliwosc_odciecia_hz <= 0.0 or czestotliwosc_probkowania_hz <= 0.0:
        return szereg_czasowy.copy()

    okres_probkowania = 1.0 / czestotliwosc_probkowania_hz
    stala_czasowa = 1.0 / (2.0 * np.pi * czestotliwosc_odciecia_hz)
    wspolczynnik_alfa = stala_czasowa / (stala_czasowa + okres_probkowania)

    wynik = np.empty_like(szereg_czasowy, dtype=np.float64)
    wynik[0] = 0.0

    for indeks_probki in range(1, liczba_probek):
        przyrost_wejscia = (
            float(szereg_czasowy[indeks_probki])
            - float(szereg_czasowy[indeks_probki - 1])
        )
        wynik[indeks_probki] = wspolczynnik_alfa * (
            float(wynik[indeks_probki - 1]) + przyrost_wejscia
        )

    return wynik


def highpass_filter(
    signal: np.ndarray,
    cutoff_hz: float,
    sample_rate_hz: float,
) -> np.ndarray:
    """
    Filtr górnoprzepustowy dla sygnału 1D lub 2D wzdłuż osi czasu (axis=0).
    Uwaga: stosować do toru ruchu/obecności — NIE stosować do toru oddechu.
    """
    tablica_sygnalu = np.asarray(signal, dtype=np.float64)
    odciecie_hz = float(cutoff_hz)
    probkowanie_hz = float(sample_rate_hz)

    if tablica_sygnalu.ndim == 1:
        return _highpass_1d(
            szereg_czasowy=tablica_sygnalu,
            czestotliwosc_odciecia_hz=odciecie_hz,
            czestotliwosc_probkowania_hz=probkowanie_hz,
        )

    if tablica_sygnalu.ndim == 2:
        wynik = np.empty_like(tablica_sygnalu, dtype=np.float64)
        liczba_podnosnych = tablica_sygnalu.shape[1]
        for indeks_podnosnej in range(liczba_podnosnych):
            wynik[:, indeks_podnosnej] = _highpass_1d(
                szereg_czasowy=tablica_sygnalu[:, indeks_podnosnej],
                czestotliwosc_odciecia_hz=odciecie_hz,
                czestotliwosc_probkowania_hz=probkowanie_hz,
            )
        return wynik

    raise ValueError(
        f"Nieprawidłowy wymiar sygnału dla filtra górnoprzepustowego: {tablica_sygnalu.ndim}"
    )


def denoise_csi(csi_complex: np.ndarray, cfg) -> dict:
    """
    Główny potok odszumiania dla modułu denoise.py:
      1. Ekstrakcja amplitudy i odwiniętej fazy.
      2. Różnica fazy sąsiednich pakietów (redukcja STO/SFO/CFO).
      3. Filtr Hampela na różnicy fazy i amplitudzie.
      4. Filtr górnoprzepustowy wyłącznie dla toru ruchu/obecności
         (tor oddechu pozostaje bez HIGHPASS_CUTOFF_HZ, aby nie tłumić oddechu).
    """
    promien_hampela = int(cfg.HAMPEL_WINDOW)
    prog_sigma_hampela = float(cfg.HAMPEL_SIGMA)
    odciecie_gornoprzepustowe_hz = float(cfg.HIGHPASS_CUTOFF_HZ)
    czestotliwosc_probkowania_hz = float(cfg.SAMPLE_RATE_HZ)

    amplituda, faza_odwinieta = extract_amplitude_and_phase(csi_complex)
    roznica_faz = neighbor_phase_diff(faza_odwinieta, unwrap_first=False)

    roznica_faz_oczyszczona = hampel_filter(
        signal=roznica_faz,
        window_radius=promien_hampela,
        n_sigma=prog_sigma_hampela,
    )
    amplituda_oczyszczona = hampel_filter(
        signal=amplituda,
        window_radius=promien_hampela,
        n_sigma=prog_sigma_hampela,
    )

    sygnal_ruchu = highpass_filter(
        signal=roznica_faz_oczyszczona,
        cutoff_hz=odciecie_gornoprzepustowe_hz,
        sample_rate_hz=czestotliwosc_probkowania_hz,
    )

    return {
        "amplitude_raw": amplituda,
        "amplitude_clean": amplituda_oczyszczona,
        "phase_unwrapped": faza_odwinieta,
        "phase_diff": roznica_faz,
        "phase_diff_clean": roznica_faz_oczyszczona,
        "motion_signal": sygnal_ruchu,
        "breath_signal": roznica_faz_oczyszczona,
    }