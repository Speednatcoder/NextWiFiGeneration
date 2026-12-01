from pathlib import Path
<<<<<<< HEAD
import matplotlib.pyplot as plt
import numpy as np


def _ensure_dir(directory: Path) -> Path:
    """Tworzy katalog docelowy, jeśli jeszcze nie istnieje."""
    katalog_docelowy = Path(directory)
    katalog_docelowy.mkdir(parents=True, exist_ok=True)
    return katalog_docelowy


def _time_axis_seconds(n_samples: int, sample_rate_hz: float) -> np.ndarray:
    """Buduje oś czasu w sekundach od najstarszej do najnowszej próbki."""
    liczba_probek = int(n_samples)
    if liczba_probek <= 0:
        return np.empty((0,), dtype=np.float64)

    czestotliwosc_hz = float(sample_rate_hz)
    if czestotliwosc_hz > 0.0:
        okres_probkowania_s = 1.0 / czestotliwosc_hz
    else:
        okres_probkowania_s = 1.0

    os_czasu_s = np.arange(liczba_probek, dtype=np.float64) * okres_probkowania_s
    return os_czasu_s


def _wybierz_podnosna_1d(
    sygnal: np.ndarray,
    indeks_podnosnej: int,
) -> tuple[np.ndarray, int]:
    """
    Zwraca jednowymiarowy przebieg czasowy dla wybranej podnośnej oraz
    faktycznie użyty indeks podnośnej. Bezpiecznie obsługuje tablice puste.
    """
    tablica = np.asarray(sygnal, dtype=np.float64)

    if tablica.ndim == 1:
        return tablica, 0

    if tablica.ndim == 2:
        liczba_pakietow = tablica.shape[0]
        liczba_podnosnych = tablica.shape[1]

        if liczba_pakietow == 0 or liczba_podnosnych == 0:
            return np.empty((0,), dtype=np.float64), 0

        wybrany_indeks = int(indeks_podnosnej)
        if wybrany_indeks < 0:
            wybrany_indeks = 0
        if wybrany_indeks >= liczba_podnosnych:
            wybrany_indeks = liczba_podnosnych - 1

        return tablica[:, wybrany_indeks], wybrany_indeks

    raise ValueError(
        f"Nieprawidłowy wymiar sygnału do wykresu: {tablica.ndim}D (oczekiwano 1D lub 2D)"
    )


def plot_denoise_comparison(
    denoised: dict,
    cfg,
    subcarrier_idx: int = 0,
    filename: str = "dsp_denoise_comparison.png",
) -> Path:
    """
    Rysuje porównanie sygnału przed i po odszumianiu dla wybranej podnośnej:
      1. Różnica fazy sąsiadów: przed vs. po filtrze Hampela (`phase_diff` vs `phase_diff_clean`).
      2. Tor ruchu (`motion_signal` po HPF) vs. tor oddechu (`breath_signal` bez HPF).
      3. Amplituda: przed vs. po filtrze Hampela (`amplitude_raw` vs `amplitude_clean`).
    """
    katalog_wyjsciowy = _ensure_dir(cfg.PLOTS_DIR)
    sciezka_wyjsciowa = katalog_wyjsciowy / filename

    faza_surowa_1d, wybrana_podnosna = _wybierz_podnosna_1d(
        denoised["phase_diff"],
        indeks_podnosnej=subcarrier_idx,
    )
    faza_czysta_1d, _ = _wybierz_podnosna_1d(
        denoised["phase_diff_clean"],
        indeks_podnosnej=wybrana_podnosna,
    )
    sygnal_ruchu_1d, _ = _wybierz_podnosna_1d(
        denoised["motion_signal"],
        indeks_podnosnej=wybrana_podnosna,
    )
    sygnal_oddechu_1d, _ = _wybierz_podnosna_1d(
        denoised["breath_signal"],
        indeks_podnosnej=wybrana_podnosna,
    )
    amplituda_surowa_1d, _ = _wybierz_podnosna_1d(
        denoised["amplitude_raw"],
        indeks_podnosnej=wybrana_podnosna,
    )
    amplituda_czysta_1d, _ = _wybierz_podnosna_1d(
        denoised["amplitude_clean"],
        indeks_podnosnej=wybrana_podnosna,
    )

    czestotliwosc_probkowania_hz = float(cfg.SAMPLE_RATE_HZ)
    os_czasu_fazy_s = _time_axis_seconds(len(faza_surowa_1d), czestotliwosc_probkowania_hz)
    os_czasu_ruchu_s = _time_axis_seconds(len(sygnal_ruchu_1d), czestotliwosc_probkowania_hz)
    os_czasu_oddechu_s = _time_axis_seconds(len(sygnal_oddechu_1d), czestotliwosc_probkowania_hz)
    os_czasu_amplitudy_s = _time_axis_seconds(len(amplituda_surowa_1d), czestotliwosc_probkowania_hz)

    figura, osie = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    # Panel 1: faza sąsiadów przed i po filtrze Hampela
    if len(faza_surowa_1d) > 0 and len(faza_czysta_1d) > 0:
        osie[0].plot(
            os_czasu_fazy_s,
            faza_surowa_1d,
            label="phase_diff (przed Hampel)",
            alpha=0.65,
        )
        osie[0].plot(
            os_czasu_fazy_s,
            faza_czysta_1d,
            label="phase_diff_clean (po Hampel)",
            linewidth=1.3,
        )
        osie[0].set_title(
            f"Odszumianie CSI — podnośna {wybrana_podnosna} (fs={czestotliwosc_probkowania_hz} Hz)"
        )
        osie[0].legend(loc="upper right")
    else:
        osie[0].set_title("Odszumianie CSI — różnica fazy (brak danych)")
    osie[0].set_ylabel("Faza [rad]")
    osie[0].grid(True, alpha=0.3)

    # Panel 2: porównanie toru ruchu (z HPF) i toru oddechu (bez HPF)
    if len(sygnal_oddechu_1d) > 0 and len(sygnal_ruchu_1d) > 0:
        osie[1].plot(
            os_czasu_oddechu_s,
            sygnal_oddechu_1d,
            label="breath_signal (bez HPF)",
            alpha=0.8,
        )
        osie[1].plot(
            os_czasu_ruchu_s,
            sygnal_ruchu_1d,
            label=f"motion_signal (HPF {cfg.HIGHPASS_CUTOFF_HZ} Hz)",
            linewidth=1.2,
        )
        osie[1].legend(loc="upper right")
    else:
        osie[1].set_title("Tor ruchu vs tor oddechu (brak danych)")
    osie[1].set_ylabel("Sygnał [rad]")
    osie[1].grid(True, alpha=0.3)

    # Panel 3: amplituda przed i po filtrze Hampela
    if len(amplituda_surowa_1d) > 0 and len(amplituda_czysta_1d) > 0:
        osie[2].plot(
            os_czasu_amplitudy_s,
            amplituda_surowa_1d,
            label="amplitude_raw",
            alpha=0.65,
        )
        osie[2].plot(
            os_czasu_amplitudy_s,
            amplituda_czysta_1d,
            label="amplitude_clean",
            linewidth=1.3,
        )
        osie[2].legend(loc="upper right")
    else:
        osie[2].set_title("Amplituda CSI (brak danych)")
    osie[2].set_xlabel("Czas [s]")
    osie[2].set_ylabel("Amplituda")
    osie[2].grid(True, alpha=0.3)

    figura.tight_layout()
    figura.savefig(sciezka_wyjsciowa, dpi=150)
    plt.close(figura)
    return sciezka_wyjsciowa


def plot_pca_components(
    features: dict,
    cfg,
    filename: str = "dsp_pca_components.png",
) -> Path:
    """
    Rysuje główne składowe PCA dla ruchu (`pca_motion`) oraz wykres wyjaśnionej
    wariancji (`explained_variance_motion`).
    """
    katalog_wyjsciowy = _ensure_dir(cfg.PLOTS_DIR)
    sciezka_wyjsciowa = katalog_wyjsciowy / filename

    pca_ruchu = np.asarray(features["pca_motion"], dtype=np.float64)
    wyjasniona_wariancja = np.asarray(
        features["explained_variance_motion"],
        dtype=np.float64,
    ).ravel()
    czestotliwosc_probkowania_hz = float(cfg.SAMPLE_RATE_HZ)

    if pca_ruchu.ndim == 2:
        liczba_probek = pca_ruchu.shape[0]
    else:
        liczba_probek = 0

    os_czasu_s = _time_axis_seconds(liczba_probek, czestotliwosc_probkowania_hz)

    figura, osie = plt.subplots(2, 1, figsize=(10, 6))

    if pca_ruchu.ndim == 2 and pca_ruchu.shape[0] > 0 and pca_ruchu.shape[1] > 0:
        liczba_skladowych = pca_ruchu.shape[1]
        for indeks_skladowej in range(liczba_skladowych):
            osie[0].plot(
                os_czasu_s,
                pca_ruchu[:, indeks_skladowej],
                label=f"PC{indeks_skladowej + 1}",
            )
        osie[0].set_title("Składowe główne PCA (tor ruchu)")
        osie[0].set_xlabel("Czas [s]")
        osie[0].set_ylabel("Amplituda rzutowania")
        osie[0].legend(loc="upper right")
        osie[0].grid(True, alpha=0.3)
    else:
        osie[0].set_title("Składowe główne PCA (brak danych)")
        osie[0].grid(True, alpha=0.3)

    if wyjasniona_wariancja.size > 0:
        numery_skladowych = np.arange(1, wyjasniona_wariancja.size + 1)
        osie[1].bar(numery_skladowych, wyjasniona_wariancja)
        osie[1].set_xticks(numery_skladowych)
        osie[1].set_title("Wariancja wyjaśniona przez kolejne składowe PCA")
        osie[1].set_xlabel("Numer składowej")
        osie[1].set_ylabel("Wariancja wyjaśniona")
        osie[1].grid(True, alpha=0.3, axis="y")
    else:
        osie[1].set_title("Wariancja wyjaśniona PCA (brak danych)")
        osie[1].grid(True, alpha=0.3)

    figura.tight_layout()
    figura.savefig(sciezka_wyjsciowa, dpi=150)
    plt.close(figura)
    return sciezka_wyjsciowa


def plot_variance_and_primary(
    features: dict,
    cfg,
    filename: str = "dsp_variance_and_primary.png",
) -> Path:
    """
    Rysuje przebieg wariancji kroczącej (`features["variance"]`) na tle progów
    z `config.py` oraz główny sygnał 1D pod oddech (`features["primary_signal"]`,
    bez filtra górnoprzepustowego, w kolejności chronologicznej).
    """
    katalog_wyjsciowy = _ensure_dir(cfg.PLOTS_DIR)
    sciezka_wyjsciowa = katalog_wyjsciowy / filename

    wariancja = np.asarray(features["variance"], dtype=np.float64).ravel()
    sygnal_glowny = np.asarray(features["primary_signal"], dtype=np.float64).ravel()
    czestotliwosc_probkowania_hz = float(cfg.SAMPLE_RATE_HZ)

    os_czasu_wariancji_s = _time_axis_seconds(len(wariancja), czestotliwosc_probkowania_hz)
    os_czasu_oddechu_s = _time_axis_seconds(len(sygnal_glowny), czestotliwosc_probkowania_hz)

    figura, osie = plt.subplots(2, 1, figsize=(10, 6), sharex=False)

    if wariancja.size > 0:
        osie[0].plot(
            os_czasu_wariancji_s,
            wariancja,
            label="variance (okno kroczące)",
            linewidth=1.4,
        )
        osie
=======
import numpy as np
import matplotlib.pyplot as plt


def rysuj_wariancje_i_progi(
    wariancja_1d,
    prog_obecnosci,
    prog_skoku,
    sciezka_wyjsciowa,
    czestotliwosc_hz=20.0,
):
    """
    Rysuje przebieg wariancji w czasie razem z progami obecności i skoku (upadek/szarpanina).
    """
    tablica = np.asarray(wariancja_1d, dtype=np.float64)
    if tablica.size == 0:
        print("Brak danych wariancji do narysowania.")
        return

    czas = np.arange(tablica.size, dtype=np.float64) / float(czestotliwosc_hz)

    sciezka = Path(sciezka_wyjsciowa)
    sciezka.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 4))
    plt.plot(czas, tablica, label="Wariancja sygnału", color="steelblue", linewidth=1.5)
    plt.axhline(prog_obecnosci, color="orange", linestyle="--", label=f"Próg obecności ({prog_obecnosci})")
    plt.axhline(prog_skoku, color="red", linestyle="--", label=f"Próg skoku / upadku ({prog_skoku})")

    # Zaznaczenie punktów przekraczających próg gwałtownego ruchu
    czas_alarmow = []
    wartosci_alarmow = []
    for i in range(tablica.size):
        if tablica[i] >= prog_skoku:
            czas_alarmow.append(czas[i])
            wartosci_alarmow.append(tablica[i])

    if len(czas_alarmow) > 0:
        plt.scatter(czas_alarmow, wartosci_alarmow, color="red", zorder=5, label="Przekroczenie progu skoku")

    plt.title("Wariancja sygnału CSI i wykryte zdarzenia")
    plt.xlabel("Czas [s]")
    plt.ylabel("Wariancja")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(sciezka)
    plt.close()


def rysuj_widmo_oddechu(
    sygnal_1d,
    sciezka_wyjsciowa,
    czestotliwosc_hz=20.0,
    pasmo_hz=(0.1, 0.6),
):
    """
    Liczy FFT sygnału i rysuje widmo z zaznaczonym pasmem oddechu (0.1 - 0.6 Hz).
    """
    tablica = np.asarray(sygnal_1d, dtype=np.float64)
    if tablica.size < 16:
        print("Za mało próbek do narysowania widma FFT.")
        return

    n = tablica.size
    wycentrowany = tablica - np.mean(tablica)
    okno = np.hanning(n)

    widmo = np.abs(np.fft.rfft(wycentrowany * okno)) / (n / 2.0)
    czestotliwosci = np.fft.rfftfreq(n, d=1.0 / float(czestotliwosc_hz))

    sciezka = Path(sciezka_wyjsciowa)
    sciezka.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 4))
    plt.plot(czestotliwosci, widmo, color="navy", linewidth=1.5, label="Widmo FFT")
    plt.axvspan(pasmo_hz[0], pasmo_hz[1], color="lightgreen", alpha=0.35, label=f"Pasmo oddechu {pasmo_hz[0]}-{pasmo_hz[1]} Hz")

    plt.xlim(0.0, 1.5)
    plt.title("Widmo częstotliwościowe (FFT) — detekcja oddechu")
    plt.xlabel("Częstotliwość [Hz]")
    plt.ylabel("Amplituda")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(sciezka)
    plt.close()


if __name__ == "__main__":
    # 1. Sztuczny test wariancji (spokój -> obecność -> upadek -> szarpanina)
    test_wariancja = np.array([
        0.05, 0.08, 0.06, 0.10, 0.70, 0.90, 0.85, 1.10,
        0.95, 6.80, 1.20, 0.80, 5.50, 6.20, 7.10, 5.90, 6.40, 1.00
    ])
    rysuj_wariancje_i_progi(
        test_wariancja,
        prog_obecnosci=0.5,
        prog_skoku=5.0,
        sciezka_wyjsciowa="plots/test_wariancja.png",
        czestotliwosc_hz=20.0,
    )

    # 2. Sztuczny test oddechu (8 s przy 20 Hz, sinusoida 0.25 Hz = 15 oddechów/min)
    czas = np.arange(0, 8.0, 0.05)
    test_oddech = np.sin(2.0 * np.pi * 0.25 * czas)
    rysuj_widmo_oddechu(
        test_oddech,
        sciezka_wyjsciowa="plots/test_oddech_fft.png",
        czestotliwosc_hz=20.0,
        pasmo_hz=(0.1, 0.6),
    )

    print("Zapisano wykresy testowe w folderze plots/")
>>>>>>> fa208e1e9225089d3eee0aed0850d69061947df0
