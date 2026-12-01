from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def _przygotuj_katalog(katalog: Path) -> Path:
    """Tworzy katalog docelowy, jeśli jeszcze nie istnieje."""
    sciezka = Path(katalog)
    sciezka.mkdir(parents=True, exist_ok=True)
    return sciezka


def _os_czasu_sekundy(liczba_probek: int, czestotliwosc_hz: float) -> np.ndarray:
    """Buduje oś czasu w sekundach."""
    n = int(liczba_probek)
    if n <= 0:
        return np.empty((0,), dtype=np.float64)

    fs = float(czestotliwosc_hz)
    if fs > 0.0:
        dt = 1.0 / fs
    else:
        dt = 1.0

    return np.arange(n, dtype=np.float64) * dt


def rysuj_surowe_csi(
    dane_csi,
    cfg,
    nazwa_pliku: str = "io_raw_csi.png",
) -> Path:
    """
    Rysuje diagnostykę surowych danych CSI:
      1. Heatmapa amplitudy |CSI| (czas vs indeks podnośnej).
      2. Średnia amplituda po wszystkich podnośnych w funkcji czasu.
    """
    katalog = _przygotuj_katalog(cfg.PLOTS_DIR)
    sciezka_wyjsciowa = katalog / nazwa_pliku

    if isinstance(dane_csi, dict) and "csi" in dane_csi:
        macierz = np.asarray(dane_csi["csi"])
    else:
        macierz = np.asarray(dane_csi)

    if macierz.ndim == 1:
        macierz = macierz.reshape(-1, 1)

    amplituda = np.abs(macierz).astype(np.float64)
    czestotliwosc_hz = float(cfg.SAMPLE_RATE_HZ)

    figura, osie = plt.subplots(2, 1, figsize=(10, 7))

    if amplituda.ndim == 2 and amplituda.shape[0] > 0 and amplituda.shape[1] > 0:
        liczba_pakietow = amplituda.shape[0]
        liczba_podnosnych = amplituda.shape[1]
        os_czasu = _os_czasu_sekundy(liczba_pakietow, czestotliwosc_hz)

        obraz = osie[0].imshow(
            amplituda.T,
            aspect="auto",
            origin="lower",
            extent=[0.0, float(os_czasu[-1]), 0, liczba_podnosnych],
        )
        figura.colorbar(obraz, ax=osie[0], label="Amplituda |CSI|")
        osie[0].set_title(
            f"Surowa amplituda CSI ({liczba_pakietow} pakietów, {liczba_podnosnych} podnośnych)"
        )
        osie[0].set_xlabel("Czas [s]")
        osie[0].set_ylabel("Indeks podnośnej")

        srednia_w_czasie = np.mean(amplituda, axis=1)
        osie[1].plot(os_czasu, srednia_w_czasie, label="Średnia amplituda |CSI|", linewidth=1.3)
        osie[1].set_title("Średnia amplituda po podnośnych w czasie")
        osie[1].set_xlabel("Czas [s]")
        osie[1].set_ylabel("Amplituda")
        osie[1].legend(loc="upper right")
        osie[1].grid(True, alpha=0.3)
    else:
        osie[0].set_title("Surowa amplituda CSI (brak danych)")
        osie[0].grid(True, alpha=0.3)
        osie[1].set_title("Średnia amplituda po podnośnych (brak danych)")
        osie[1].grid(True, alpha=0.3)

    figura.tight_layout()
    figura.savefig(str(sciezka_wyjsciowa), dpi=150)
    plt.close(figura)
    return sciezka_wyjsciowa


def rysuj_kalibracje(
    wynik_kalibracji,
    cfg,
    nazwa_pliku: str = "io_calibration.png",
) -> Path:
    """
    Rysuje wyniki kalibracji (z obiektu WynikKalibracji):
      1. Średnia amplituda +/- odchylenie standardowe dla każdej podnośnej.
      2. Porównanie progów z kalibracji z progami domyślnymi z config.py.
    """
    katalog = _przygotuj_katalog(cfg.PLOTS_DIR)
    sciezka_wyjsciowa = katalog / nazwa_pliku

    figura, osie = plt.subplots(2, 1, figsize=(10, 7))

    if wynik_kalibracji is not None and wynik_kalibracji.mean_amplitude.size > 0:
        srednia = np.asarray(wynik_kalibracji.mean_amplitude, dtype=np.float64).ravel()
        odchylenie = np.asarray(wynik_kalibracji.std_amplitude, dtype=np.float64).ravel()
        indeksy = np.arange(srednia.size)

        osie[0].plot(indeksy, srednia, label="Średnia amplituda", linewidth=1.4)
        osie[0].fill_between(
            indeksy,
            srednia - odchylenie,
            srednia + odchylenie,
            alpha=0.25,
            label="±1 odchylenie standardowe",
        )
        osie[0].set_title(
            f"Profil kalibracji podnośnych (próbek: {wynik_kalibracji.n_samples})"
        )
        osie[0].set_xlabel("Indeks podnośnej")
        osie[0].set_ylabel("Amplituda")
        osie[0].legend(loc="upper right")
        osie[0].grid(True, alpha=0.3)

        etykiety = [
            "Obecność\n(kalibracja)",
            "Obecność\n(config)",
            "Gwałtowny ruch\n(kalibracja)",
            "Gwałtowny ruch\n(config)",
        ]
        wartosci = [
            float(wynik_kalibracji.var_threshold),
            float(cfg.PRESENCE_VAR_THRESHOLD),
            float(wynik_kalibracji.sudden_threshold),
            float(cfg.SUDDEN_VAR_THRESHOLD),
        ]
        osie[1].bar(etykiety, wartosci)
        osie[1].set_title("Progi detekcji: kalibracja vs wartości domyślne")
        osie[1].set_ylabel("Próg wariancji")
        osie[1].grid(True, alpha=0.3, axis="y")
    else:
        osie[0].set_title("Profil kalibracji podnośnych (brak danych)")
        osie[0].grid(True, alpha=0.3)
        osie[1].set_title("Progi detekcji (brak danych kalibracji)")
        osie[1].grid(True, alpha=0.3)

    figura.tight_layout()
    figura.savefig(str(sciezka_wyjsciowa), dpi=150)
    plt.close(figura)
    return sciezka_wyjsciowa


def plot_all_io(
    dane_csi,
    wynik_kalibracji,
    cfg,
) -> dict[str, Path]:
    """Generuje komplet wykresów I/O i kalibracji do cfg.PLOTS_DIR."""
    sciezka_raw = rysuj_surowe_csi(dane_csi=dane_csi, cfg=cfg)
    sciezka_kal = rysuj_kalibracje(wynik_kalibracji=wynik_kalibracji, cfg=cfg)
    return {
        "raw_csi": sciezka_raw,
        "calibration": sciezka_kal,
    }