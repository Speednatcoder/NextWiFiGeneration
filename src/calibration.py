from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np


@dataclass
class WynikKalibracji:
    """Przechowuje statystyki kalibracyjne wyznaczone dla danych CSI."""

    mean_amplitude: np.ndarray
    std_amplitude: np.ndarray
    var_threshold: float
    sudden_threshold: float
    n_samples: int


def _przygotuj_macierz_2d(dane_csi) -> np.ndarray:
    """Konwertuje dane wejściowe CSI do tablicy 2D float64 (probki x podnosne)."""
    if isinstance(dane_csi, dict) and "csi" in dane_csi:
        surowe = dane_csi["csi"]
    else:
        surowe = dane_csi

    tablica = np.asarray(surowe, dtype=np.float64)
    if tablica.size == 0:
        return np.empty((0, 0), dtype=np.float64)
    if tablica.ndim == 1:
        return tablica.reshape(-1, 1)
    if tablica.ndim == 2:
        return tablica
    return tablica.reshape(tablica.shape[0], -1)


def oblicz_kalibracje(
    dane_csi,
    mnoznik_obecnosci: float = 2.5,
    mnoznik_gwaltownego: float = 8.0,
) -> WynikKalibracji | None:
    """
    Wyznacza średnią i odchylenie standardowe amplitudy oraz progi wariancji
    na podstawie próbek kalibracyjnych (np. z okna spoczynkowego).
    """
    macierz = _przygotuj_macierz_2d(dane_csi)
    if macierz.shape[0] == 0 or macierz.shape[1] == 0:
        return None

    amplituda = np.abs(macierz)
    srednia_amp = np.mean(amplituda, axis=0)
    odchylenie_amp = np.std(amplituda, axis=0)

    if macierz.shape[0] >= 2:
        wariancja_czasowa = np.var(amplituda, axis=0, ddof=1)
    else:
        wariancja_czasowa = np.var(amplituda, axis=0, ddof=0)

    bazowa_war = float(np.median(wariancja_czasowa))
    if bazowa_war <= 0.0:
        bazowa_war = 1e-4

    prog_obecnosci = bazowa_war * float(mnoznik_obecnosci)
    prog_gwaltownego = prog_obecnosci * (float(mnoznik_gwaltownego) / max(float(mnoznik_obecnosci), 1e-6))

    return WynikKalibracji(
        mean_amplitude=srednia_amp,
        std_amplitude=odchylenie_amp,
        var_threshold=prog_obecnosci,
        sudden_threshold=prog_gwaltownego,
        n_samples=int(macierz.shape[0]),
    )


def podsumuj_kalibracje(wynik_kalibracji: WynikKalibracji | None) -> dict:
    """Bezpiecznie odczytuje pola kalibracji, sprawdzając obecność obiektu."""
    if wynik_kalibracji is None:
        return {
            "n_samples": 0,
            "std_amplitude_mean": 0.0,
            "var_threshold": 0.0,
            "sudden_threshold": 0.0,
        }

    odchylenie = wynik_kalibracji.std_amplitude
    if odchylenie.size > 0:
        srednie_odchylenie = float(np.mean(odchylenie))
    else:
        srednie_odchylenie = 0.0

    return {
        "n_samples": wynik_kalibracji.n_samples,
        "std_amplitude_mean": srednie_odchylenie,
        "var_threshold": float(wynik_kalibracji.var_threshold),
        "sudden_threshold": float(wynik_kalibracji.sudden_threshold),
    }


def zapisz_kalibracje(wynik_kalibracji: WynikKalibracji | None, sciezka_pliku: str | Path) -> Path:
    """Zapisuje parametry kalibracji do pliku JSON."""
    sciezka = Path(sciezka_pliku)
    sciezka.parent.mkdir(parents=True, exist_ok=True)

    if wynik_kalibracji is None:
        dane_json = {
            "n_samples": 0,
            "mean_amplitude": [],
            "std_amplitude": [],
            "var_threshold": 0.0,
            "sudden_threshold": 0.0,
        }
    else:
        dane_json = {
            "n_samples": int(wynik_kalibracji.n_samples),
            "mean_amplitude": [float(x) for x in wynik_kalibracji.mean_amplitude.ravel()],
            "std_amplitude": [float(x) for x in wynik_kalibracji.std_amplitude.ravel()],
            "var_threshold": float(wynik_kalibracji.var_threshold),
            "sudden_threshold": float(wynik_kalibracji.sudden_threshold),
        }

    sciezka.write_text(json.dumps(dane_json, indent=2), encoding="utf-8")
    return sciezka


def wczytaj_kalibracje(sciezka_pliku: str | Path) -> WynikKalibracji | None:
    """Wczytuje parametry kalibracji z pliku JSON, jeśli plik istnieje."""
    sciezka = Path(sciezka_pliku)
    if not sciezka.exists():
        return None

    surowe = json.loads(sciezka.read_text(encoding="utf-8"))
    srednia = np.asarray(surowe.get("mean_amplitude", []), dtype=np.float64)
    odchylenie = np.asarray(surowe.get("std_amplitude", []), dtype=np.float64)

    return WynikKalibracji(
        mean_amplitude=srednia,
        std_amplitude=odchylenie,
        var_threshold=float(surowe.get("var_threshold", 0.0)),
        sudden_threshold=float(surowe.get("sudden_threshold", 0.0)),
        n_samples=int(surowe.get("n_samples", 0)),
    )


def bezpieczny_odczyt_std_amplitude(kalibracja: WynikKalibracji | None) -> np.ndarray:
    """Zwraca std_amplitude lub pustą tablicę, gdy obiekt kalibracji to None."""
    if kalibracja is None:
        return np.empty((0,), dtype=np.float64)
    return np.asarray(kalibracja.std_amplitude, dtype=np.float64)