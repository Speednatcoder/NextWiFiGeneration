from pathlib import Path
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