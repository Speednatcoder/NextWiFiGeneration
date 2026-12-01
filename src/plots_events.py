from pathlib import Path
import time
import numpy as np
import matplotlib.pyplot as plt


def rysuj_wariancje_i_progi(
    wariancja_1d,
    prog_obecnosci,
    prog_skoku,
    sciezka_wyjsciowa,
    czestotliwosc_hz=20.0,
):
    """Zapisuje statyczny wykres wariancji do pliku PNG."""
    tablica = np.asarray(wariancja_1d, dtype=np.float64)
    if tablica.size == 0:
        return

    czas = np.arange(tablica.size, dtype=np.float64) / float(czestotliwosc_hz)
    sciezka = Path(sciezka_wyjsciowa)
    sciezka.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 4))
    plt.plot(czas, tablica, label="Wariancja sygnału", color="steelblue", linewidth=1.5)
    plt.axhline(prog_obecnosci, color="orange", linestyle="--", label=f"Próg obecności ({prog_obecnosci})")
    plt.axhline(prog_skoku, color="red", linestyle="--", label=f"Próg skoku ({prog_skoku})")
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
    """Zapisuje statyczny wykres widma FFT do pliku PNG."""
    tablica = np.asarray(sygnal_1d, dtype=np.float64)
    if tablica.size < 16:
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
    plt.axvspan(pasmo_hz[0], pasmo_hz[1], color="lightgreen", alpha=0.35, label="Pasmo oddechu")
    plt.xlim(0.0, 1.5)
    plt.title("Widmo częstotliwościowe (FFT) — detekcja oddechu")
    plt.xlabel("Częstotliwość [Hz]")
    plt.ylabel("Amplituda")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(sciezka)
    plt.close()


class WykresNaZywo:
    """
    Okno z dwoma wykresami odświeżanymi w czasie rzeczywistym:
    1. Wariancja + progi obecności i skoku.
    2. Widmo FFT oddechu.
    """

    def __init__(self, prog_obecnosci, prog_skoku, czestotliwosc_hz=20.0, pasmo_hz=(0.1, 0.6)):
        self.prog_obecnosci = float(prog_obecnosci)
        self.prog_skoku = float(prog_skoku)
        self.czestotliwosc_hz = float(czestotliwosc_hz)
        self.pasmo_hz = pasmo_hz

        plt.ion()
        self.fig, (self.ax_var, self.ax_fft) = plt.subplots(2, 1, figsize=(10, 7))
        self.fig.canvas.manager.set_window_title("Dudki-budki — Podgląd CSI na żywo")

        # Górny wykres: wariancja
        (self.linia_var,) = self.ax_var.plot([], [], color="steelblue", linewidth=1.5, label="Wariancja")
        self.ax_var.axhline(self.prog_obecnosci, color="orange", linestyle="--", label=f"Próg obecności ({self.prog_obecnosci})")
        self.ax_var.axhline(self.prog_skoku, color="red", linestyle="--", label=f"Próg skoku ({self.prog_skoku})")
        self.ax_var.set_title("Stan: oczekiwanie na dane...")
        self.ax_var.set_xlabel("Czas [s]")
        self.ax_var.set_ylabel("Wariancja")
        self.ax_var.legend(loc="upper right")
        self.ax_var.grid(True, alpha=0.3)

        # Dolny wykres: FFT oddechu
        (self.linia_fft,) = self.ax_fft.plot([], [], color="navy", linewidth=1.5, label="Widmo FFT")
        self.ax_fft.axvspan(self.pasmo_hz[0], self.pasmo_hz[1], color="lightgreen", alpha=0.35, label="Pasmo oddechu")
        self.ax_fft.set_xlim(0.0, 1.5)
        self.ax_fft.set_title("Widmo FFT — oddech")
        self.ax_fft.set_xlabel("Częstotliwość [Hz]")
        self.ax_fft.set_ylabel("Amplituda")
        self.ax_fft.legend(loc="upper right")
        self.ax_fft.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show(block=False)

    def czy_otwarte(self):
        return plt.fignum_exists(self.fig.number)

    def aktualizuj(self, wariancja_1d, sygnal_oddechu_1d, opis_stanu=""):
        # 1. Aktualizacja wykresu wariancji
        tab_var = np.asarray(wariancja_1d, dtype=np.float64)
        if tab_var.size > 0:
            czas = np.arange(tab_var.size, dtype=np.float64) / self.czestotliwosc_hz
            self.linia_var.set_data(czas, tab_var)
            self.ax_var.set_xlim(0.0, max(1.0, float(czas[-1])))
            gorny_limit = max(self.prog_skoku * 1.2, float(np.max(tab_var)) * 1.15)
            self.ax_var.set_ylim(0.0, gorny_limit)

        if opis_stanu != "":
            self.ax_var.set_title(opis_stanu)

        # 2. Aktualizacja wykresu FFT
        tab_odd = np.asarray(sygnal_oddechu_1d, dtype=np.float64)
        if tab_odd.size >= 16:
            n = tab_odd.size
            wycentrowany = tab_odd - np.mean(tab_odd)
            okno = np.hanning(n)
            widmo = np.abs(np.fft.rfft(wycentrowany * okno)) / (n / 2.0)
            czest = np.fft.rfftfreq(n, d=1.0 / self.czestotliwosc_hz)

            self.linia_fft.set_data(czest, widmo)
            max_amp = float(np.max(widmo))
            self.ax_fft.set_ylim(0.0, max(0.5, max_amp * 1.2))

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        plt.pause(0.01)

    def zamknij(self):
        plt.ioff()
        plt.close(self.fig)


if __name__ == "__main__":
    # Symulacja działania na żywo (bez płytek) — zobaczysz jak okno żyje
    wykres = WykresNaZywo(prog_obecnosci=0.5, prog_skoku=5.0, czestotliwosc_hz=20.0)

    bufor_var = []
    bufor_oddech = []

    for krok in range(200):
        if not wykres.czy_otwarte():
            break

        t = krok * 0.05
        # Sztuczna wariancja z nagłym skokiem w połowie
        if krok > 80 and krok < 95:
            nowa_var = 6.5
            stan = "STAN: SZARPANINA / SKOK"
        elif krok > 40:
            nowa_var = 1.2
            stan = "STAN: OBECNOSC"
        else:
            nowa_var = 0.1
            stan = "STAN: PUSTO"

        bufor_var.append(nowa_var)
        bufor_oddech.append(np.sin(2.0 * np.pi * 0.25 * t))

        # Odświeżamy wykres co 5 próbek (co 0.25 s), żeby nie zamulić programu
        if krok % 5 == 0:
            wykres.aktualizuj(bufor_var[-160:], bufor_oddech[-160:], opis_stanu=stan)

        time.sleep(0.02)

    wykres.zamknij()