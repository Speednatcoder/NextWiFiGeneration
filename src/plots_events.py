from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def _przygotuj_katalog(sciezka_pliku: str | Path) -> Path:
    """Tworzy katalog nadrzędny dla wskazanego pliku, jeśli jeszcze nie istnieje."""
    sciezka = Path(sciezka_pliku)
    sciezka.parent.mkdir(parents=True, exist_ok=True)
    return sciezka


def _os_czasu_sekundy(dlugosc: int, czestotliwosc_hz: float) -> np.ndarray:
    """Buduje oś czasu w sekundach dla tablicy o zadanej liczbie próbek."""
    liczba_probek = int(dlugosc)
    if liczba_probek <= 0:
        return np.empty((0,), dtype=np.float64)

    fs = float(czestotliwosc_hz)
    if fs > 0.0:
        dt = 1.0 / fs
    else:
        dt = 1.0

    return np.arange(liczba_probek, dtype=np.float64) * dt


def rysuj_wariancje_i_progi(
    wariancja_1d,
    prog_obecnosci: float,
    prog_skoku: float,
    sciezka_wyjsciowa: str | Path,
    czestotliwosc_hz: float = 20.0,
) -> Path:
    """Zapisuje wykres przebiegu wariancji wraz z progami obecności i gwałtownego ruchu."""
    sciezka = _przygotuj_katalog(sciezka_wyjsciowa)
    dane = np.asarray(wariancja_1d, dtype=np.float64).ravel()
    os_czasu = _os_czasu_sekundy(len(dane), czestotliwosc_hz)

    figura, os = plt.subplots(figsize=(10, 4.5))
    if dane.size > 0:
        os.plot(os_czasu, dane, label="Wariancja krocząca", linewidth=1.4)
        os.set_title("Wariancja sygnału CSI oraz progi detekcji")
    else:
        os.set_title("Wariancja sygnału CSI oraz progi detekcji (brak danych)")

    os.axhline(
        float(prog_obecnosci),
        linestyle="--",
        label=f"Próg obecności ({float(prog_obecnosci):.4g})",
    )
    os.axhline(
        float(prog_skoku),
        linestyle=":",
        label=f"Próg gwałtownego ruchu ({float(prog_skoku):.4g})",
    )
    os.set_xlabel("Czas [s]")
    os.set_ylabel("Wariancja")
    os.legend(loc="upper right")
    os.grid(True, alpha=0.3)

    figura.tight_layout()
    figura.savefig(str(sciezka), dpi=150)
    plt.close(figura)
    return sciezka


def rysuj_widmo_oddechu(
    sygnal_oddechu_1d,
    sciezka_wyjsciowa: str | Path,
    czestotliwosc_hz: float = 20.0,
    pasmo_hz: tuple[float, float] = (0.1, 0.6),
) -> Path:
    """Zapisuje przebieg czasowy sygnału oddechowego oraz widmo FFT w zadanym paśmie."""
    sciezka = _przygotuj_katalog(sciezka_wyjsciowa)
    sygnal = np.asarray(sygnal_oddechu_1d, dtype=np.float64).ravel()
    fs = float(czestotliwosc_hz)
    if fs <= 0.0:
        fs = 20.0

    figura, osie = plt.subplots(2, 1, figsize=(10, 6))

    if sygnal.size > 0:
        os_czasu = _os_czasu_sekundy(len(sygnal), fs)
        osie[0].plot(os_czasu, sygnal, label="Sygnał oddechowy (1D)", linewidth=1.2)
        osie[0].set_title("Przebieg sygnału pod analizę oddechu")
        osie[0].set_xlabel("Czas [s]")
        osie[0].set_ylabel("Amplituda")
        osie[0].legend(loc="upper right")
        osie[0].grid(True, alpha=0.3)

        # Usuwamy składową stałą przed FFT
        sygnal_bez_dc = sygnal - np.mean(sygnal)
        n_fft = len(sygnal_bez_dc)
        if n_fft >= 4:
            widmo = np.abs(np.fft.rfft(sygnal_bez_dc)) / float(n_fft)
            czestotliwosci = np.fft.rfftfreq(n_fft, d=1.0 / fs)
            osie[1].plot(czestotliwosci, widmo, label="Widmo amplitudowe FFT", linewidth=1.3)
            pasmo_min = float(pasmo_hz[0])
            pasmo_max = float(pasmo_hz[1])
            osie[1].axvspan(
                pasmo_min,
                pasmo_max,
                alpha=0.2,
                label=f"Pasmo oddechu ({pasmo_min:.2f}–{pasmo_max:.2f} Hz)",
            )
            osie[1].set_xlim(0.0, min(5.0, fs / 2.0))
            osie[1].set_title("Widmo częstotliwościowe oddechu (FFT)")
            osie[1].set_xlabel("Częstotliwość [Hz]")
            osie[1].set_ylabel("Amplituda")
            osie[1].legend(loc="upper right")
            osie[1].grid(True, alpha=0.3)
        else:
            osie[1].set_title("Widmo FFT (za mało próbek)")
            osie[1].grid(True, alpha=0.3)
    else:
        osie[0].set_title("Przebieg sygnału pod analizę oddechu (brak danych)")
        osie[0].grid(True, alpha=0.3)
        osie[1].set_title("Widmo FFT (brak danych)")
        osie[1].grid(True, alpha=0.3)

    figura.tight_layout()
    figura.savefig(str(sciezka), dpi=150)
    plt.close(figura)
    return sciezka


class WykresNaZywo:
    """Okno podglądu na żywo dla wariancji ruchu oraz sygnału oddechu."""

    def __init__(
        self,
        prog_obecnosci: float,
        prog_skoku: float,
        czestotliwosc_hz: float = 20.0,
        pasmo_hz: tuple[float, float] = (0.1, 0.6),
    ):
        self.prog_obecnosci = float(prog_obecnosci)
        self.prog_skoku = float(prog_skoku)
        self.czestotliwosc_hz = float(czestotliwosc_hz) if czestotliwosc_hz > 0.0 else 20.0
        self.pasmo_hz = (float(pasmo_hz[0]), float(pasmo_hz[1]))
        self._otwarte = True

        plt.ion()
        self.figura, self.osie = plt.subplots(2, 1, figsize=(10, 6))

        menedzer_okna = self.figura.canvas.manager
        if menedzer_okna is not None:
            menedzer_okna.set_window_title("Podgląd na żywo CSI")

        self.figura.canvas.mpl_connect("close_event", self._on_close)
        self.figura.tight_layout()

    def _on_close(self, _event) -> None:
        self._otwarte = False

    def czy_otwarte(self) -> bool:
        if not self._otwarte:
            return False
        if not plt.fignum_exists(self.figura.number):
            self._otwarte = False
            return False
        return True

    def aktualizuj(
        self,
        wariancja_1d,
        sygnal_oddechu_1d,
        opis_stanu: str = "",
    ) -> None:
        if not self.czy_otwarte():
            return

        wariancja = np.asarray(wariancja_1d, dtype=np.float64).ravel()
        oddech = np.asarray(sygnal_oddechu_1d, dtype=np.float64).ravel()

        os_war = _os_czasu_sekundy(len(wariancja), self.czestotliwosc_hz)
        os_odd = _os_czasu_sekundy(len(oddech), self.czestotliwosc_hz)

        os_ruch = self.osie[0]
        os_oddech = self.osie[1]

        os_ruch.clear()
        if wariancja.size > 0:
            os_ruch.plot(os_war, wariancja, label="Wariancja", linewidth=1.3)
        os_ruch.axhline(
            self.prog_obecnosci,
            linestyle="--",
            label=f"Obecność ({self.prog_obecnosci:.4g})",
        )
        os_ruch.axhline(
            self.prog_skoku,
            linestyle=":",
            label=f"Gwałtowny ruch ({self.prog_skoku:.4g})",
        )
        if opis_stanu:
            os_ruch.set_title(opis_stanu)
        else:
            os_ruch.set_title("Tor ruchu / obecność")
        os_ruch.set_xlabel("Czas [s]")
        os_ruch.set_ylabel("Wariancja")
        os_ruch.legend(loc="upper right")
        os_ruch.grid(True, alpha=0.3)

        os_oddech.clear()
        if oddech.size > 0:
            os_oddech.plot(os_odd, oddech, label="Sygnał oddechu", linewidth=1.2)
        os_oddech.set_title("Tor oddechu (1D)")
        os_oddech.set_xlabel("Czas [s]")
        os_oddech.set_ylabel("Amplituda")
        os_oddech.legend(loc="upper right")
        os_oddech.grid(True, alpha=0.3)

        self.figura.tight_layout()
        self.figura.canvas.draw_idle()
        self.figura.canvas.flush_events()
        plt.pause(0.001)

    def zamknij(self) -> None:
        self._otwarte = False
        if plt.fignum_exists(self.figura.number):
            plt.close(self.figura)