
import csv
import math
import time

import serial
import config as konfiguracja


CSV_HEADER = [
    "timestamp",
    "mac",
    "rssi",
    "n_subcarriers",
    "raw_csi",
]


def otworz_port():
    """Otwiera port szeregowy zgodnie z konfiguracją."""
    return serial.Serial(
        port=konfiguracja.PORT,
        baudrate=konfiguracja.BAUD,
        timeout=konfiguracja.SERIAL_TIMEOUT_S,
    )


def wybierz_podnosne(wartosci, indeksy):
    """Zwraca wybrane podnośne lub wszystkie."""
    if indeksy is None:
        return wartosci

    return [
        wartosci[idx]
        for idx in indeksy
        if 0 <= idx < len(wartosci)
    ]


def parsuj_linie_csi(linia):
    """
    Parsuje linię CSI_DATA.

    Zachowuje surowe liczby I/Q.
    Kolejność par pozostaje zgodna z dotychczasowym kodem:
    imag, real.
    """
    linia = linia.strip()

    if not linia.startswith("CSI_DATA"):
        return None

    pola = linia.split(",")

    if len(pola) < 4:
        return None

    mac = pola[2].strip().upper()

    try:
        rssi = int(pola[3].strip())
    except ValueError:
        return None

    # Opcjonalny filtr MAC nadajnika.
    tx_mac = konfiguracja.TX_MAC.strip().upper()

    if tx_mac and mac != tx_mac:
        return None

    # Odczyt surowych danych CSI z nawiasów.
    try:
        fragment = linia.split("[", 1)[1].split("]", 1)[0]
        raw_numbers = [int(x) for x in fragment.split()]
    except (IndexError, ValueError):
        return None

    # Każda podnośna powinna mieć parę liczb.
    if len(raw_numbers) < 4 or len(raw_numbers) % 2 != 0:
        return None

    amplitudes_all = []
    phases_all = []

    for i in range(0, len(raw_numbers), 2):
        imag = raw_numbers[i]
        real = raw_numbers[i + 1]

        amplitude = math.hypot(real, imag)
        phase = math.atan2(imag, real)

        amplitudes_all.append(amplitude)
        phases_all.append(phase)

    amplitudes = wybierz_podnosne(
        amplitudes_all,
        konfiguracja.ACTIVE_SUBCARRIERS
    )

    phases = wybierz_podnosne(
        phases_all,
        konfiguracja.ACTIVE_SUBCARRIERS
    )

    if not amplitudes:
        return None

    return {
        "timestamp": time.time(),
        "mac": mac,
        "rssi": rssi,

        # Liczba wszystkich surowych podnośnych,
        # a nie liczba podnośnych po filtracji.
        "n_subcarriers": len(raw_numbers) // 2,

        "amplitudes": amplitudes,
        "phases": phases,
        "raw_numbers": raw_numbers,
    }


def odczytaj_ramke_csi(ser):
    """Czyta port szeregowy do momentu otrzymania poprawnej ramki CSI."""
    raw_line = ser.readline()

    if not raw_line:
        return None

    linia = raw_line.decode("utf-8", errors="ignore")

    return parsuj_linie_csi(linia)


def zapisz_naglowek(writer):
    writer.writerow(CSV_HEADER)


def zapisz_ramke_csv(writer, ramka):
    """Zapisuje jedną ramkę CSI do CSV."""
    raw_csi = " ".join(
        str(x) for x in ramka["raw_numbers"]
    )

    writer.writerow([
        f"{ramka['timestamp']:.6f}",
        ramka["mac"],
        ramka["rssi"],
        ramka["n_subcarriers"],
        raw_csi,
    ])


def uruchom_odbiornik():
    """Uruchamia odbiór CSI przez UART i zapis danych do CSV."""
    ser = None
    plik_csv = None

    licznik = 0
    ostatni_wydruk = 0.0

    try:
        ser = otworz_port()

        print(f"Połączono z ESP32: {konfiguracja.PORT}")
        print(f"Prędkość transmisji: {konfiguracja.BAUD} Bd")

        if konfiguracja.SAVE_RAW_CSV:
            sciezka = konfiguracja.RAW_CSV_PATH

            plik_csv = open(
                sciezka,
                "a",
                newline="",
                encoding="utf-8"
            )

            writer = csv.writer(plik_csv)

            # Nagłówek tylko dla nowego lub pustego pliku.
            if plik_csv.tell() == 0:
                zapisz_naglowek(writer)
                plik_csv.flush()

            print(f"Zapis CSV: {sciezka}")
        else:
            writer = None
            print("Zapis CSV jest wyłączony.")

        print(
            "Filtr MAC:",
            konfiguracja.TX_MAC if konfiguracja.TX_MAC else "BRAK"
        )
        print("Odbieranie CSI. Ctrl+C kończy pracę.\n")

        while True:
            ramka = odczytaj_ramke_csi(ser)

            if ramka is None:
                continue

            licznik += 1

            if writer is not None:
                zapisz_ramke_csv(writer, ramka)

                # Dane są zabezpieczane na dysku na bieżąco.
                plik_csv.flush()

            teraz = time.perf_counter()

            if teraz - ostatni_wydruk >= konfiguracja.PRINT_INTERVAL_S:
                amp = [
                    round(x, 1)
                    for x in ramka["amplitudes"][:6]
                ]

                fazy = [
                    round(x, 2)
                    for x in ramka["phases"][:4]
                ]

                print(
                    f"#{licznik} | "
                    f"MAC: {ramka['mac']} | "
                    f"RSSI: {ramka['rssi']} dBm | "
                    f"Podnośne: {ramka['n_subcarriers']} | "
                    f"Amp: {amp} | "
                    f"Fazy: {fazy}"
                )

                ostatni_wydruk = teraz

    except KeyboardInterrupt:
        print("\nZatrzymano odbiór CSI.")

    except serial.SerialException as exc:
        print(f"Błąd portu szeregowego: {exc}")

    finally:
        if plik_csv is not None:
            plik_csv.close()
            print("Plik CSV został zamknięty.")

        if ser is not None and ser.is_open:
            ser.close()
            print("Port szeregowy został zamknięty.")

        print(f"Liczba odebranych ramek: {licznik}")


if __name__ == "__main__":
    uruchom_odbiornik()
