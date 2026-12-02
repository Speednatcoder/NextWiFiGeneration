from pathlib import Path

# --- 1. ŚCIEŻKI I PLIKI (Osoba 1: I/O, kalibracja, wykresy) ---
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_IDLE_CSV = DATA_DIR / "default" / "idle.csv"
DEFAULT_MOTION_CSV = DATA_DIR / "default" / "motion.csv"
SESSIONS_DIR = DATA_DIR / "sessions"
PLOTS_DIR = BASE_DIR / "plots"

# --- 2. POŁĄCZENIE I PRÓBKOWANIE (Osoba 1) ---
SERIAL_PORT = "COM6"          # port szeregowy ESP32 RX (np. COM6 albo /dev/ttyUSB0)
BAUD_RATE = 115200
SAMPLE_RATE_HZ = 20.0         # szacowana częstotliwość ramek/s (do przeliczania sekund na próbki)

# --- 3. ODSZUMIANIE I CECHY (Osoba 2: DSP, PCA, wariancja) ---
HAMPEL_WINDOW = 5             # promień okna filtra Hampela (liczba próbek w jedną stronę)
HAMPEL_SIGMA = 3.0            # próg odchylenia dla wycinania spajków/outlierów
HIGHPASS_CUTOFF_HZ = 0.2      # odcięcie powolnego tła dla ruchu/obecności (nie stosować do oddechu)
PCA_COMPONENTS = 3            # liczba głównych składowych po kompresji PCA
VARIANCE_WINDOW_SEC = 1.0     # długość okna czasowego [s] do liczenia wariancji

# --- 4. DETEKCJA ZDARZEŃ (Osoba 3: obecność, upadek/szarpanina, oddech) ---
PRESENCE_VAR_THRESHOLD = 10.0 # próg wariancji: ktoś jest vs. pusto
SUDDEN_VAR_THRESHOLD = 15.5   # próg nagłego skoku wariancji (upadek / szarpanina)
BREATH_WINDOW_SEC = 13.0      # długość bufora [s] pod FFT i autokorelację oddechu
BREATH_BAND_HZ = (0.12, 0.5)   # szukane pasmo częstotliwości oddechu [Hz]
BREATH_AMP_THRESHOLD = 0.06   # minimalna amplituda piku FFT w paśmie oddechu
BREATH_REPEAT_THRESHOLD = 0.18  # minimalny współczynnik powtarzalności cyklu (autokorelacja)

# --- NADAJNIK (TX — ESP32 wysyłające ruch / pakiet CSI) ---
TX_SERIAL_PORT = "COM5"       # tylko jeśli flashujesz lub podglądasz logi z TX
TX_WIFI_SSID = "Dudki_budki"
TX_WIFI_CHANNEL = 6

# --- ODBIORNIK (RX — ESP32 odbierające CSI_DATA i gadające z Pythonem) ---
RX_SERIAL_PORT = "COM6"       # port z którego Python czyta strumień CSI_DATA
RX_BAUD_RATE = 115200
RX_WIFI_CHANNEL = 6           # ten sam kanał co TX, żeby w ogóle łapać ramki

# --- GEOMETRIA I KALIBRACJA STANOWISKA ---
TX_RX_DISTANCE_M = 2.0        # stała odległość między TX a RX [m] (do notatek / CSV / kalibracji)

# --- ZAPIS SUROWYCH DANYCH CSI ---
SAVE_RAW_CSV = True
RAW_CSV_PATH = DATA_DIR / "sessions" / "raw_csi.csv"

# Pusty tekst = odbieraj wszystkie nadajniki.
TX_MAC = "20:50:0d:8b:ff:24"

SERIAL_TIMEOUT_S = 0.25
PRINT_INTERVAL_S = 1.0

CALIBRATION_SCENARIO = "empty"
CALIBRATION_DURATION_S = 10

CALIBRATION_MIN_PACKETS = 40
CALIBRATION_MAX_CV = 0.20

AUTO_RECALIBRATION_ENABLED = False

CALIBRATION_DIR = DATA_DIR / "calibrations"
DEFAULT_CALIBRATION_FILE = CALIBRATION_DIR / "default_calibration.csv"
SESSION_CALIBRATION_FILE = CALIBRATION_DIR / "session_calibration.csv"
