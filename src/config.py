"""Ortak ayarlar: sınıflar, kanallar, yollar. Tüm betikler buradan okur."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA, RESULTS, FIGS, MODELS = (ROOT / d for d in ("data", "results", "report/figs", "models"))

PHASES = ["taxi", "takeoff", "initial_climb", "climb", "cruise", "descent", "approach", "landing"]
FAILURES = ["nominal", "engine_out", "thrust_loss", "fuel_leak", "pitot_block",
            "altimeter_drift", "icing", "hydraulic_degraded", "rudder_runaway"]

# Kokpitte / uçuş veri kaydedicide bulunabilecek 23 kanal (1 Hz).
CHANNELS = ["alt_ft", "radalt_ft", "cas_kt", "gs_kt", "vs_fpm", "pitch_deg", "roll_deg",
            "nx_g", "ny_g", "nz_g", "throttle", "n1_l", "n1_r", "ff_l_pph", "ff_r_pph",
            "fuel_l_lb", "fuel_r_lb", "fuel_c_lb", "flap", "gear",
            "elev_cmd", "ail_cmd", "rud_cmd"]

# Sensör gürültüsü (standart sapma), kanal sırasıyla. Bizim varsayımımızdır.
NOISE = [8, 3, 1.0, 1.0, 40, 0.10, 0.15, 0.004, 0.004, 0.01, 0.003, 0.3, 0.3, 40, 40,
         25, 25, 25, 0.0, 0.0, 0.004, 0.004, 0.004]

WINDOW = 30      # saniye
STRIDE = 5       # saniye
SEEDS = [0, 1, 2]
