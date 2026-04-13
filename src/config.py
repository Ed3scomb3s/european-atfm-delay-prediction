from pathlib import Path
import datetime as dt

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"
TABLES = ROOT / "reports" / "tables"

TRAIN_START = dt.date(2022, 1, 1)
TRAIN_END   = dt.date(2024, 12, 31)
TEST_START  = dt.date(2025, 1, 1)
TEST_END    = dt.date(2026, 1, 31)   # latest OPDI v0.0.2 month (Jan 2026)

N_AIRPORTS = 40   # target between 30 and 50 — pick once, document
SEED = 42

# Populated by src/assemble_master.py on its first run — do not hand-edit.
# On reruns the script recomputes the threshold from the training window and
# asserts it matches this constant to 1e-9 (regression guard).
Y_TARGET_HIGH_THRESHOLD = 161.25
