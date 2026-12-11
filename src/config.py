"""Projede ortak kullanılan sabitler (yollar, rastgelelik tohumu, sütun grupları)."""
from pathlib import Path

SEED = 42

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "outputs" / "figures"
TABLE_DIR = ROOT / "outputs" / "tables"

DATA_URL = ("https://archive.ics.uci.edu/static/public/296/"
            "diabetes+130-us+hospitals+for+years+1999-2008.zip")

# Ölüm veya hospis ile sonuçlanan yatışlar: bu hastaların yeniden yatışı beklenemez.
EXPIRED_OR_HOSPICE = [11, 13, 14, 19, 20, 21]

NUMERIC_COLS = [
    "age", "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency",
    "number_inpatient", "number_diagnoses",
]

# Çok sayıda kategorisi olan sütunlar için One-Hot yerine Target Encoding kullanıyoruz.
TARGET_ENC_COLS = [
    "discharge_disposition_id", "admission_source_id",
    "medical_specialty", "payer_code",
]
