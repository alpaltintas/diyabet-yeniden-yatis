"""Veriyi indirme, temizleme ve eğitim/test ayrımı."""
import io
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import config


def load_raw() -> pd.DataFrame:
    """data/diabetic_data.csv dosyasını okur; yoksa UCI'den indirir."""
    path = config.DATA_DIR / "diabetic_data.csv"
    if not path.exists():
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        print("Veri seti UCI'den indiriliyor...")
        with urllib.request.urlopen(config.DATA_URL) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        name = next(n for n in archive.namelist() if n.endswith("diabetic_data.csv"))
        path.write_bytes(archive.read(name))
    # Veride eksik değerler "?" ile gösteriliyor. "None" ise gerçek bir kategori
    # ("test yapılmadı"), bu yüzden pandas'ın onu NaN saymasını engelliyoruz.
    return pd.read_csv(path, na_values=["?", ""], keep_default_na=False, low_memory=False)


def icd9_group(code) -> str:
    """ICD-9 tanı kodunu ana hastalık grubuna çevirir (Strack ve ark., 2014)."""
    if pd.isna(code):
        return np.nan
    code = str(code)
    if code.startswith(("V", "E")):
        return "Other"
    value = float(code)
    whole = int(value)
    if whole == 250:
        return "Diabetes"
    if 390 <= whole <= 459 or whole == 785:
        return "Circulatory"
    if 460 <= whole <= 519 or whole == 786:
        return "Respiratory"
    if 520 <= whole <= 579 or whole == 787:
        return "Digestive"
    if 580 <= whole <= 629 or whole == 788:
        return "Genitourinary"
    if 800 <= whole <= 999:
        return "Injury"
    if 710 <= whole <= 739:
        return "Musculoskeletal"
    if 140 <= whole <= 239:
        return "Neoplasms"
    return "Other"


def clean(df: pd.DataFrame):
    """Satır bazlı (veriden istatistik öğrenmeyen) temizlik adımları.

    Dönüş: X (öznitelikler), y (30 gün içinde yeniden yatış), groups (hasta no).
    """
    df = df[~df["discharge_disposition_id"].isin(config.EXPIRED_OR_HOSPICE)]
    df = df[df["gender"].isin(["Male", "Female"])].reset_index(drop=True)

    y = (df["readmitted"] == "<30").astype(int)
    groups = df["patient_nbr"]
    X = df.drop(columns=["encounter_id", "patient_nbr", "readmitted"]).copy()

    # "[70-80)" -> 75 (aralığın orta noktası)
    X["age"] = X["age"].str.extract(r"\[(\d+)-").astype(int) + 5
    for col in ["diag_1", "diag_2", "diag_3"]:
        X[col] = X[col].map(icd9_group)

    # Kalan tüm kategorik sütunları (kimlik kodları dahil) metin tipine çeviriyoruz.
    for col in X.columns.difference(config.NUMERIC_COLS):
        values = X[col].astype(object)
        X[col] = values.where(values.isna(), values.astype(str)).astype(object)
    return X, y, groups


def split(X, y, groups):
    """Hasta bazlı, tabakalı %80 / %20 eğitim-test ayrımı.

    Aynı hastanın birden fazla yatışı olabildiği için bir hasta ya eğitimde
    ya testte yer alır; aksi halde veri sızıntısı olurdu.
    """
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=config.SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    return (X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx],
            groups.iloc[train_idx], groups.iloc[test_idx])


def uninformative_columns(X_train, max_missing=0.90, max_constant=0.999):
    """Neredeyse tamamen boş veya neredeyse sabit sütunlar (sadece eğitimden bulunur)."""
    drop = []
    for col in X_train.columns:
        if X_train[col].isna().mean() > max_missing:
            drop.append(col)
        elif X_train[col].value_counts(normalize=True, dropna=False).iloc[0] > max_constant:
            drop.append(col)
    return drop
