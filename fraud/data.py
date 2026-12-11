"""Loading, cleaning and splitting the ULB credit card dataset."""
from __future__ import annotations

import pandas as pd

from . import config

V_COLS = [f"V{i}" for i in range(1, 29)]
RAW_COLS = ["Time"] + V_COLS + ["Amount", "Class"]


def load_raw(path=config.DATA_CSV) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"{path} not found. Run  python scripts/download_data.py  first "
            "(or download creditcard.csv from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud "
            "and put it in the data/ folder).") from e
    missing = set(RAW_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {sorted(missing)}")
    return df[RAW_COLS]


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove exact duplicate rows, sort by time. Returns (clean df, info)."""
    n0 = len(df)
    df = df.drop_duplicates().sort_values("Time", kind="mergesort").reset_index(drop=True)
    info = {"rows_raw": n0, "duplicates_removed": n0 - len(df), "rows": len(df),
            "fraud": int(df.Class.sum()), "fraud_rate": float(df.Class.mean()),
            "missing_values": int(df.isna().sum().sum()), "hours": float(df.Time.max() / 3600)}
    return df, info


def time_split(df: pd.DataFrame, train_frac=config.TRAIN_FRAC, val_frac=config.VAL_FRAC):
    """Chronological split: past -> train, next -> validation, latest -> test."""
    i1 = int(len(df) * train_frac)
    i2 = int(len(df) * (train_frac + val_frac))
    return df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]
