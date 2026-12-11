"""Feature scaling fitted on the TRAINING period only and saved as JSON."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .data import V_COLS
from .features import VELOCITY_FEATURES

BASE_FEATURES = V_COLS + ["Amount", "Hour"]
LOG_COLS = {"Amount", "Txn_Count_Last_1min", "Txn_Count_Last_10min", "Txn_Count_Last_1h",
            "Spend_Last_1min", "Spend_Last_10min", "Spend_Last_1h", "Avg_Amount_Last_1h",
            "Seconds_Since_Last_Txn"}
SIGNED_LOG_COLS = {"Amount_Deviation_1h"}
RATIO_LOG_COLS = {"Amount_Ratio_1h", "Burst_Ratio"}


def _transform(s: pd.Series, col: str) -> pd.Series:
    s = s.astype("float64")
    if col in LOG_COLS:
        return np.log1p(s.clip(lower=0))
    if col in SIGNED_LOG_COLS:
        return np.sign(s) * np.log1p(np.abs(s))
    if col in RATIO_LOG_COLS:
        return np.log(s.clip(lower=1e-3))
    return s


class Preprocessor:
    """median fill -> log transforms -> standardisation, all with TRAIN statistics."""

    def __init__(self, use_velocity: bool = True):
        self.use_velocity = use_velocity
        self.params: dict = {}

    @property
    def columns(self):
        return BASE_FEATURES + (VELOCITY_FEATURES if self.use_velocity else [])

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        stats = {}
        for c in self.columns:
            raw = df[c].astype("float64")
            med = float(raw.median()) if raw.notna().any() else 0.0
            x = _transform(raw.fillna(med), c)
            sd = float(x.std())
            stats[c] = {"median": med, "mean": float(x.mean()), "std": sd if sd > 1e-9 else 1.0}
        self.params = {"use_velocity": self.use_velocity, "features": self.columns, "stats": stats}
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        cols = []
        for c in self.params["features"]:
            st = self.params["stats"][c]
            x = _transform(df[c].astype("float64").fillna(st["median"]), c)
            cols.append(((x - st["mean"]) / st["std"]).to_numpy())
        X = np.column_stack(cols).astype(np.float32)
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    def fit_transform(self, df):
        return self.fit(df).transform(df)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.params, f, indent=1)

    @classmethod
    def load(cls, path) -> "Preprocessor":
        with open(path) as f:
            p = json.load(f)
        obj = cls(use_velocity=p["use_velocity"])
        obj.params = p
        return obj
