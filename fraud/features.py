"""
Transaction velocity features for the ULB dataset.

The ULB data has no card or customer identifier, so velocity cannot be
measured per card. We measure it at the level of the whole transaction
STREAM instead: how many transactions, and how much money, passed through
the system in the last 1 minute, 10 minutes and 1 hour, and how unusual the
current amount is compared with the recent stream.

Every feature uses ONLY transactions strictly earlier than the current one
(same-second transactions are excluded), so nothing from the future leaks in
and the web app can compute the same values live.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WINDOWS = {"1min": 60, "10min": 600, "1h": 3600}

VELOCITY_FEATURES = [
    "Txn_Count_Last_1min", "Txn_Count_Last_10min", "Txn_Count_Last_1h",
    "Spend_Last_1min", "Spend_Last_10min", "Spend_Last_1h",
    "Avg_Amount_Last_1h", "Amount_Deviation_1h", "Amount_Ratio_1h",
    "Seconds_Since_Last_Txn", "Burst_Ratio",
]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Hour"] = (out["Time"] // 3600) % 24
    return out


def add_velocity_features(df: pd.DataFrame, time_col="Time", amt_col="Amount") -> pd.DataFrame:
    """Vectorised past-only rolling features over the transaction stream (O(n log n))."""
    out = df.copy()
    n = len(out)
    if n == 0:
        for c in VELOCITY_FEATURES:
            out[c] = []
        return out
    t = out[time_col].to_numpy(dtype=np.float64)
    a = out[amt_col].to_numpy(dtype=np.float64)
    order = np.argsort(t, kind="mergesort")
    ts, as_ = t[order], a[order]
    csum = np.concatenate([[0.0], np.cumsum(as_)])
    right = np.searchsorted(ts, ts, side="left")          # strictly earlier rows

    f = {}
    for name, w in WINDOWS.items():
        left = np.searchsorted(ts, ts - w, side="right")  # time > t - w
        f[f"Txn_Count_Last_{name}"] = (right - left).astype(np.float64)
        f[f"Spend_Last_{name}"] = csum[right] - csum[left]
    cnt1h = f["Txn_Count_Last_1h"]
    with np.errstate(invalid="ignore", divide="ignore"):
        avg = np.where(cnt1h > 0, f["Spend_Last_1h"] / np.maximum(cnt1h, 1), np.nan)
    f["Avg_Amount_Last_1h"] = avg
    f["Amount_Deviation_1h"] = np.where(cnt1h > 0, as_ - avg, 0.0)
    f["Amount_Ratio_1h"] = np.where(cnt1h > 0, (as_ + 1) / (np.nan_to_num(avg) + 1), 1.0)
    last = np.where(right > 0, ts[np.maximum(right - 1, 0)], np.nan)
    f["Seconds_Since_Last_Txn"] = np.where(right > 0, ts - last, np.nan)
    # activity in the last minute relative to the average minute of the last hour
    f["Burst_Ratio"] = (f["Txn_Count_Last_1min"] + 1) / (cnt1h / 60.0 + 1)

    inv = np.empty(n, dtype=np.int64)
    inv[order] = np.arange(n)
    for k, v in f.items():
        out[k] = np.asarray(v)[inv]
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    return add_velocity_features(add_time_features(df))
