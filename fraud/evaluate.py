"""Metrics for imbalanced classification, threshold tuning and latency."""
from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)


def best_threshold(y, p) -> tuple[float, float]:
    """Threshold that maximises F1 (use on VALIDATION data only)."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    i = int(np.nanargmax(f1))
    return float(thr[i]), float(f1[i])


def evaluate(y, p, thr: float) -> dict:
    yhat = (p >= thr).astype(int)
    cm = confusion_matrix(y, yhat, labels=[0, 1])
    return {"auprc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
            "precision": float(precision_score(y, yhat, zero_division=0)),
            "recall": float(recall_score(y, yhat)), "f1": float(f1_score(y, yhat)),
            "accuracy": float(accuracy_score(y, yhat)), "threshold": float(thr),
            "tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1])}


def latency_ms(fn, x1, n: int = 300) -> tuple[float, float]:
    """Median and 95th percentile time (ms) of fn(x1)."""
    for _ in range(20):
        fn(x1)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn(x1)
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts)), float(np.percentile(ts, 95))
