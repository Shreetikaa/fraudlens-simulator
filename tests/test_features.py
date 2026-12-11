"""Run with:  python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fraud.features import build_features          # noqa: E402
from fraud.preprocessing import Preprocessor       # noqa: E402


def _toy():
    rng = np.random.default_rng(0)
    t = np.sort(rng.integers(0, 20_000, 3000)).astype(float)
    d = pd.DataFrame({"Time": t, "Amount": rng.lognormal(3, 1, len(t)).round(2), "Class": 0})
    for i in range(1, 29):
        d[f"V{i}"] = rng.normal(size=len(t))
    return d


def test_velocity_matches_bruteforce():
    f = build_features(_toy())
    for i in np.random.default_rng(1).choice(len(f), 200, replace=False):
        r = f.iloc[i]
        for w, name in [(60, "1min"), (600, "10min"), (3600, "1h")]:
            prior = f[(f.Time < r.Time) & (f.Time > r.Time - w)]
            assert len(prior) == r[f"Txn_Count_Last_{name}"]
            assert np.isclose(prior.Amount.sum(), r[f"Spend_Last_{name}"])


def test_no_future_leakage():
    d = _toy()
    full = build_features(d)
    cut = build_features(d.iloc[:1500])          # remove the future
    cols = [c for c in cut.columns if c.startswith(("Txn_", "Spend_", "Avg_", "Seconds_"))]
    pd.testing.assert_frame_equal(full.iloc[:1500][cols].reset_index(drop=True), cut[cols].reset_index(drop=True))


def test_preprocessor_roundtrip(tmp_path):
    f = build_features(_toy())
    p = Preprocessor().fit(f)
    p.save(tmp_path / "p.json")
    q = Preprocessor.load(tmp_path / "p.json")
    X = q.transform(f)
    assert X.shape == (len(f), 41) and np.isfinite(X).all()
    assert np.allclose(X, p.transform(f))
