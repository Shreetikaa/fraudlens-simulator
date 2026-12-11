"""
The full experiment, split into stages. `python -m fraud.train` runs them all;
the notebook runs them one per cell so every step can be inspected.
"""
from __future__ import annotations

import json
import os
import time
import warnings

warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
import numpy as np
import pandas as pd

if not os.environ.get("MPLBACKEND") and "ipykernel" not in __import__("sys").modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, precision_recall_curve

from . import config
from .data import clean, load_raw, time_split
from .evaluate import best_threshold, evaluate, latency_ms
from .features import VELOCITY_FEATURES, build_features
from .model import build_mlp
from .preprocessing import Preprocessor

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10})
BLUE, RED, ORANGE, GREY, GREEN = "#2F5D8C", "#C2412D", "#E08E2B", "#8C8C8C", "#4C9A6A"


def _save(fig, name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / name, bbox_inches="tight", dpi=150)
    return fig


class Experiment:
    """Holds data, models and results while the stages run."""

    def __init__(self, seeds=None, epochs=None, verbose=True):
        self.seeds = seeds or config.SEEDS
        self.epochs = epochs or config.EPOCHS
        self.verbose = verbose
        self.R: dict = {"config": {"seeds": self.seeds, "epochs_max": self.epochs,
                                   "batch": config.BATCH_SIZE, "patience": config.PATIENCE,
                                   "lr": config.LEARNING_RATE}}
        self.runs: dict = {}
        self.trees: dict = {}

    def log(self, *a):
        if self.verbose:
            print(*a, flush=True)

    # ------------------------------------------------------------------ 1
    def load(self, path=config.DATA_CSV):
        raw = load_raw(path)
        self.df, info = clean(raw)
        self.R["data"] = info
        self.log(f"Loaded {info['rows_raw']:,} rows | removed {info['duplicates_removed']:,} duplicates | "
                 f"{info['rows']:,} left, {info['fraud']} fraud ({info['fraud_rate']:.3%}) over {info['hours']:.0f} h")
        return self.df

    # ------------------------------------------------------------------ 2
    def eda(self):
        df = self.df
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        counts = df.Class.value_counts().sort_index()
        ax[0].bar(["Legitimate", "Fraud"], counts.values, color=[BLUE, RED]); ax[0].set_yscale("log")
        for i, v in enumerate(counts.values):
            ax[0].text(i, v, f"{v:,}", ha="center", va="bottom")
        ax[0].set_title("Class balance (log scale)")
        bins = np.linspace(0, np.log10(df.Amount.max() + 1), 50)
        for lab, col, name in [(0, BLUE, "Legitimate"), (1, RED, "Fraud")]:
            ax[1].hist(np.log10(df.loc[df.Class == lab, "Amount"] + 1), bins=bins, density=True, alpha=.6, color=col, label=name)
        ax[1].set_xlabel("log10(Amount + 1)"); ax[1].set_title("Transaction amount by class"); ax[1].legend()
        hr = df.assign(h=(df.Time // 3600).astype(int)).groupby("h").agg(n=("Class", "size"), fraud=("Class", "sum"))
        ax2 = ax[2].twinx()
        ax[2].bar(hr.index, hr.n, color=BLUE, alpha=.35, label="transactions / hour")
        ax2.plot(hr.index, hr.fraud / hr.n * 100, color=RED, marker="o", ms=3, label="fraud %")
        ax[2].set_xlabel("Hour since start (48 h)"); ax[2].set_ylabel("Transactions per hour"); ax2.set_ylabel("Fraud %", color=RED)
        ax2.spines["right"].set_visible(True)
        ax[2].set_title("Volume and fraud rate over time")
        plt.tight_layout(); _save(fig, "fig1_eda_overview.png")
        by_hod = df.assign(h=(df.Time // 3600) % 24).groupby("h").Class.mean() * 100
        a = df.Amount
        self.R["eda"] = {
            "amount_legit": {"median": float(a[df.Class == 0].median()), "mean": float(a[df.Class == 0].mean())},
            "amount_fraud": {"median": float(a[df.Class == 1].median()), "mean": float(a[df.Class == 1].mean())},
            "fraud_rate_by_hour_of_day_pct": {int(k): round(float(v), 4) for k, v in by_hod.items()},
            "peak_fraud_hour": int(by_hod.idxmax()), "peak_fraud_rate_pct": float(by_hod.max()),
            "txn_per_hour_min": int(hr.n.min()), "txn_per_hour_max": int(hr.n.max())}
        return fig

    # ------------------------------------------------------------------ 3
    def features(self):
        t0 = time.time()
        self.df = build_features(self.df)
        secs = time.time() - t0
        # brute-force check on random rows
        rng = np.random.default_rng(0); bad = 0
        for i in rng.choice(len(self.df), 300, replace=False):
            r = self.df.iloc[i]
            prior = self.df[(self.df.Time < r.Time) & (self.df.Time > r.Time - 600)]
            bad += (len(prior) != r.Txn_Count_Last_10min) + (not np.isclose(prior.Amount.sum(), r.Spend_Last_10min))
        self.R["features"] = {"seconds": secs, "bruteforce_mismatches": int(bad),
                              "velocity_features": VELOCITY_FEATURES}
        self.log(f"Velocity features in {secs:.2f}s, brute-force mismatches: {bad}")
        # how do velocity features relate to fraud?
        df = self.df
        fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
        q = pd.qcut(df["Txn_Count_Last_1min"], 5)
        q_labels = [f"{int(iv.left) + 1}-{int(iv.right)}" for iv in q.cat.categories]
        specs = [("Txn_Count_Last_1min", q.cat.rename_categories(q_labels), "quintiles of transactions in the previous minute"),
                 ("Amount_Ratio_1h", pd.cut(df["Amount_Ratio_1h"], [0, 0.1, 0.5, 2, 5, 1e9],
                                            labels=["<0.1x", "0.1-0.5x", "0.5-2x", "2-5x", ">5x"]), "amount vs. last-hour average"),
                 ("Hour", pd.cut(df["Hour"], [-1, 5, 11, 17, 23], labels=["0-5", "6-11", "12-17", "18-23"]), "hour of day (recording clock)")]
        vel = {}
        for a_, (col, b, xlabel) in zip(ax, specs):
            r = df.groupby(b, observed=True).Class.agg(["mean", "size", "sum"])
            a_.set_xlabel(xlabel)
            a_.bar(r.index.astype(str), r["mean"] * 100, color=RED)
            for k, (m, s) in enumerate(zip(r["mean"], r["size"])):
                a_.text(k, m * 100, f"n={s:,}", ha="center", va="bottom", fontsize=7)
            a_.set_title(f"Fraud rate by {col}"); a_.set_ylabel("Fraud %")
            vel[col] = {str(k): {"fraud_rate_pct": round(float(m) * 100, 4), "n": int(s), "fraud": int(f)}
                        for k, m, s, f in zip(r.index, r["mean"], r["size"], r["sum"])}
        plt.tight_layout(); _save(fig, "fig2_velocity_vs_fraud.png")
        corr = df[VELOCITY_FEATURES + ["Class"]].corr(method="spearman")["Class"].drop("Class")
        self.R["velocity_eda"] = vel
        self.R["velocity_spearman_with_class"] = {k: round(float(v), 4) for k, v in corr.items()}
        return fig

    # ------------------------------------------------------------------ 4
    def split(self):
        tr, va, te = time_split(self.df)
        self.train_df, self.val_df, self.test_df = tr, va, te
        self.R["split"] = {n: {"n": len(d), "fraud": int(d.Class.sum()), "fraud_rate": float(d.Class.mean()),
                               "hour_from": float(d.Time.min() / 3600), "hour_to": float(d.Time.max() / 3600)}
                           for n, d in [("train", tr), ("val", va), ("test", te)]}
        for n, s in self.R["split"].items():
            self.log(f"{n:5s}: {s['n']:7,} rows | {s['fraud']:3d} fraud ({s['fraud_rate']:.3%}) | hours {s['hour_from']:.1f}-{s['hour_to']:.1f}")
        self.y_tr, self.y_va, self.y_te = (d.Class.to_numpy() for d in (tr, va, te))
        self.pre = Preprocessor(True).fit(tr)
        self.pre_nv = Preprocessor(False).fit(tr)
        self.X = {k: self.pre.transform(d) for k, d in [("tr", tr), ("va", va), ("te", te)]}
        self.Xn = {k: self.pre_nv.transform(d) for k, d in [("tr", tr), ("va", va), ("te", te)]}
        neg, pos = np.bincount(self.y_tr)
        self.class_weight = {0: float((neg + pos) / (2 * neg)), 1: float((neg + pos) / (2 * pos))}
        self.R["n_features"] = {"with_velocity": self.X["tr"].shape[1], "without_velocity": self.Xn["tr"].shape[1]}
        self.R["class_weight"] = self.class_weight
        self.log(f"Features: {self.X['tr'].shape[1]} with velocity, {self.Xn['tr'].shape[1]} without | class weights {self.class_weight}")

    # ------------------------------------------------------------------ 5
    def _train_one(self, X, loss, seed):
        import tensorflow as tf
        from tensorflow import keras
        tf.get_logger().setLevel("ERROR")
        model = build_mlp(X["tr"].shape[1], loss=loss, seed=seed)
        cbs = [keras.callbacks.EarlyStopping(monitor="val_auprc", mode="max", patience=config.PATIENCE,
                                             restore_best_weights=True),
               keras.callbacks.ReduceLROnPlateau(monitor="val_auprc", mode="max", factor=0.5, patience=3, min_lr=1e-5)]
        t0 = time.time()
        h = model.fit(X["tr"], self.y_tr, validation_data=(X["va"], self.y_va), epochs=self.epochs,
                      batch_size=config.BATCH_SIZE, verbose=0, callbacks=cbs,
                      class_weight=self.class_weight if loss == "weighted_bce" else None)
        secs = time.time() - t0
        p_va = model.predict(X["va"], batch_size=16384, verbose=0).ravel()
        p_te = model.predict(X["te"], batch_size=16384, verbose=0).ravel()
        thr, _ = best_threshold(self.y_va, p_va)
        return {"seed": seed, "model": model, "epochs": len(h.history["loss"]),
                "best_epoch": int(np.argmax(h.history["val_auprc"])) + 1, "train_sec": secs,
                "history": {k: [float(v) for v in vs] for k, vs in h.history.items()},
                "val_auprc": float(average_precision_score(self.y_va, p_va)),
                "p_va": p_va, "p_te": p_te,
                "test": evaluate(self.y_te, p_te, thr), "test_at_0.5": evaluate(self.y_te, p_te, 0.5)}

    def run_mlp(self, name, loss, velocity=True):
        X = self.X if velocity else self.Xn
        self.runs[name] = []
        for s in self.seeds:
            r = self._train_one(X, loss, s)
            self.runs[name].append(r)
            t = r["test"]
            self.log(f"{name:18s} seed {s:4d}: {r['epochs']:2d} ep ({r['train_sec']:4.0f}s) | val AUPRC {r['val_auprc']:.4f} | "
                     f"TEST AUPRC {t['auprc']:.4f} F1 {t['f1']:.3f} P {t['precision']:.3f} R {t['recall']:.3f} thr {t['threshold']:.3f}")

    def mlp_experiments(self):
        self.run_mlp("MLP_weighted_BCE", "weighted_bce")
        self.run_mlp("MLP_focal", "focal")
        mv = {k: float(np.mean([r["val_auprc"] for r in self.runs[k]])) for k in ["MLP_weighted_BCE", "MLP_focal"]}
        self.best_name = max(mv, key=mv.get)
        self.best_loss = "focal" if self.best_name == "MLP_focal" else "weighted_bce"
        self.R["val_auprc_by_loss"] = mv
        self.R["chosen_loss"] = self.best_name
        self.log(f"Mean validation AUPRC {mv} -> chosen {self.best_name}")
        self.run_mlp("MLP_no_velocity", self.best_loss, velocity=False)
        return self.plot_learning_curves()

    def plot_learning_curves(self):
        fig, ax = plt.subplots(1, 3, figsize=(16, 4))
        for name, col in [("MLP_weighted_BCE", BLUE), ("MLP_focal", ORANGE)]:
            h = self.runs[name][0]["history"]
            ax[0 if name == "MLP_weighted_BCE" else 1].plot(h["loss"], color=col, label="train")
            ax[0 if name == "MLP_weighted_BCE" else 1].plot(h["val_loss"], "--", color=col, label="validation")
            ax[2].plot(h["val_auprc"], color=col, label=f"{name} (val)")
            ax[2].plot(h["auprc"], ":", color=col, label=f"{name} (train)")
        ax[0].set_title("Weighted BCE: loss"); ax[1].set_title("Focal loss: loss"); ax[2].set_title("AUPRC")
        for a in ax:
            a.set_xlabel("Epoch"); a.legend(fontsize=8)
        fig.suptitle(f"Learning curves (seed {self.seeds[0]})")
        plt.tight_layout(); return _save(fig, "fig3_learning_curves.png")

    # ------------------------------------------------------------------ 6
    def threshold_plot(self):
        best = max(self.runs[self.best_name], key=lambda r: r["val_auprc"])
        self.final = best
        prec, rec, thr = precision_recall_curve(self.y_va, best["p_va"])
        f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
        fig, ax = plt.subplots(figsize=(7.5, 4))
        ax.plot(thr, prec[:-1], color=BLUE, label="Precision"); ax.plot(thr, rec[:-1], color=ORANGE, label="Recall")
        ax.plot(thr, f1, color=RED, lw=2, label="F1")
        ax.axvline(best["test"]["threshold"], color="k", ls="--", label=f"chosen {best['test']['threshold']:.3f}")
        ax.axvline(0.5, color=GREY, ls=":", label="default 0.5")
        ax.set_xlabel("Decision threshold"); ax.set_title(f"Threshold optimisation on validation ({self.best_name}, seed {best['seed']})")
        ax.legend(fontsize=8); plt.tight_layout()
        return _save(fig, "fig4_threshold.png")

    # ------------------------------------------------------------------ 7
    def baselines(self):
        import lightgbm as lgb
        import xgboost as xgb
        neg, pos = np.bincount(self.y_tr); spw = neg / pos

        def fit_xgb(X, w):
            m = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=6, subsample=0.8,
                                  colsample_bytree=0.8, scale_pos_weight=w, eval_metric="aucpr",
                                  early_stopping_rounds=150, tree_method="hist", random_state=42, n_jobs=-1)
            return m.fit(X["tr"], self.y_tr, eval_set=[(X["va"], self.y_va)], verbose=False)

        def fit_lgb(X, w):
            m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=31, subsample=0.8,
                                   subsample_freq=1, colsample_bytree=0.8, scale_pos_weight=w,
                                   min_child_samples=50, random_state=42, n_jobs=-1, verbose=-1)
            return m.fit(X["tr"], self.y_tr, eval_set=[(X["va"], self.y_va)], eval_metric="average_precision",
                         callbacks=[lgb.early_stopping(150, verbose=False)])

        def fit_best(fit, X):
            """Pick scale_pos_weight from {1, 10, neg/pos} by VALIDATION AUPRC."""
            best = None
            for w in [1.0, 10.0, float(spw)]:
                m = fit(X, w)
                ap = average_precision_score(self.y_va, m.predict_proba(X["va"])[:, 1])
                if best is None or ap > best[1]:
                    best = (m, ap, w)
            return best[0], best[2]

        for name, fit, X in [("XGBoost", fit_xgb, self.X), ("LightGBM", fit_lgb, self.X),
                             ("XGBoost_no_velocity", fit_xgb, self.Xn)]:
            t0 = time.time(); m, w = fit_best(fit, X); secs = time.time() - t0
            p_va, p_te = m.predict_proba(X["va"])[:, 1], m.predict_proba(X["te"])[:, 1]
            thr, _ = best_threshold(self.y_va, p_va)
            self.trees[name] = {"model": m, "train_sec": secs, "p_te": p_te, "X": X, "scale_pos_weight": w,
                                "val_auprc": float(average_precision_score(self.y_va, p_va)),
                                "test": evaluate(self.y_te, p_te, thr)}
            t = self.trees[name]["test"]
            self.log(f"{name:20s} ({secs:4.0f}s) | val AUPRC {self.trees[name]['val_auprc']:.4f} | TEST AUPRC {t['auprc']:.4f} "
                     f"F1 {t['f1']:.3f} P {t['precision']:.3f} R {t['recall']:.3f} | scale_pos_weight {w:.0f}")

    # ------------------------------------------------------------------ 8
    def summarise(self):
        M = ["auprc", "roc_auc", "f1", "precision", "recall", "accuracy"]
        S, rows = {}, []
        for name, runs in self.runs.items():
            vals = {m: [r["test"][m] for r in runs] for m in M}
            S[name] = {"mean": {m: float(np.mean(v)) for m, v in vals.items()},
                       "std": {m: float(np.std(v, ddof=1)) for m, v in vals.items()},
                       "per_seed": [dict(r["test"], seed=r["seed"], epochs=r["epochs"], best_epoch=r["best_epoch"],
                                         train_sec=r["train_sec"], val_auprc=r["val_auprc"]) for r in runs],
                       "at_0.5_mean": {m: float(np.mean([r["test_at_0.5"][m] for r in runs])) for m in ["precision", "recall", "f1"]},
                       "train_sec_mean": float(np.mean([r["train_sec"] for r in runs])),
                       "epochs_mean": float(np.mean([r["epochs"] for r in runs]))}
            rows.append([name] + [f"{S[name]['mean'][m]:.4f} ± {S[name]['std'][m]:.4f}" for m in M])
        for name, t in self.trees.items():
            S[name] = {"mean": {m: t["test"][m] for m in M}, "std": None, "per_seed": [t["test"]],
                       "train_sec_mean": t["train_sec"], "scale_pos_weight": t["scale_pos_weight"]}
            rows.append([name] + [f"{t['test'][m]:.4f}" for m in M])
        self.R["summary"] = S
        self.R["test_random_baseline_auprc"] = float(self.y_te.mean())
        table = pd.DataFrame(rows, columns=["Model"] + [m.upper() for m in M]).set_index("Model")
        # figures: PR curves + bar, confusion matrices
        fig, ax = plt.subplots(1, 2, figsize=(14, 5))
        curves = [(n, self.runs[n][0]["p_te"]) for n in self.runs] + [(n, self.trees[n]["p_te"]) for n in self.trees]
        cols = [BLUE, ORANGE, GREY, GREEN, "#7A5BA6", "#BBBBBB"]
        for (n, p), c in zip(curves, cols):
            pr, rc, _ = precision_recall_curve(self.y_te, p)
            ax[0].plot(rc, pr, color=c, label=f"{n} (AP {average_precision_score(self.y_te, p):.3f})")
        ax[0].axhline(self.y_te.mean(), color="k", ls=":", lw=1, label=f"random ({self.y_te.mean():.4f})")
        ax[0].set_xlabel("Recall"); ax[0].set_ylabel("Precision"); ax[0].set_title(f"Test precision-recall curves (seed {self.seeds[0]})")
        ax[0].legend(fontsize=8, loc="lower left")
        names = list(S)
        means = [S[n]["mean"]["auprc"] for n in names]
        errs = [S[n]["std"]["auprc"] if S[n]["std"] else 0 for n in names]
        ax[1].barh(names, means, xerr=errs, color=cols[:len(names)], capsize=4)
        for i, v in enumerate(means):
            ax[1].text(v + 0.01, i, f"{v:.3f}", va="center")
        ax[1].set_xlim(0, 1); ax[1].invert_yaxis()
        ax[1].set_xlabel(f"Test AUPRC (MLPs: mean ± SD, {len(self.seeds)} seeds)"); ax[1].set_title("Model comparison")
        plt.tight_layout(); _save(fig, "fig5_pr_curves_comparison.png")

        best_tree = max(["XGBoost", "LightGBM"], key=lambda n: self.trees[n]["val_auprc"])
        self.R["best_tree"] = best_tree
        fig2, ax2 = plt.subplots(1, 2, figsize=(10, 4))
        for a, (title, t) in zip(ax2, [(f"{self.best_name} (seed {self.final['seed']})", self.final["test"]),
                                       (best_tree, self.trees[best_tree]["test"])]):
            cm = np.array([[t["tn"], t["fp"]], [t["fn"], t["tp"]]])
            a.imshow(np.log1p(cm), cmap="Blues")
            for i in range(2):
                for j in range(2):
                    a.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=14,
                           color="white" if np.log1p(cm[i, j]) > np.log1p(cm.max()) / 2 else "black")
            a.set_xticks([0, 1], ["Pred. legit", "Pred. fraud"]); a.set_yticks([0, 1], ["Actual legit", "Actual fraud"])
            a.set_title(f"{title}\nthreshold {t['threshold']:.3f}")
        plt.tight_layout(); _save(fig2, "fig6_confusion_matrices.png")
        return table

    # ------------------------------------------------------------------ 9
    def timing(self):
        import tensorflow as tf
        X1 = self.X["te"][:1]; XB = self.X["te"]
        mlp = self.final["model"]
        f = tf.function(lambda x: mlp(x, training=False))
        L = {}
        med, p95 = latency_ms(lambda x: f(tf.constant(x)).numpy(), X1)
        t0 = time.perf_counter(); mlp.predict(XB, batch_size=16384, verbose=0)
        L["MLP"] = {"single_ms_median": med, "single_ms_p95": p95, "batch_tx_per_sec": len(XB) / (time.perf_counter() - t0)}
        for n in ["XGBoost", "LightGBM"]:
            m = self.trees[n]["model"]
            med, p95 = latency_ms(lambda x: m.predict_proba(x), X1)
            t0 = time.perf_counter(); m.predict_proba(XB)
            L[n] = {"single_ms_median": med, "single_ms_p95": p95, "batch_tx_per_sec": len(XB) / (time.perf_counter() - t0)}
        raw = self.df[["Time", "Amount"]].iloc[-5000:]
        t0 = time.perf_counter(); build_features(raw); L["velocity_ms_per_5000"] = (time.perf_counter() - t0) * 1000
        self.R["latency"] = L
        return pd.DataFrame({k: v for k, v in L.items() if isinstance(v, dict)}).T.round(3)

    # ------------------------------------------------------------------ 10
    def export(self):
        md = config.MODELS_DIR; md.mkdir(parents=True, exist_ok=True)
        self.final["model"].save(md / "fraud_mlp.keras")
        from .numpy_mlp import export_weights
        export_weights(self.final["model"], md / "mlp_weights.npz")   # used by the web app (no TensorFlow)
        self.pre.save(md / "preprocessor.json")
        cfg = {"model_name": self.best_name, "loss": self.best_loss, "seed": self.final["seed"],
               "threshold": self.final["test"]["threshold"], "features": self.pre.params["features"],
               "n_params": int(self.final["model"].count_params()), "test_metrics": self.final["test"],
               "test_hours": [self.R["split"]["test"]["hour_from"], self.R["split"]["test"]["hour_to"]],
               "n_test": len(self.test_df),
               "trained_on": time.strftime("%Y-%m-%d %H:%M"), "dataset": "ULB Credit Card Fraud (Kaggle mlg-ulb/creditcardfraud)"}
        with open(md / "model_config.json", "w") as f:
            json.dump(cfg, f, indent=1)
        # transaction stream for the web app: the test period + the hour before it (for velocity history)
        t_start = self.test_df.Time.min()
        stream = self.df[self.df.Time >= t_start - 3600][["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]]
        stream.to_parquet(md / "app_stream.parquet", index=False)
        self.R["final_model"] = cfg
        self.R["n_params"] = cfg["n_params"]
        self.R["learning_curves_seed0"] = {n: self.runs[n][0]["history"] for n in self.runs}
        config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(config.REPORTS_DIR / "results.json", "w") as f:
            json.dump(self.R, f, indent=1, default=float)
        self.log(f"Saved model, preprocessor, config and app stream to {md}; results to reports/results.json")

    def run_all(self):
        self.load(); self.eda(); self.features(); self.split(); self.mlp_experiments()
        self.threshold_plot(); self.baselines(); table = self.summarise(); lat = self.timing(); self.export()
        print("\n", table.to_string(), "\n\n", lat.to_string())
        return table
