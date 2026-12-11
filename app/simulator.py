"""
FraudLens Simulator page: three ways to play with the trained network.

1. Transaction builder  - set every input of one payment yourself and watch the risk.
2. Stream replay        - replay the unseen test window payment by payment, live.
3. Attack scenarios     - inject a synthetic fraud attack into the real stream.

Everything is scored by the same NumPy network and the same preprocessing as the
rest of the app. Nothing here changes the model; it only feeds it different inputs.
"""
from __future__ import annotations

import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from fraud.data import V_COLS
from fraud.features import build_features

# ------------------------------------------------------------------ helpers
TYPICAL = dict(amount=17.5, hour=14, n1=125, n10=1280, n60=7700, avg=75.0, gap=1.0)

PRESETS = {
    "Typical shopper": dict(sig=0, amount=24.0, hour=14, n1=125, n10=1280, n60=7700, avg=75.0, gap=1.0),
    "Card test": dict(sig=100, amount=0.01, hour=21, n1=110, n10=1150, n60=7000, avg=80.0, gap=1.0),
    "Big theft": dict(sig=80, amount=1800.0, hour=19, n1=120, n10=1250, n60=7500, avg=75.0, gap=1.0),
    "Disguised fraud": dict(sig=10, amount=0.01, hour=3, n1=20, n10=200, n60=1500, avg=80.0, gap=6.0),
}

SCENARIOS = {
    "Card testing": dict(
        n=12, span=90, lo=0.01, hi=2.0, night=False,
        text="A fraudster checks a stolen card with a run of tiny payments (cents to €2) within about 90 seconds, "
             "before spending big."),
    "Rapid-fire spending": dict(
        n=25, span=120, lo=20.0, hi=200.0, night=False,
        text="Many medium purchases in two minutes, the kind of burst velocity features were designed to notice."),
    "Big-ticket theft": dict(
        n=3, span=600, lo=800.0, hi=3000.0, night=False,
        text="A few very large payments spread over ten minutes, far above the stream's average amount."),
    "Night-time raid": dict(
        n=8, span=300, lo=50.0, hi=500.0, night=True,
        text="Payments at 03:00 while normal traffic is quiet. The background stream is thinned to 25% "
             "to mimic night-time volume."),
}


def _row(ns, v, amount, hour, n1, n10, n60, avg, gap):
    """Build one model-ready row directly from the inputs a user controls."""
    n10, n60 = max(n10, n1), max(n60, n10, n1)
    r = {c: float(x) for c, x in zip(V_COLS, v)}
    r.update(Time=hour * 3600.0, Amount=amount, Hour=float(hour),
             Txn_Count_Last_1min=n1, Txn_Count_Last_10min=n10, Txn_Count_Last_1h=n60,
             Spend_Last_1min=n1 * avg, Spend_Last_10min=n10 * avg, Spend_Last_1h=n60 * avg,
             Avg_Amount_Last_1h=avg if n60 else np.nan,
             Amount_Deviation_1h=amount - avg if n60 else 0.0,
             Amount_Ratio_1h=(amount + 1) / (avg + 1) if n60 else 1.0,
             Seconds_Since_Last_Txn=gap,
             Burst_Ratio=(n1 + 1) / (n60 / 60 + 1))
    return r


def _score(ns, rows):
    df = pd.DataFrame(rows)
    return ns.model.predict(ns.pre.transform(df))


def _kpis(ns, items, small=True):
    cols = st.columns(len(items))
    for c, it in zip(cols, items):
        l, v = it[0], it[1]
        d = f"<div class='d'>{it[2]}</div>" if len(it) > 2 else ""
        c.markdown(f"<div class='kpi{' sm' if small else ''}'><div class='l'>{l}</div><div class='v'>{v}</div>{d}</div>",
                   unsafe_allow_html=True)


# ------------------------------------------------------------------ page
def render(ns):
    st.markdown("## FraudLens Simulator")
    st.markdown("<span class='sub'>Build your own payments, challenge the model, replay the test window live, "
                "launch a fraud attack, or price the model's mistakes in euros.</span>", unsafe_allow_html=True)
    s = ns.stream
    legit_v = s.loc[s.Class == 0, V_COLS].to_numpy()
    fraud_v = s.loc[s.Class == 1, V_COLS].to_numpy()
    g_med, f_med = np.median(legit_v, axis=0), np.median(fraud_v, axis=0)
    ns.g_med, ns.f_med, ns.legit_v, ns.fraud_v = g_med, f_med, legit_v, fraud_v

    t1, t2, t3, t4, t5 = st.tabs(["🎛️  Transaction builder", "🕵️  You vs the model", "📡  Stream replay",
                                  "🚨  Attack scenarios", "💶  Cost calculator"])
    with t1:
        _builder(ns)
    with t2:
        _game(ns)
    with t3:
        _replay(ns)
    with t4:
        _attacks(ns)
    with t5:
        _costs(ns)


# ================================================================== 1. BUILDER
def _apply_preset(name):
    for k, v in PRESETS[name].items():
        st.session_state[f"sim_{k}"] = v


def _builder(ns):
    if "sim_sig" not in st.session_state:
        _apply_preset("Typical shopper")
    st.markdown("<span class='sub'>Build one payment from scratch. Start from a preset, then move any control.</span>",
                unsafe_allow_html=True)
    pc = st.columns(len(PRESETS))
    for c, name in zip(pc, PRESETS):
        c.button(name, key=f"preset_{name}", width="stretch", on_click=_apply_preset, args=(name,))

    left, right = st.columns([1.05, 1], gap="large")
    with left:
        st.markdown("#### Inputs")
        sig = st.slider("Bank signals (V1–V28): how fraud-like?", 0, 100, key="sim_sig", format="%d%%",
                        help="0% = the median genuine payment's 28 anonymised bank features, 100% = the median "
                             "fraud's. In between is a straight blend of the two.")
        a, b = st.columns(2)
        amount = a.number_input("Amount (€)", 0.0, 25000.0, key="sim_amount", step=10.0)
        hour = b.slider("Hour of day", 0, 23, key="sim_hour")
        st.markdown("<div class='sub' style='margin-top:6px'>Recent activity in the payment stream (velocity)</div>",
                    unsafe_allow_html=True)
        a, b, c = st.columns(3)
        n1 = a.number_input("Payments, last 1 min", 0, 2000, key="sim_n1", step=10)
        n10 = b.number_input("Last 10 min", 0, 20000, key="sim_n10", step=50)
        n60 = c.number_input("Last 1 hour", 0, 100000, key="sim_n60", step=500)
        a, b = st.columns(2)
        avg = a.number_input("Average amount, last hour (€)", 0.0, 5000.0, key="sim_avg", step=5.0)
        gap = b.number_input("Seconds since previous payment", 0.0, 3600.0, key="sim_gap", step=1.0)
        if n10 < n1 or n60 < n10:
            st.caption("Counts are nested (1 min ⊂ 10 min ⊂ 1 h), so larger windows are raised to at least the "
                       "smaller ones when scoring.")

    w = sig / 100
    v = (1 - w) * ns.g_med + w * ns.f_med
    cur = _row(ns, v, amount, hour, n1, n10, n60, avg, gap)
    X1 = ns.pre.transform(pd.DataFrame([cur]))
    t0 = time.perf_counter()
    p = float(ns.model.predict(X1)[0])
    ms = (time.perf_counter() - t0) * 1000
    lvl = ns.level_of(p)
    label, col, action = ns.LEVELS[lvl]

    with right:
        st.markdown("#### Model output")
        st.markdown(f"<div class='panel' style='border-color:{col}66'>{ns.gauge(p, col)}"
                    f"<div style='text-align:center;margin-top:4px'>{ns.tag(lvl)}</div>"
                    f"<div style='text-align:center;color:{ns.MUTED};font-size:14px;margin-top:8px'>{action}</div>"
                    f"<div style='text-align:center;color:{ns.MUTED};font-size:12px;margin-top:6px' class='mono'>"
                    f"scored in {ms:.2f} ms · alert ≥ {ns.THR:.3f} · review ≥ {ns.THR / 2:.3f}</div></div>",
                    unsafe_allow_html=True)

        # what-if: reset one group of inputs to "typical" and see how much the risk moves
        T = TYPICAL
        alts = {
            "Bank signals": _row(ns, ns.g_med, amount, hour, n1, n10, n60, avg, gap),
            "Amount": _row(ns, v, T["amount"], hour, n1, n10, n60, avg, gap),
            "Hour": _row(ns, v, amount, T["hour"], n1, n10, n60, avg, gap),
            "Velocity": _row(ns, v, amount, hour, T["n1"], T["n10"], T["n60"], T["avg"], T["gap"]),
        }
        ps = _score(ns, list(alts.values()))
        eff = (p - ps) * 100
        top = max(float(np.abs(eff).max()), 1.0)
        html = ("<div class='sub' style='margin-top:14px;margin-bottom:6px'>How much each input group moves the risk "
                "(vs. setting that group to a typical value)</div>")
        for name_, e_ in zip(alts, eff):
            c_ = ns.CORAL if e_ >= 0 else ns.TEAL
            w_ = abs(e_) / top * 50
            bar = (f"<div style='position:absolute;top:3px;bottom:3px;border-radius:4px;background:{c_};"
                   f"{'left:50%' if e_ >= 0 else 'right:50%'};width:{w_:.1f}%'></div>")
            html += (f"<div style='display:flex;align-items:center;gap:10px;margin:5px 0;font-size:13.5px'>"
                     f"<span style='width:96px;color:{ns.MUTED}'>{name_}</span>"
                     f"<span style='flex:1;position:relative;height:22px;background:#16223B;border-radius:6px'>"
                     f"<span style='position:absolute;left:50%;top:0;bottom:0;width:1px;background:#24314F'></span>{bar}</span>"
                     f"<span class='mono' style='width:84px;white-space:nowrap;text-align:right;color:{c_}'>{e_:+.1f} pp</span></div>")
        html += (f"<div class='sub' style='font-size:12px'><span style='color:{ns.CORAL}'>■</span> raises risk &nbsp; "
                 f"<span style='color:{ns.TEAL}'>■</span> lowers risk · pp = percentage points</div>")
        st.markdown(html, unsafe_allow_html=True)

    st.markdown("#### Risk across amounts, everything else as set above")
    grid = np.unique(np.round(np.geomspace(0.01, 10000, 90), 2))
    pr = _score(ns, [_row(ns, v, x, hour, n1, n10, n60, avg, gap) for x in grid])
    curve = pd.DataFrame({"amount": grid, "risk": pr})
    line = alt.Chart(curve).mark_line(color=ns.TEAL, strokeWidth=2.5).encode(
        x=alt.X("amount:Q", scale=alt.Scale(type="log"), title="amount (€, log scale)",
              axis=alt.Axis(grid=False, values=[0.01, 0.1, 1, 10, 100, 1000, 10000])),
        y=alt.Y("risk:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title="fraud risk"),
        tooltip=[alt.Tooltip("amount:Q", format=",.2f"), alt.Tooltip("risk:Q", format=".1%")])
    rules = alt.Chart(pd.DataFrame({"y": [ns.THR, ns.THR / 2], "c": ["alert", "review"]})).mark_rule(
        strokeDash=[5, 4]).encode(y="y:Q", color=alt.Color("c:N", scale=alt.Scale(domain=["alert", "review"],
                                                                                  range=[ns.CORAL, ns.AMBER]),
                                                           legend=alt.Legend(orient="bottom", title=None)))
    dot = alt.Chart(pd.DataFrame({"amount": [max(amount, 0.01)], "risk": [p]})).mark_circle(
        size=160, color=ns.TEXT).encode(x="amount:Q", y="risk:Q")
    st.altair_chart(ns.styled((line + rules + dot).properties(height=260)), width="stretch")
    st.caption("White dot: your payment. Lines: the alert and review thresholds. The network sees the amount after a "
               "log transform, so the curve is drawn on a log scale.")


# ================================================================== 2. REPLAY
def _replay(ns):
    st.markdown("<span class='sub'>Replays the unseen test window. Each payment is scored by the network the moment "
                "it arrives, and the counters compare each decision with the truth.</span>", unsafe_allow_html=True)
    test = ns.test
    c = st.columns([1.3, 1, 1, 1])
    start_mode = c[0].selectbox("Start", ["Just before a fraud", "Start of the test window", "Random moment"])
    n = c[1].select_slider("Payments to replay", [100, 250, 500, 1000, 2500, 5000], value=500)
    speed = c[2].select_slider("Speed", ["Slow", "Normal", "Fast", "Instant"], value="Normal")
    thr = c[3].slider("Alert threshold", 0.05, 0.95, float(round(ns.THR, 2)), 0.01, key="rep_thr")

    if st.button("▶  Run replay", type="primary"):
        idx = test.index.to_numpy()
        if start_mode == "Just before a fraud":
            fr = ns.fraud_idx
            k = int(np.random.default_rng().integers(len(fr)))
            pos = max(int(np.searchsorted(idx, fr[k])) - n // 3, 0)
        elif start_mode == "Random moment":
            pos = int(np.random.default_rng().integers(0, max(len(idx) - n, 1)))
        else:
            pos = 0
        chunk = test.iloc[pos: pos + n]
        feats = chunk.drop(columns=["risk"], errors="ignore")
        X = ns.pre.transform(feats)
        y = chunk.Class.to_numpy().astype(int)
        amt, tt = chunk.Amount.to_numpy(), chunk.Time.to_numpy()

        frames = 60 if speed != "Instant" else 1
        step = max(1, int(np.ceil(len(chunk) / frames)))
        pause = {"Slow": 0.25, "Normal": 0.08, "Fast": 0.02, "Instant": 0}[speed]

        kpi_ph = st.empty()
        st.write("")
        body = st.container()
        with body:
            l, r = st.columns([1, 1.7], gap="medium")
            feed_ph, chart_ph = l.empty(), r.empty()
        probs = np.empty(0)
        ms_total = 0.0
        for e in range(step, len(chunk) + step, step):
            e = min(e, len(chunk))
            t0 = time.perf_counter()
            probs = np.concatenate([probs, ns.model.predict(X[len(probs):e])])
            ms_total += (time.perf_counter() - t0) * 1000
            flag = probs >= thr
            yy = y[:e]
            tp, fp = int((flag & (yy == 1)).sum()), int((flag & (yy == 0)).sum())
            fn = int(((~flag) & (yy == 1)).sum())
            rev = int(((probs >= thr / 2) & ~flag).sum())
            with kpi_ph.container():
                _kpis(ns, [("Processed", f"{e:,}/{len(chunk):,}", f"{ms_total / e:.3f} ms per payment"),
                           ("Fraud alerts", f"{int(flag.sum())}", f"{rev} sent to review"),
                           ("Frauds caught", f"{tp}/{tp + fn}", "real frauds so far"),
                           ("False alarms", f"{fp}", "genuine payments flagged")])
            rows = ""
            for j in range(e - 1, max(e - 9, -1), -1):
                lv = "HIGH" if probs[j] >= thr else ("MEDIUM" if probs[j] >= thr / 2 else "LOW")
                truth = (f"<span class='tag' style='color:{ns.CORAL};border:1px solid {ns.CORAL}55'>real fraud</span>"
                         if y[j] else "")
                rows += (f"<div class='feed-row'><span class='mono' style='color:{ns.MUTED}'>{ns.clock(tt[j])[3:]}</span>"
                         f"<span class='mono'>€{amt[j]:,.2f}</span>{truth}{ns.tag(lv)}</div>")
            feed_ph.markdown(rows, unsafe_allow_html=True)
            dfp = pd.DataFrame({"payment #": np.arange(1, e + 1), "risk": probs,
                                "truth": np.where(yy == 1, "fraud", "genuine")})
            pts = alt.Chart(dfp).mark_circle(opacity=.85).encode(
                x=alt.X("payment #:Q", scale=alt.Scale(domain=[1, len(chunk)])),
                y=alt.Y("risk:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title="fraud risk"),
                color=alt.Color("truth:N", scale=alt.Scale(domain=["genuine", "fraud"], range=[ns.TEAL, ns.CORAL]),
                                legend=alt.Legend(orient="bottom", title=None)),
                size=alt.condition(alt.datum.truth == "fraud", alt.value(150), alt.value(14)))
            rule = alt.Chart(pd.DataFrame({"y": [thr]})).mark_rule(color=ns.AMBER, strokeDash=[5, 4]).encode(y=alt.Y("y:Q", title="fraud risk"))
            chart_ph.altair_chart(ns.styled((pts + rule).properties(height=330)), width="stretch")
            if pause:
                time.sleep(pause)
        st.session_state.rep_res = dict(idx=chunk.index.to_numpy(), probs=probs, thr=thr, ms=ms_total / len(chunk))
        st.session_state.pop("rep_chart", None)
        st.rerun()
    _replay_result(ns)


def _replay_result(ns):
    res = st.session_state.get("rep_res")
    if res is None:
        st.info("Choose the settings and press **Run replay**. Amber line in the chart: the alert threshold. "
                "Big coral dots are real frauds: above the line means caught. After the replay, click any dot "
                "to inspect that payment.")
        return
    ch = ns.stream.loc[res["idx"]]
    probs, thr = res["probs"], res["thr"]
    y = ch.Class.to_numpy().astype(int)
    flag = probs >= thr
    tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
    fn = int(((~flag) & (y == 1)).sum())
    rev = int(((probs >= thr / 2) & ~flag).sum())
    _kpis(ns, [("Processed", f"{len(ch):,}", f"{res['ms']:.3f} ms per payment"),
               ("Fraud alerts", f"{int(flag.sum())}", f"{rev} sent to review"),
               ("Frauds caught", f"{tp}/{tp + fn}", "real frauds in this stretch"),
               ("False alarms", f"{fp}", "genuine payments flagged")])
    st.write("")
    dfp = pd.DataFrame({"n": np.arange(1, len(ch) + 1), "risk": probs, "amount": ch.Amount.to_numpy(),
                        "truth": np.where(y == 1, "fraud", "genuine"), "sz": np.where(y == 1, 150, 16)})
    sel = alt.selection_point(name="pick", fields=["n"], on="click", nearest=True, empty=False)
    pts = alt.Chart(dfp).mark_circle().encode(
        x=alt.X("n:Q", title="payment #", scale=alt.Scale(domain=[1, len(ch)])),
        y=alt.Y("risk:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title="fraud risk"),
        color=alt.Color("truth:N", scale=alt.Scale(domain=["genuine", "fraud"], range=[ns.TEAL, ns.CORAL]),
                        legend=alt.Legend(orient="bottom", title=None)),
        size=alt.condition(sel, alt.value(420), alt.Size("sz:Q", scale=None, legend=None)),
        opacity=alt.condition(sel, alt.value(1), alt.value(.8)),
        tooltip=[alt.Tooltip("n:Q", title="payment #"), alt.Tooltip("amount:Q", format=",.2f"),
                 alt.Tooltip("risk:Q", format=".1%"), "truth"]).add_params(sel)
    rule = alt.Chart(pd.DataFrame({"y": [thr]})).mark_rule(color=ns.AMBER, strokeDash=[5, 4]).encode(
        y=alt.Y("y:Q", title="fraud risk"))
    left, right = st.columns([1.7, 1], gap="medium")
    with left:
        ev = st.altair_chart(ns.styled((pts + rule).properties(height=360)), width="stretch",
                             on_select="rerun", selection_mode="pick", key="rep_chart")
        st.caption("Click any dot to inspect that payment. Amber line: alert threshold.")
    picked = None
    try:
        got = ev.selection.get("pick") or []
        if got:
            picked = int(got[0]["n"]) - 1
    except (AttributeError, KeyError, TypeError, IndexError):
        picked = None
    if picked is None:
        picked = int(np.flatnonzero(y == 1)[0]) if (y == 1).any() else int(np.argmax(probs))
    r, p = ch.iloc[picked], float(probs[picked])
    lvl = "HIGH" if p >= thr else ("MEDIUM" if p >= thr / 2 else "LOW")
    label, col, action = ns.LEVELS[lvl]
    with right:
        st.markdown(f"#### Payment #{picked + 1}")
        verdict = ""
        if (p >= thr) == bool(r.Class):
            verdict = f"<div style='color:{ns.GREEN};font-weight:600;margin-top:6px'>✓ Model is right</div>"
        else:
            verdict = (f"<div style='color:{ns.CORAL};font-weight:600;margin-top:6px'>✗ "
                       f"{'Missed fraud' if r.Class == 1 else 'False alarm'}</div>")
        st.markdown(
            f"<div class='panel' style='border-color:{col}66'>{ns.gauge(p, col)}"
            f"<div style='text-align:center'>{ns.tag(lvl)}</div>"
            f"<div style='text-align:center;font-size:14px;color:{ns.MUTED};margin-top:6px'>"
            f"Truth: <b style='color:{ns.TEXT}'>{'fraud' if r.Class == 1 else 'genuine'}</b>{verdict}</div>"
            f"<div class='mono' style='font-size:13px;color:{ns.MUTED};margin-top:12px;line-height:1.8'>"
            f"time {ns.clock(r.Time)}<br>amount €{r.Amount:,.2f}<br>"
            f"payments in last minute {int(r.Txn_Count_Last_1min)}<br>"
            f"amount ÷ hour average {r.Amount_Ratio_1h:.2f}<br>"
            f"seconds since previous {r.Seconds_Since_Last_Txn:.0f}</div></div>", unsafe_allow_html=True)
    if (y == 1).sum() == 0:
        st.info("No real frauds in this stretch. Try “Just before a fraud”.")
    else:
        st.success(f"Replay finished: **{tp} of {tp + fn}** frauds caught, **{fp}** false alarm(s), "
                   f"{rev} payment(s) sent to review, at threshold {thr:.2f}.")


# ================================================================== 3. ATTACKS
def _inject(ns, sc, n, span, lo, hi, t_start, vpool, seed):
    rng = np.random.default_rng(seed)
    s = ns.stream
    bg = s[(s.Time > t_start - 3700) & (s.Time <= t_start + span + 5)][["Time"] + V_COLS + ["Amount", "Class"]].copy()
    if sc["night"]:
        bg = bg.sample(frac=0.25, random_state=seed)
    times = np.sort(np.round(t_start + rng.uniform(0, span, n)))
    amts = np.round(np.exp(rng.uniform(np.log(lo), np.log(hi), n)), 2)
    vv = vpool[rng.integers(0, len(vpool), n)]
    atk = pd.DataFrame(vv, columns=V_COLS)
    atk["Time"], atk["Amount"], atk["Class"] = times, amts, 1
    bg["_atk"], atk["_atk"] = False, True
    allr = pd.concat([bg, atk[bg.columns]], ignore_index=True)
    f = build_features(allr)
    if sc["night"]:
        f["Hour"] = 3.0
    fa = f[f._atk].sort_values("Time")
    p = ns.model.predict(ns.pre.transform(fa))
    return fa.assign(risk=p), f[~f._atk & (f.Time >= t_start - 600)]


def _attacks(ns):
    st.markdown("<span class='sub'>Inject a made-up fraud attack into the real test stream, recompute every velocity "
                "feature, and score each attack payment.</span>", unsafe_allow_html=True)
    c = st.columns([1.2, 2])
    name = c[0].radio("Scenario", list(SCENARIOS), key="atk_name")
    sc = SCENARIOS[name]
    c[1].markdown(f"<div class='panel' style='margin-top:4px'><b>{name}</b><br>"
                  f"<span class='sub' style='font-size:14px'>{sc['text']}</span></div>", unsafe_allow_html=True)

    a, b, d, e = st.columns(4)
    n = a.slider("Attack payments", 1, 60, sc["n"], key=f"atk_n_{name}")
    span = b.slider("Over how many seconds", 10, 1800, sc["span"], key=f"atk_span_{name}")
    lo, hi = d.slider("Amount range (€)", 0.01, 5000.0, (sc["lo"], sc["hi"]), key=f"atk_amt_{name}")
    tmin, tmax = float(ns.test.Time.min()) + 3600, float(ns.test.Time.max()) - span - 10
    opts = list(np.arange(np.ceil(tmin / 600) * 600, tmax, 600))
    t_start = e.select_slider("Start time", opts, value=opts[len(opts) // 2],
                              format_func=lambda x: ns.clock(x)[3:-3], key=f"atk_t_{name}")
    if "atk_seed" not in st.session_state:
        st.session_state.atk_seed = 7
    if st.button("🎲  New random attack"):
        st.session_state.atk_seed += 1
    seed = st.session_state.atk_seed
    lo, hi = max(lo, 0.01), max(hi, lo + 0.01)

    runs = {}
    for mode, pool in [("Fraud-like bank signals", ns.fraud_v), ("Disguised bank signals", ns.legit_v)]:
        runs[mode] = _inject(ns, sc, n, span, lo, hi, t_start, pool, seed)

    st.write("")
    k = st.columns(2)
    for col, (mode, (fa, _)) in zip(k, runs.items()):
        caught = int((fa.risk >= ns.THR).sum())
        rev = int(((fa.risk >= ns.THR / 2) & (fa.risk < ns.THR)).sum())
        hue = ns.CORAL if caught == n else (ns.AMBER if caught else ns.MUTED)
        expl = ("V1–V28 copied from real frauds in the data" if mode.startswith("Fraud")
                else "V1–V28 copied from real genuine payments")
        col.markdown(f"<div class='kpi' style='border-color:{hue}88'><div class='l'>{mode}</div>"
                     f"<div class='v' style='color:{hue}'>{caught}/{n} caught</div>"
                     f"<div class='d'>{rev} more sent to review · {expl}</div></div>", unsafe_allow_html=True)

    st.write("")
    view = st.radio("Show", list(runs), horizontal=True, key="atk_view", label_visibility="collapsed")
    fa, bgf = runs[view]
    bgs = bgf.sample(min(len(bgf), 1500), random_state=1)
    bgd = pd.DataFrame({"minute": (bgs.Time - t_start) / 60, "amount": bgs.Amount.clip(lower=0.01), "kind": "normal traffic"})
    lv = [ns.LEVELS[ns.level_of(x)][0] for x in fa.risk]
    atd = pd.DataFrame({"minute": (fa.Time - t_start) / 60, "amount": fa.Amount.clip(lower=0.01), "kind": lv,
                        "risk": fa.risk})
    dom = ["normal traffic", "FRAUD ALERT", "REVIEW", "CLEAR"]
    rng_ = ["#3A4A6B", ns.CORAL, ns.AMBER, ns.GREEN]
    base = alt.Chart(bgd).mark_circle(size=12, opacity=.45).encode(
        x=alt.X("minute:Q", title="minutes from attack start"),
        y=alt.Y("amount:Q", scale=alt.Scale(type="log", domain=[0.01, 30000]), title="amount (€, log scale)",
                axis=alt.Axis(values=[0.01, 0.1, 1, 10, 100, 1000, 10000], format=",~g")),
        color=alt.Color("kind:N", scale=alt.Scale(domain=dom, range=rng_), legend=alt.Legend(orient="bottom", title=None)))
    top = alt.Chart(atd).mark_point(size=170, filled=True, shape="diamond").encode(
        x="minute:Q", y="amount:Q", color=alt.Color("kind:N", scale=alt.Scale(domain=dom, range=rng_)),
        tooltip=[alt.Tooltip("amount:Q", format=",.2f"), alt.Tooltip("risk:Q", format=".1%"), "kind"])
    st.altair_chart(ns.styled((base + top).properties(height=300)), width="stretch")
    st.caption("Diamonds: attack payments, coloured by the network's decision. Grey dots: real payments around them.")

    tbl = pd.DataFrame({"time": [ns.clock(t)[3:] for t in fa.Time], "amount €": fa.Amount.round(2),
                        "risk %": (fa.risk * 100).round(1), "decision": lv,
                        "payments last 1 min": fa.Txn_Count_Last_1min.astype(int),
                        "burst ratio": fa.Burst_Ratio.round(2), "amount ÷ hour avg": fa.Amount_Ratio_1h.round(3)})
    st.dataframe(tbl, hide_index=True, width="stretch",
                 column_config={"risk %": st.column_config.ProgressColumn("risk %", format="%.1f%%",
                                                                           min_value=0, max_value=100)})
    st.markdown(f"<div class='panel'><b>What this shows.</b> <span class='sub' style='font-size:14px'>"
                "When the attack's hidden bank signals look like real fraud, the network catches a good share of it. When the "
                "same attack is disguised with genuine-looking signals, it mostly passes, because velocity is "
                "measured over the whole stream (the data has no card ID), so a few extra payments barely change it. "
                "This matches our test result that stream-level velocity added no measurable gain, and it is why "
                "per-card velocity is our main next step.</span></div>", unsafe_allow_html=True)


# ================================================================== 4. YOU VS THE MODEL
GAME_ROUNDS = 10


def _new_game(ns):
    rng = np.random.default_rng()
    t = ns.test
    fr = t.index[t.Class == 1].to_numpy()
    lg = t[t.Class == 0]
    tricky = lg.index[lg.risk >= 0.05].to_numpy()
    plain = lg.index[lg.risk < 0.05].to_numpy()
    deck = list(rng.choice(fr, 4, replace=False)) + list(rng.choice(plain, 4, replace=False))
    deck += list(rng.choice(tricky if len(tricky) >= 2 else plain, 2, replace=False))
    rng.shuffle(deck)
    st.session_state.game = dict(deck=[int(x) for x in deck], i=0, guess=None, you=0, model=0, log=[])


def _vbars(ns, r):
    """28 bank signals as z-scores against genuine payments."""
    mu, sd = ns.legit_v.mean(0), ns.legit_v.std(0) + 1e-9
    z = (r[V_COLS].to_numpy(dtype=float) - mu) / sd
    cells = ""
    for name, v in zip(V_COLS, z):
        h = min(abs(v), 8) / 8 * 46
        col = ns.CORAL if abs(v) >= 3 else ("#5C6B8A" if abs(v) < 1.5 else ns.AMBER)
        pos = f"bottom:50%;height:{h:.0f}px" if v >= 0 else f"top:50%;height:{h:.0f}px"
        cells += (f"<div title='{name}: {v:+.1f} SD' style='flex:1;position:relative;height:96px'>"
                  f"<div style='position:absolute;left:18%;right:18%;{pos};background:{col};border-radius:2px'></div>"
                  f"<div style='position:absolute;left:0;right:0;top:50%;height:1px;background:#24314F'></div></div>")
    n_odd = int((np.abs(z) >= 3).sum())
    return (f"<div style='display:flex;gap:1px;margin:6px 0 2px'>{cells}</div>"
            f"<div style='display:flex;justify-content:space-between;font-size:11px;color:{ns.MUTED}'>"
            f"<span>V1</span><span>V14</span><span>V28</span></div>"
            f"<div class='sub' style='margin-top:6px'>{n_odd} of 28 signals are far from normal (coral = over 3 SD).</div>")


def _game(ns):
    st.markdown("<span class='sub'>Real payments from the test window. Decide <b>fraud</b> or <b>genuine</b> from the "
                "same information the network gets, then see the model's call and the truth. Can you beat it?</span>",
                unsafe_allow_html=True)
    if "game" not in st.session_state:
        _new_game(ns)
    g = st.session_state.game
    if g["i"] >= GAME_ROUNDS:
        you, mod = g["you"], g["model"]
        msg = "You beat the model! 🎉" if you > mod else ("A draw." if you == mod else "The model wins this time.")
        st.markdown(f"<div class='panel' style='text-align:center'><div class='l sub'>FINAL SCORE</div>"
                    f"<div style='font-family:Space Grotesk,Inter,system-ui,sans-serif;font-size:44px;font-weight:700'>You {you} · Model {mod}</div>"
                    f"<div style='color:{ns.MUTED}'>{msg}</div></div>", unsafe_allow_html=True)
        st.write("")
        st.dataframe(pd.DataFrame(g["log"]), hide_index=True, width="stretch")
        st.button("🔁  Play again", type="primary", on_click=_new_game, args=(ns,))
        return

    i = g["deck"][g["i"]]
    r = ns.stream.loc[i]
    _kpis(ns, [("Round", f"{g['i'] + 1}/{GAME_ROUNDS}"), ("Your score", f"{g['you']}"),
               ("Model score", f"{g['model']}")])
    st.write("")
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        night = int(r.Hour) <= 5
        st.markdown(
            f"<div class='panel'><div style='display:flex;justify-content:space-between;align-items:baseline'>"
            f"<span style='font-family:Space Grotesk,Inter,system-ui,sans-serif;font-size:40px;font-weight:700'>€{r.Amount:,.2f}</span>"
            f"<span class='mono' style='color:{ns.MUTED}'>{ns.clock(r.Time)}{' 🌙' if night else ''}</span></div>"
            f"<div class='mono' style='font-size:13px;color:{ns.MUTED};margin-top:8px;line-height:1.8'>"
            f"{r.Amount / max(r.Avg_Amount_Last_1h, 0.01):.2f}× the last hour's average amount (€{r.Avg_Amount_Last_1h:,.2f})<br>"
            f"{int(r.Txn_Count_Last_1min)} payments in the previous minute · "
            f"{r.Seconds_Since_Last_Txn:.0f} s since the last one</div>"
            f"<div style='margin-top:14px;font-weight:600'>Hidden bank signals</div>{_vbars(ns, r)}</div>",
            unsafe_allow_html=True)
    with right:
        if g["guess"] is None:
            st.markdown("#### Your call")
            a, b = st.columns(2)
            pick = None
            if a.button("✅  Genuine", width="stretch", key=f"g0_{g['i']}"):
                pick = 0
            if b.button("🚨  Fraud", width="stretch", type="primary", key=f"g1_{g['i']}"):
                pick = 1
            if pick is not None:
                p_, truth_ = float(r.risk), int(r.Class)
                mcall_ = int(p_ >= ns.THR)
                g["guess"] = pick
                g["you"] += int(pick == truth_)
                g["model"] += int(mcall_ == truth_)
                g["log"].append({"round": g["i"] + 1, "amount €": round(float(r.Amount), 2),
                                 "truth": "fraud" if truth_ else "genuine", "you": "fraud" if pick else "genuine",
                                 "model": "fraud" if mcall_ else "genuine", "model risk %": round(p_ * 100, 1)})
                st.rerun()
            st.caption("Tip: tiny or unusual amounts, night-time, and many coral bank signals are classic fraud signs.")
        else:
            p = float(r.risk)
            mcall = int(p >= ns.THR)
            truth = int(r.Class)
            you_ok, mod_ok = g["guess"] == truth, mcall == truth
            lvl = ns.level_of(p)
            col = ns.LEVELS[lvl][1]
            st.markdown(
                f"<div class='panel' style='border-color:{col}66'>{ns.gauge(p, col)}"
                f"<div style='text-align:center'>{ns.tag(lvl)}</div>"
                f"<div style='text-align:center;margin-top:10px;font-size:20px'>Truth: <b>{'FRAUD' if truth else 'GENUINE'}</b></div>"
                f"<div style='display:flex;justify-content:space-around;margin-top:10px;font-size:15px'>"
                f"<span style='color:{ns.GREEN if you_ok else ns.CORAL}'>{'✓' if you_ok else '✗'} You</span>"
                f"<span style='color:{ns.GREEN if mod_ok else ns.CORAL}'>{'✓' if mod_ok else '✗'} Model</span>"
                f"</div></div>", unsafe_allow_html=True)
            st.write("")
            if st.button("Next payment ➜", type="primary", width="stretch", key=f"next_{g['i']}"):
                g["i"] += 1
                g["guess"] = None
                st.rerun()
    st.button("Restart game", key="game_restart", on_click=_new_game, args=(ns,))


# ================================================================== 5. COST CALCULATOR
def _costs(ns):
    st.markdown("<span class='sub'>A bank does not care about F1; it cares about money. Put a price on each kind of "
                "mistake, and the calculator finds the threshold that costs least on the 42,559 test payments, "
                "using each missed fraud's real amount.</span>", unsafe_allow_html=True)
    t = ns.test
    y = t.Class.to_numpy().astype(int)
    p = t.risk.to_numpy()
    amt = t.Amount.to_numpy()
    c = st.columns(4)
    fee = c[0].number_input("Chargeback fee per missed fraud (€)", 0.0, 500.0, 25.0, 5.0)
    fa = c[1].number_input("Cost of a false alarm (€)", 0.0, 500.0, 10.0, 1.0,
                           help="Blocked customer, support call, lost goodwill.")
    rv = c[2].number_input("Cost of a manual review (€)", 0.0, 100.0, 3.0, 0.5,
                           help="Analyst time for each payment in the REVIEW band (half the threshold up to it).")
    use_rev = c[3].toggle("Use the review band", value=True,
                          help="If on, reviewed frauds are caught by the analyst, at the review cost.")

    def cost_at(th):
        alert = p >= th
        review = (p >= th / 2) & ~alert if use_rev else np.zeros_like(alert)
        caught = alert | review
        missed = (~caught) & (y == 1)
        miss_cost = float((amt[missed] + fee).sum())
        fa_cost = float((alert & (y == 0)).sum() * fa)
        rv_cost = float(review.sum() * rv)
        return miss_cost + fa_cost + rv_cost, miss_cost, fa_cost, rv_cost, int(missed.sum()), int((alert & (y == 0)).sum()), int(review.sum())

    grid = np.round(np.arange(0.10, 0.99, 0.01), 2)
    rows = [cost_at(g) for g in grid]
    df = pd.DataFrame(rows, columns=["total", "missed", "alarms", "reviews", "n_missed", "n_fa", "n_rev"])
    df["threshold"] = grid
    best = df.loc[df.total.idxmin()]
    none_cost = float((amt[y == 1] + fee).sum())
    cur = cost_at(ns.THR)
    mine_t = st.slider("Try your own threshold", 0.10, 0.98, float(round(ns.THR, 2)), 0.01, key="cost_thr")
    mine = cost_at(mine_t)

    _kpis(ns, [("No model at all", f"€{none_cost:,.0f}", f"all {int(y.sum())} frauds go through"),
               ("Our threshold 0.581", f"€{cur[0]:,.0f}", f"saves €{none_cost - cur[0]:,.0f}"),
               (f"Cheapest: {best.threshold:.2f}", f"€{best.total:,.0f}", f"saves €{none_cost - best.total:,.0f}"),
               (f"Your choice: {mine_t:.2f}", f"€{mine[0]:,.0f}",
                f"{mine[4]} missed · {mine[5]} false alarms · {mine[6]} reviews")], small=False)
    st.write("")
    long = df.melt("threshold", ["total", "missed", "alarms", "reviews"], var_name="part", value_name="€")
    long["part"] = long.part.map({"total": "total cost", "missed": "missed frauds", "alarms": "false alarms",
                                  "reviews": "reviews"})
    lines = alt.Chart(long).mark_line(strokeWidth=2.5).encode(
        x=alt.X("threshold:Q", title="decision threshold"),
        y=alt.Y("€:Q", title="cost on the test window (€)"),
        color=alt.Color("part:N", scale=alt.Scale(domain=["total cost", "missed frauds", "false alarms", "reviews"],
                                                  range=[ns.TEXT, ns.CORAL, ns.AMBER, ns.TEAL]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["threshold", "part", alt.Tooltip("€:Q", format=",.0f")])
    marks = pd.DataFrame({"t": [best.threshold, ns.THR, mine_t], "what": ["cheapest", "our 0.581", "yours"]})
    rules = alt.Chart(marks).mark_rule(strokeDash=[5, 4]).encode(
        x="t:Q", color=alt.Color("what:N", scale=alt.Scale(domain=["cheapest", "our 0.581", "yours"],
                                                         range=[ns.GREEN, ns.MUTED, "#A78BFA"]),
                                 legend=alt.Legend(orient="bottom", title=None)))
    st.altair_chart(ns.styled(alt.layer(lines, rules).resolve_scale(color="independent").properties(height=330)),
                    width="stretch")
    st.caption("Total = missed frauds (their real amounts + fee) + false alarms + reviews. Raise the false-alarm cost "
               "and the cheapest threshold moves right; raise the fee and it moves left.")
