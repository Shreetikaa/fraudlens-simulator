"""
FraudLens Simulator: play with the trained fraud-detection network (DCS 410 group project).

Start: double-click "Start FraudLens.command" (Mac) / ".bat" (Windows),
or run:  python -m streamlit run app/app.py
Needs only: pip install -r app/requirements.txt   (no TensorFlow)
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fraud.features import build_features         # noqa: E402
from fraud.preprocessing import Preprocessor       # noqa: E402

# ---------------------------------------------------------------- branding
APP_NAME = "FraudLens Simulator"           # change the name here
TAGLINE = "Real-time card fraud monitoring with a deep neural network"
TEAM = "Prasikshya Karki · Shreetika Sharma · Sanskriti Acharya · Sweta Sharma"
MODELS = ROOT / "models"

BG, PANEL, PANEL2, LINE = "#0B1220", "#111A2E", "#16223B", "#24314F"
TEXT, MUTED = "#E6ECF5", "#8C9BB5"
TEAL, CORAL, AMBER, GREEN = "#2DD4BF", "#FF6B6B", "#FBBF24", "#34D399"
LEVELS = {  # level -> (label, colour, action)
    "HIGH": ("FRAUD ALERT", CORAL, "Block the payment or verify with the cardholder"),
    "MEDIUM": ("REVIEW", AMBER, "Send to an analyst for manual review"),
    "LOW": ("CLEAR", GREEN, "Approve the payment"),
}

st.set_page_config(page_title=APP_NAME, page_icon="🔎", layout="wide", initial_sidebar_state="expanded")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500&display=swap');
html, body, [class*="css"], .stMarkdown, p, li, label, input {{ font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif; }}
.stApp {{ background: radial-gradient(1200px 600px at 85% -10%, #16304A 0%, {BG} 55%); color: {TEXT}; }}
h1, h2, h3, h4 {{ font-family: 'Space Grotesk', 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif !important; letter-spacing: -0.01em; color: {TEXT} !important; }}
[data-testid="stSidebar"] {{ background: {PANEL}; border-right: 1px solid {LINE}; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.6rem; max-width: 1250px; }}
.brand {{ font-family: 'Space Grotesk', 'Inter', system-ui, -apple-system, sans-serif; font-size: 26px; font-weight: 700; color: {TEXT}; }}
.brand span {{ color: {TEAL}; }}
.sub {{ color: {MUTED}; font-size: 13px; }}
.hero {{ border: 1px solid {LINE}; border-radius: 20px; padding: 26px 30px; margin-bottom: 18px;
        background: linear-gradient(120deg, rgba(45,212,191,.12), rgba(255,107,107,.08) 70%, transparent); }}
.hero h1 {{ margin: 0; font-size: 34px; }}
.hero p {{ color: {MUTED}; margin: 6px 0 0; font-size: 15px; }}
.kpi {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 16px; padding: 16px 18px; height: 100%; }}
.kpi .v {{ font-family: 'Space Grotesk', 'Inter', system-ui, -apple-system, sans-serif; font-size: 30px; font-weight: 700; color: {TEXT}; }}
.kpi .l {{ font-size: 12.5px; color: {MUTED}; text-transform: uppercase; letter-spacing: .06em; }}

.kpi.sm .v {{ font-size: 22px; }}
.kpi .d {{ font-size: 13px; color: {MUTED}; margin-top: 4px; }}
.panel {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 18px; padding: 20px 22px; }}
.tag {{ display:inline-block; padding: 3px 10px; border-radius: 6px; font-family: 'JetBrains Mono', ui-monospace, Menlo, Consolas, monospace; font-size: 12px; font-weight: 500; }}
.feed-row {{ display:flex; justify-content:space-between; align-items:center; padding: 9px 12px; border-radius: 10px;
            border: 1px solid {LINE}; margin-bottom: 6px; background: {PANEL2}; font-size: 14px; }}
.feed-row.cur {{ border-color: {TEAL}; box-shadow: 0 0 0 1px {TEAL} inset; }}
.mono {{ font-family: 'JetBrains Mono', ui-monospace, Menlo, Consolas, monospace; }}
.factor {{ display:flex; gap:12px; padding: 10px 0; border-bottom: 1px dashed {LINE}; }}
.factor .ic {{ font-size: 18px; width: 26px; }}
.factor b {{ color: {TEXT}; }} .factor div {{ color: {MUTED}; font-size: 14px; }}
.layer {{ border: 1px solid {LINE}; border-radius: 12px; padding: 10px 14px; text-align:center; background:{PANEL2};
          font-size: 14px; margin: 0 auto 6px; }}
div.stButton > button {{ border-radius: 10px; border: 1px solid {LINE}; background: {PANEL2}; color: {TEXT}; }}
div.stButton > button:hover {{ border-color: {TEAL}; color: {TEAL}; }}
div.stButton > button[kind="primary"] {{ background: {TEAL}; color: #05201C; border: none; font-weight: 600; }}
[data-testid="stMetricValue"] {{ font-family: 'Space Grotesk', 'Inter', system-ui, -apple-system, sans-serif; }}
</style>
""", unsafe_allow_html=True)



# ---------------------------------------------------------------- data + model

REQUIRED_FILES = [
    MODELS / "mlp_weights.npz",
    MODELS / "preprocessor.json",
    MODELS / "model_config.json",
    MODELS / "app_stream.parquet",
]

# Check that all required files exist
missing_files = [file.name for file in REQUIRED_FILES if not file.is_file()]

if missing_files:
    st.error("Required project files are missing!")
    st.write("Please check your GitHub models folder.")
    for filename in missing_files:
        st.write(f"- {filename}")
    st.stop()


@st.cache_resource(show_spinner="Loading trained model...")
def load_model():
    from fraud.numpy_mlp import NumpyMLP

    model = NumpyMLP(MODELS / "mlp_weights.npz")
    pre = Preprocessor.load(MODELS / "preprocessor.json")

    cfg = json.loads(
        (MODELS / "model_config.json").read_text()
    )

    return model, pre, cfg


@st.cache_data(show_spinner="Scoring transaction stream...")
def load_stream():
    s = pd.read_parquet(
        MODELS / "app_stream.parquet"
    )

    s = s.sort_values(
        "Time", kind="mergesort"
    ).reset_index(drop=True)

    s = build_features(s)

    model, pre, _ = load_model()

    s["risk"] = model.predict(pre.transform(s))

    return s


# Load model and transaction data safely
try:
    model, pre, cfg = load_model()
    stream = load_stream()

    if "Class" not in stream.columns:
        raise ValueError("The transaction data is missing the Class column.")

    if "Time" not in stream.columns:
        raise ValueError("The transaction data is missing the Time column.")

    THR = float(cfg["threshold"])
    n_test = int(cfg.get("n_test", 42559))

    if not 0 < THR < 1:
        raise ValueError("Invalid fraud threshold in model_config.json.")

    if n_test <= 0 or n_test > len(stream):
        raise ValueError("Invalid test size in model_config.json.")

    test = stream.iloc[-n_test:]
    test_idx = test.index.to_numpy()

    fraud_idx = test_idx[test.Class.to_numpy() == 1]
    legit_idx = test_idx[test.Class.to_numpy() == 0]

except Exception as e:
    st.error("FraudLens could not load the model or transaction data.")
    st.exception(e)
    st.stop()



def level_of(p):
    return "HIGH" if p >= THR else ("MEDIUM" if p >= THR / 2 else "LOW")


def clock(seconds):
    h = int(seconds // 3600); m = int(seconds % 3600 // 60); s = int(seconds % 60)
    return f"D{h // 24 + 1} {h % 24:02d}:{m:02d}:{s:02d}"


def tag(level):
    label, col, _ = LEVELS[level]
    return f"<span class='tag' style='background:{col}22;color:{col};border:1px solid {col}55'>{label}</span>"


def gauge(p, col):
    L = 251.33  # length of the semicircle path
    return f"""
<svg viewBox="0 0 200 120" width="100%" style="max-width:330px;display:block;margin:auto">
  <path d="M20 105 A80 80 0 0 1 180 105" fill="none" stroke="{LINE}" stroke-width="16" stroke-linecap="round"/>
  <path d="M20 105 A80 80 0 0 1 180 105" fill="none" stroke="{col}" stroke-width="16" stroke-linecap="round"
        stroke-dasharray="{max(p, 0.005) * L:.1f} {L}"/>
  <text x="100" y="92" text-anchor="middle" font-family="Space Grotesk, Inter, system-ui, -apple-system, sans-serif" font-size="34" font-weight="700" fill="{TEXT}">{p:.0%}</text>
  <text x="100" y="113" text-anchor="middle" font-family="Inter, system-ui, -apple-system, sans-serif" font-size="10" fill="{MUTED}">FRAUD RISK</text>
</svg>"""


def factors(r, amount):
    """Plain-language observations about the payment (from the data, not the network's internals)."""
    out, avg, hour, per_min = [], r.Avg_Amount_Last_1h, int(r.Hour), int(r.Txn_Count_Last_1min)
    if amount < 2:
        out.append(("💳", "Micro-payment", f"€{amount:,.2f}: stolen cards are often tested with tiny charges first."))
    elif avg and amount > 5 * avg:
        out.append(("📈", "Large spike", f"€{amount:,.2f} is {amount / avg:.0f}× the last hour's average (€{avg:,.2f})."))
    elif avg and amount < 0.1 * avg:
        out.append(("📉", "Unusually small", f"€{amount:,.2f} vs. a last-hour average of €{avg:,.2f}."))
    else:
        out.append(("〰️", "Typical amount", f"€{amount:,.2f}, close to the last-hour average of €{avg:,.2f}."))
    out.append(("🌙", "Night-time", f"{hour:02d}:00. Fraud is about 3× more common between 00:00 and 06:00.")
               if hour <= 5 else ("🕑", "Daytime", f"{hour:02d}:00, when most genuine shopping happens."))
    out.append(("🔇", "Quiet stream", f"{per_min} payments in the previous minute. Fraud rates were higher in quiet minutes.")
               if per_min <= 104 else ("📶", "Busy stream", f"{per_min} payments in the previous minute, typical of normal traffic."))
    out.append(("🔐", "Bank signals", "28 anonymised bank features (V1–V28) also feed the network."))
    return out


ALT_CFG = dict(background="transparent")


def styled(chart):
    return (chart.configure(**ALT_CFG).configure_view(strokeWidth=0)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor=LINE, domainColor=LINE, tickColor=LINE)
            .configure_legend(labelColor=MUTED, titleColor=MUTED))


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(f"<div class='brand'>🔎 Fraud<span>Lens</span></div><div class='sub'>Simulator · {TAGLINE}</div>",
                unsafe_allow_html=True)
    st.write("")
    st.markdown(f"<div class='sub'>Model: <b style='color:{TEXT}'>MLP · focal loss</b><br>"
                f"Fraud alert at risk ≥ <b style='color:{TEXT}'>{THR:.3f}</b><br>"
                f"Review at risk ≥ <b style='color:{TEXT}'>{THR / 2:.3f}</b><br>"
                f"Test window: last 6 h · {n_test:,} payments</div>", unsafe_allow_html=True)
    st.write("")
    st.markdown(f"<div class='sub'>DCS 410 · Westcliff University<br>{TEAM}</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------- simulator
from types import SimpleNamespace                  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import simulator                                   # noqa: E402

simulator.render(SimpleNamespace(
    model=model, pre=pre, stream=stream, test=test, fraud_idx=fraud_idx, THR=THR, LEVELS=LEVELS,
    level_of=level_of, gauge=gauge, tag=tag, clock=clock, styled=styled,
    TEXT=TEXT, MUTED=MUTED, TEAL=TEAL, CORAL=CORAL, AMBER=AMBER, GREEN=GREEN))
