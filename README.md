# Real-Time Credit Card Fraud Detection
**Deep Feedforward Neural Network (MLP) + Transaction Velocity Analysis**
DCS 410: Basics of Neural Networks and Deep Learning · Westcliff University
Prasikshya Karki · Shreetika Sharma · Sanskriti Acharya · Sweta Sharma

The project ships with a trained model, so the web app runs immediately. The training pipeline reproduces every number in the report.

## Folder structure
```
credit-card-fraud-detection/
├── app/app.py                  Streamlit web app (live stream replay + batch scoring)
├── fraud/                      the project code (a Python package)
│   ├── config.py               all settings: paths, split, seeds, epochs, learning rate
│   ├── data.py                 load, de-duplicate, time-ordered split
│   ├── features.py             transaction velocity features (past-only)
│   ├── preprocessing.py        scaling fitted on the training period, saved as JSON
│   ├── model.py                the MLP (Dense 128-64-32, BatchNorm, Dropout)
│   ├── evaluate.py             AUPRC, F1, threshold tuning, latency
│   ├── pipeline.py             the full experiment, stage by stage
│   └── train.py                command-line entry point
├── notebooks/Fraud_Detection_MLP_Velocity.ipynb   the experiment with all outputs
├── models/                     trained Keras model, NumPy weights for the app, preprocessor, threshold, app data
├── reports/results.json        every number in the report
├── reports/figures/            every figure in the report
├── scripts/download_data.py    downloads and checks creditcard.csv
├── tests/test_features.py      checks velocity features and the no-leakage guarantee
├── data/                       put creditcard.csv here (not included, 144 MB)
└── requirements.txt
```

## 1. Start the FraudLens app: just double-click
* **Mac:** double-click **`Start FraudLens.command`**. If macOS says it can't be opened, right-click it → **Open** → **Open**.
* **Windows:** double-click **`Start FraudLens.bat`**.

The first start takes 1–2 minutes (it installs what it needs, once). After that, the app opens in your browser in seconds.
Keep the small black window open while you use the app; close it to stop.

### Or start it by hand
The app runs the trained network with plain NumPy, so it installs on any recent Python.
```bash
cd ~/Desktop/credit-card-fraud-detection
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r app/requirements.txt
python -m streamlit run app/app.py
```
Always start it with `python -m streamlit` **inside the activated environment**, so Streamlit uses the packages you just installed.
Your browser opens at http://localhost:8501.
* **Live stream** replays the 42,559 held-out test transactions in time order. *Next real fraud* jumps to a fraud; change the amount to see the score react. The velocity features and the last 30 minutes of the stream are shown.
* **Batch scoring** takes an uploaded CSV in `creditcard.csv` format, or the whole test period, and reports precision, recall and AUPRC.

## 2. Install everything for training (TensorFlow, XGBoost, LightGBM)
TensorFlow needs **Python 3.10–3.12** (check with `python3 --version`). On a Mac with a newer Python: `brew install python@3.12`, then:
```bash
python3.12 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install -r requirements.txt
```
**macOS (Apple silicon):** XGBoost and LightGBM need OpenMP. If `import xgboost` fails, run `brew install libomp`.

## 3. Reproduce the training (optional, about 10–15 min on a laptop CPU)
```bash
python scripts/download_data.py     # Kaggle API if set up, else a public mirror; checks 284,807 rows / 492 frauds
python -m fraud.train               # full run: 5 seeds × 3 MLP variants + XGBoost + LightGBM
python -m fraud.train --quick       # 2-minute smoke test (don't report these numbers)
python -m pytest -q                 # unit tests
```
Or open `notebooks/Fraud_Detection_MLP_Velocity.ipynb` and run all cells. In **Google Colab**, upload the zipped project folder and run all; the first cell unzips it.

Training overwrites `models/`, `reports/results.json` and `reports/figures/`.

## Dataset
ULB Credit Card Fraud Detection (Kaggle `mlg-ulb/creditcardfraud`): 284,807 transactions over 48 hours, 492 frauds (0.172%).
Features `V1–V28` are PCA components; `Time` and `Amount` are original. The data has **no card ID**, so velocity is measured over the whole transaction stream rather than per card (see the report).


## Simulator (this folder's version)

In this folder the app is **only the Simulator**: the Overview, Live monitor, Batch scan, Model insights and About pages are in the original `credit-card-fraud-detection` project. `app/app.py` loads the model and data; the simulator itself is in `app/simulator.py`.

- **Transaction builder:** set every input of one payment (bank-signal fraud-likeness, amount, hour, recent stream activity) and watch the risk gauge. It also shows how much each input group moves the risk, and a risk-vs-amount curve. Four presets: Typical shopper, Card test, Big theft, Disguised fraud.
- **You vs the model:** a 10-round game on real test payments (4 frauds, 6 genuine, 2 of them tricky). Look at the amount, timing and the 28 hidden bank signals, call fraud or genuine, then see the model's call and the truth. The score is you vs the model.
- **Stream replay:** replays the unseen test window payment by payment, scoring each one live, with running counts of alerts, frauds caught and false alarms. You can change the speed and the threshold. When it finishes, click any dot on the chart to inspect that payment.
- **Cost calculator:** set a chargeback fee, a false-alarm cost and a review cost. It prices every threshold on the 42,559 test payments (missed frauds cost their real amount plus the fee), finds the cheapest threshold, and compares it with ours (0.581) and with no model at all.
- **Attack scenarios:** injects a made-up attack (card testing, rapid-fire spending, big-ticket theft, night-time raid) into the real stream, recomputes the velocity features, and scores each attack payment twice: once with fraud-like bank signals and once disguised with genuine-looking ones.

Note: the builder fills the spend windows as count × average amount, so its scores are a close approximation, not an exact match to a real payment's.
