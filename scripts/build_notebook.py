"""Generates notebooks/Fraud_Detection_MLP_Velocity.ipynb (run from the project root)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Real-Time Credit Card Fraud Detection
### Deep Feedforward Neural Network (MLP) + Transaction Velocity Analysis
**DCS 410: Basics of Neural Networks and Deep Learning, Westcliff University**
Prasikshya Karki · Shreetika Sharma · Sanskriti Acharya · Sweta Sharma

| Objective from the proposal | Section |
|---|---|
| Load and preprocess a public credit card dataset (ULB) | 1 |
| Exploratory analysis, class imbalance | 2 |
| Time-based velocity features | 3 |
| Time-ordered train / validation / test split | 4 |
| MLP in TensorFlow/Keras, weighted BCE vs focal loss, 5 seeds | 5 |
| Threshold optimisation | 6 |
| XGBoost / LightGBM baseline | 7 |
| Precision, Recall, F1, AUPRC, confusion matrix | 8 |
| Inference time | 9 |
| Export for the web app | 10 |

All code lives in the `fraud/` package; this notebook runs it **one stage per cell**. The same run is available as a script: `python -m fraud.train`.
""")
md("""
## 0. Setup
**Locally (Jupyter or VS Code):** open this notebook from the `notebooks/` folder; the next cell moves to the project root.
**Google Colab:** upload `credit-card-fraud-detection.zip` with the file panel on the left, then run all cells; the next cell unzips it.
""")
code("""
import os, sys
if "google.colab" in sys.modules and not os.path.exists("credit-card-fraud-detection"):
    !unzip -q credit-card-fraud-detection.zip
for cand in ["credit-card-fraud-detection", ".."]:
    if os.path.exists(os.path.join(cand, "fraud", "pipeline.py")):
        os.chdir(cand); break
sys.path.insert(0, os.getcwd())
print("Project root:", os.getcwd())
if not os.path.exists("data/creditcard.csv"):
    !python scripts/download_data.py
""")
code("""
import warnings; warnings.filterwarnings("ignore")
import json, pandas as pd, numpy as np
from IPython.display import display
from fraud import config
from fraud.pipeline import Experiment
exp = Experiment()          # seeds and epochs come from fraud/config.py
print("Seeds:", exp.seeds, "| max epochs:", exp.epochs)
""")

md("""
## 1. Load and clean the data
The ULB dataset holds 284,807 transactions made by European cardholders over two days in September 2013. `V1–V28` are PCA components (the bank anonymised the original features), `Time` is seconds since the first transaction, `Amount` is in euros and `Class` is 1 for fraud. There are no missing values. We remove exact duplicate rows and sort the data by time.
""")
code("df = exp.load(); df.head()")

md("## 2. Exploratory data analysis")
code("exp.eda();")
code("pd.Series(exp.R['eda']).to_frame('value')")
md("""
Fraud is **extremely rare** (about 1 in 600 transactions). Transaction volume follows a day/night cycle, and the fraud *rate* rises sharply at night, when there are few legitimate transactions. Fraudulent amounts have a lower median than legitimate ones but a heavier tail.
""")

md("""
## 3. Transaction velocity features
The proposal planned per-card velocity. **The ULB data has no card or customer ID**, so per-card history cannot be built; the proposal already noted this limitation. We therefore measure velocity over the whole **transaction stream**:

| Feature | Meaning |
|---|---|
| Txn_Count_Last_1min / 10min / 1h | how many transactions the system processed in the window |
| Spend_Last_1min / 10min / 1h | total amount in the window |
| Avg_Amount_Last_1h | mean amount over the last hour |
| Amount_Deviation_1h, Amount_Ratio_1h | this amount compared with that mean |
| Seconds_Since_Last_Txn | gap since the previous transaction in the system |
| Burst_Ratio | last-minute activity compared with the hourly pace |

Only transactions **strictly earlier** in time are used, so no future information leaks in. The cell also checks the fast implementation against a brute-force count.
""")
code("exp.features();")
code("pd.Series(exp.R['velocity_spearman_with_class']).sort_values().to_frame('Spearman correlation with fraud')")

md("""
## 4. Time-ordered split
The first 70% of the timeline is used for training, the next 15% for validation (early stopping, choice of loss, threshold) and the last 15% for testing. Testing on the **future** is closer to deployment than a random split. All scaling statistics come from the training period only.
""")
code("exp.split(); pd.DataFrame(exp.R['split']).T")

md("""
## 5. The MLP and the two imbalance strategies
**Architecture** (from the proposal): Input → Dense 128 → BN → ReLU → Dropout 0.2 → Dense 64 → BN → ReLU → Dropout 0.2 → Dense 32 → BN → ReLU → Dropout 0.3 → Dense 1 (sigmoid). Adam (lr 0.001), batch 2,048, early stopping on validation AUPRC (patience 8) and learning-rate halving.

* **Weighted BCE:** each class is weighted by n / (2 · n_class), so a fraud counts about 270 times more.
* **Focal loss:** (Lin et al., 2017) γ = 2, α = 0.75; confident, easy examples are down-weighted.

Each strategy is trained with **5 seeds**. The loss with the better mean *validation* AUPRC is then used for the ablation: the same MLP **without** the velocity features.
""")
code("""
from fraud.model import build_mlp
build_mlp(exp.X['tr'].shape[1]).summary()
""")
code("exp.mlp_experiments();")

md("## 6. Threshold optimisation (on validation data)")
code("exp.threshold_plot();")

md("## 7. Baselines: XGBoost and LightGBM\nThe class weight (`scale_pos_weight` ∈ {1, 10, neg/pos}) is chosen on validation AUPRC.")
code("exp.baselines()")

md("## 8. Test-set results\nEach model is scored at its own validation-tuned threshold. MLP rows show mean ± standard deviation over 5 seeds.")
code("table = exp.summarise(); display(table)")
code("""
from IPython.display import Image
display(Image("reports/figures/fig5_pr_curves_comparison.png")); display(Image("reports/figures/fig6_confusion_matrices.png"))
""")
code("""
print("Effect of the tuned threshold (MLP means over seeds, test set):")
for n, s in exp.R['summary'].items():
    if 'at_0.5_mean' in s:
        a, b = s['at_0.5_mean'], s['mean']
        print(f"  {n:18s} @0.5: P {a['precision']:.3f} R {a['recall']:.3f} F1 {a['f1']:.3f}  |  tuned: P {b['precision']:.3f} R {b['recall']:.3f} F1 {b['f1']:.3f}")
""")

md("## 9. Inference time")
code("exp.timing()")

md("## 10. Export the model for the web app and save all results")
code("exp.export()\nprint(json.dumps(exp.R['final_model']['test_metrics'], indent=1))")
md("""
**Next:** start the web app from the project root with `streamlit run app/app.py`.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}}
nbf.write(nb, "notebooks/Fraud_Detection_MLP_Velocity.ipynb")
print("notebook written,", len(cells), "cells")
