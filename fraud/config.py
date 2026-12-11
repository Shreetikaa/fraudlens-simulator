"""Project-wide settings. Change values here, not inside the code."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "creditcard.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Expected properties of the Kaggle ULB file (used to verify the download)
EXPECTED_ROWS = 284_807
EXPECTED_FRAUD = 492
EXPECTED_SHA256 = "33a178be65174943a07d1736acf5898f6c8e1fa80950dbbe598c17eda968ec59"  # GitHub mirror copy

# Time-ordered split
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15          # remaining 15% = test

# Training
SEEDS = [42, 7, 2026, 11, 123]
EPOCHS = 60
BATCH_SIZE = 2048
PATIENCE = 8
LEARNING_RATE = 1e-3
FOCAL_GAMMA = 2.0
FOCAL_ALPHA = 0.75
