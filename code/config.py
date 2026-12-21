"""Shared configuration for the UNSW-NB15 intrusion-detection pipeline.

Every path is relative to the repository root (the parent of this file's
folder), every random choice uses SEED, and every model setting lives here so
the whole experiment can be reviewed - and reproduced - from one place.
"""

import os
from pathlib import Path

# Avoid joblib's unavailable wmic probe on Windows Python installations.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import numpy as np

# Repository root: code/config.py -> parents[1] is the project folder.
ROOT = Path(__file__).resolve().parents[1]


def _first_existing(candidates, fallback):
    """Return the first path that exists, else the canonical fallback."""
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return fallback


# Data/results may live at the canonical root locations (fresh clone) or in
# the local working copy kept under code/data/ (this machine's layout).
DATA_DIR = _first_existing(
    [
        ROOT / "data" / "Training and Testing Sets",
        ROOT / "code" / "data" / "data" / "Training and Testing Sets",
    ],
    ROOT / "data" / "Training and Testing Sets",
)
TRAIN_CSV = DATA_DIR / "UNSW_NB15_training-set.csv"
TEST_CSV = DATA_DIR / "UNSW_NB15_testing-set.csv"

RESULTS = _first_existing(
    [ROOT / "results", ROOT / "code" / "data" / "results"],
    ROOT / "results",
)
MODELS_DIR = RESULTS / "models"
CHARTS_DIR = RESULTS / "charts"
TABLES_DIR = RESULTS / "tables"
METRICS_DIR = RESULTS / "metrics"
CUSTOM_ROOT = RESULTS / "user_run"
CUSTOM_METRICS = CUSTOM_ROOT / "metrics"
CUSTOM_TABLES = CUSTOM_ROOT / "tables"
SUBMISSION_FIGURES_DIR = ROOT / "submission" / "figures"
for _d in (
    RESULTS,
    MODELS_DIR,
    CHARTS_DIR,
    TABLES_DIR,
    METRICS_DIR,
    CUSTOM_METRICS,
    CUSTOM_TABLES,
):
    _d.mkdir(parents=True, exist_ok=True)

# --- experiment settings -------------------------------------------------
SEED = 42  # one seed for splits, randomized models, subsamples and bootstrap
TARGET = "label"  # binary target: 0 = normal, 1 = attack (positive)
MULTICLASS_TARGET = "attack_cat"
DROP_COLS = ["id", "attack_cat", "label"]
CAT_COLS = ["proto", "service", "state"]

KNN_TRAIN_CAP = 50_000  # k-NN scans the whole train set per query; cap it
VAL_FRACTION = 0.20  # validation share used ONLY for threshold selection
THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)
BOOTSTRAP_N = 500
SAFETY_FIRST_PRECISION_FLOOR = 0.80
# The official release is not perfectly disjoint: 1,302 model-feature rows
# occur in both partitions (1.58% of test). Keep a sanity guard for replaced
# files, and disclose this known overlap instead of claiming zero leakage.
MAX_OFFICIAL_FEATURE_OVERLAP_FRACTION = 0.02

# Dark canvas used by every exported chart so figures match the deck theme.
DARK = "#0d1420"
CHART_COLORS = ["#3fb1e8", "#f4a52c", "#46c78c", "#e35d6a", "#a06ee8", "#f2f2f2"]
