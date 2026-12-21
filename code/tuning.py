"""Threshold tuning on validation data - never on the test set.

The threshold is a decision we make, not something the model learns, so it
must be chosen on data the final evaluation does not use. A validation
split is carved from TRAINING only, a second preprocessor is fitted on the
sub-train (reusing the first would leak validation rows into the scaling
statistics), a fresh committee is trained there, the threshold grid is
swept, and only then are the winning points applied once to the untouched
test set. A bootstrap gives 95% confidence intervals for the report.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from config import (
    BOOTSTRAP_N,
    METRICS_DIR,
    SAFETY_FIRST_PRECISION_FLOOR,
    SEED,
    TABLES_DIR,
    THRESHOLD_GRID,
    VAL_FRACTION,
)
from features import encode_fit, encode_transform
from metrics import binary_metrics
from models import build_models, model_scores
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from train import fit_all


def _fallback_validation_split(y_train):
    """Create a deterministic class-aware split for very small CSVs."""
    labels = np.asarray(y_train).astype(int)
    if len(labels) < 4 or any(np.sum(labels == value) < 2 for value in (0, 1)):
        raise ValueError(
            "Threshold tuning needs at least two training rows per class "
            "so both classes can appear in train and validation splits."
        )
    rng = np.random.RandomState(SEED)
    train_indices, validation_indices = [], []
    for value in (0, 1):
        indices = np.flatnonzero(labels == value)
        rng.shuffle(indices)
        validation_count = min(
            max(1, round(len(indices) * VAL_FRACTION)), len(indices) - 1
        )
        validation_indices.extend(indices[:validation_count])
        train_indices.extend(indices[validation_count:])
    rng.shuffle(train_indices)
    rng.shuffle(validation_indices)
    return np.asarray(train_indices), np.asarray(validation_indices)


def pick_threshold(scores, y, grid):
    """Return the threshold in grid that maximises F1 on given data.

    Parameters
    ----------
    scores : ndarray, shape (n_samples,)
        Continuous attack scores (higher = more likely attack).
    y : ndarray, shape (n_samples,)
        Binary labels (1 = attack).
    grid : ndarray
        Candidate thresholds to evaluate, ascending.

    Returns
    -------
    tuple[float, dict]
        Best threshold and its metric dict (accuracy/precision/recall/f1).
    """
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y).astype(int)
    best_thr, best = None, None
    for thr in np.asarray(grid, dtype=float):
        pred = (scores >= thr).astype(int)
        m = {
            "threshold": float(thr),
            "accuracy": float(accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
        }
        if best is None or m["f1"] > best["f1"]:
            best_thr, best = float(thr), m
    return best_thr, best


def tune_threshold(
    X_train_df,
    y_train,
    cat_cols,
    num_cols,
    fused_score_test,
    y_test,
    metrics_dir=METRICS_DIR,
    tables_dir=TABLES_DIR,
):
    """Sweep the fusion threshold on validation; apply winners to test.

    Parameters
    ----------
    X_train_df : pandas.DataFrame
        Raw training features (pre-encoding).
    y_train : pandas.Series
        Binary training labels.
    cat_cols, num_cols : list[str]
        Column groups for the second preprocessor.
    fused_score_test, y_test : ndarray, Series
        Test-set fused score and labels (scored exactly once).
    metrics_dir, tables_dir : pathlib.Path, optional
        Where the sweep and tuning record are written. The GUI points these
        at a custom-run folder instead of the official results/ tree.

    Returns
    -------
    dict
        Full tuning record; also returns the recommended threshold float.
    """
    try:
        idx_tr, idx_val = train_test_split(
            np.arange(len(X_train_df)),
            test_size=VAL_FRACTION,
            random_state=SEED,
            stratify=y_train,
        )
    except ValueError:
        # Small user files can be too small for sklearn's stratified split.
        # Keep the official split unchanged and use a deterministic fallback.
        idx_tr, idx_val = _fallback_validation_split(y_train)

    pre_val = ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
            ("num", StandardScaler(), num_cols),
        ]
    )
    Xtr_sub = encode_fit(pre_val, X_train_df.iloc[idx_tr])
    Xval = encode_transform(pre_val, X_train_df.iloc[idx_val])
    ytr_sub, yval = y_train.iloc[idx_tr], y_train.iloc[idx_val]
    print(f"tuning split: train {Xtr_sub.shape[0]:,} / validation {Xval.shape[0]:,}")

    val_models = fit_all(build_models(), Xtr_sub, ytr_sub)
    val_fused = np.vstack([model_scores(m, Xval) for m in val_models.values()]).mean(
        axis=0
    )

    sweep = [
        {
            "threshold": float(t),
            "precision": precision_score(
                yval, (val_fused >= t).astype(int), zero_division=0
            ),
            "recall": recall_score(yval, (val_fused >= t).astype(int), zero_division=0),
            "f1": f1_score(yval, (val_fused >= t).astype(int), zero_division=0),
            "accuracy": accuracy_score(yval, (val_fused >= t).astype(int)),
        }
        for t in THRESHOLD_GRID
    ]
    sweep_df = pd.DataFrame(sweep)
    tables_dir = Path(tables_dir)
    metrics_dir = Path(metrics_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    sweep_df.to_csv(tables_dir / "threshold_sweep_validation.csv", index=False)

    best_f1 = sweep_df.loc[sweep_df["f1"].idxmax()]
    # safety-first point: highest recall keeping validation precision above
    # the floor - a second operating point for a SOC that must not miss attacks
    safe = sweep_df[sweep_df["precision"] >= SAFETY_FIRST_PRECISION_FLOOR]
    best_safe = safe.loc[safe["recall"].idxmax()] if len(safe) else best_f1
    rec_thr = float(best_f1["threshold"])

    print(f"validation best-F1 threshold      : {rec_thr:.2f} (F1 {best_f1['f1']:.4f})")
    print(
        f"validation safety-first threshold : "
        f"{best_safe['threshold']:.2f} (F1 {best_safe['f1']:.4f})"
    )

    operating = {
        "default_0.50": binary_metrics(
            y_test, (fused_score_test >= 0.5).astype(int), fused_score_test
        ),
        f"tuned_f1_{rec_thr:.2f}": binary_metrics(
            y_test, (fused_score_test >= rec_thr).astype(int), fused_score_test
        ),
        f"safety_first_{best_safe['threshold']:.2f}": binary_metrics(
            y_test,
            (fused_score_test >= best_safe["threshold"]).astype(int),
            fused_score_test,
        ),
    }

    ci = bootstrap_ci(y_test, fused_score_test, rec_thr)
    print(
        "bootstrap 95% CI @ recommended point:",
        {k: [round(a, 4), round(b, 4)] for k, (a, b) in ci.items()},
    )

    record = {
        "validation_rows": len(yval),
        "train_rows_for_tuning": len(ytr_sub),
        "grid": [float(t) for t in THRESHOLD_GRID],
        "best_f1": {k: float(v) for k, v in best_f1.items()},
        "safety_first_precision_floor": SAFETY_FIRST_PRECISION_FLOOR,
        "safety_first": {k: float(v) for k, v in best_safe.items()},
        "test_operating_points": operating,
        "recommended_threshold": rec_thr,
        "bootstrap_ci_95": ci,
        "bootstrap_resamples": BOOTSTRAP_N,
    }
    with open(metrics_dir / "threshold_tuning.json", "w") as f:
        json.dump(record, f, indent=2)
    return record, sweep_df, rec_thr, operating


def bootstrap_ci(y_test, score, threshold, n=BOOTSTRAP_N):
    """95% percentile CI for F1/recall/precision/AUC at one threshold.

    Resamples the test set with replacement.  Resamples containing only one
    class are skipped because their ROC-AUC is undefined; small custom runs
    therefore produce an honest unavailable interval instead of a crash.
    """
    raw_y = np.asarray(y_test)
    score = np.asarray(score, dtype=float)
    if raw_y.ndim != 1 or not np.isin(raw_y, [0, 1]).all():
        raise ValueError("Bootstrap labels must be a one-dimensional binary vector")
    if not len(raw_y) or score.shape != raw_y.shape or not np.isfinite(score).all():
        raise ValueError("Bootstrap scores must be finite and match non-empty labels")
    if not 0 <= float(threshold) <= 1:
        raise ValueError("Bootstrap threshold must be between 0 and 1")
    if int(n) < 0:
        raise ValueError("Bootstrap resample count cannot be negative")
    y = raw_y.astype(int)
    pred = (score >= threshold).astype(int)
    rng = np.random.RandomState(SEED)
    boot = {"f1": [], "recall": [], "precision": [], "roc_auc": []}
    for _ in range(int(n)):
        indices = rng.randint(0, len(y), len(y))
        yb, pb, sb = y[indices], pred[indices], score[indices]
        if len(np.unique(yb)) < 2:
            continue
        boot["f1"].append(f1_score(yb, pb, zero_division=0))
        boot["recall"].append(recall_score(yb, pb, zero_division=0))
        boot["precision"].append(precision_score(yb, pb, zero_division=0))
        boot["roc_auc"].append(roc_auc_score(yb, sb))
    unavailable = [float("nan"), float("nan")]
    return {
        key: (
            [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]
            if values
            else unavailable.copy()
        )
        for key, values in boot.items()
    }
