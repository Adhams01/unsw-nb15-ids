"""Main pipeline - the one command that reproduces every reported number.

Run:  python src/pipeline.py        (from the repository root)

Stages, in order:
  1. load the official UNSW-NB15 split            (data.py)
  2. leakage-safe preprocessing, train-only fit   (features.py)
  3. train + evaluate the five classifiers        (evaluate.py)
  4. majority voting + score fusion               (ensembles.py)
  5. explainability analyses                      (explain.py)
  6. threshold tuning on validation               (tuning.py)
  7. multiclass attack-family extension           (multiclass.py)
  8. save committee + export every chart/metric   (committee.py, charts.py)

Every number in the report, the deck and the GUI is read back from the
files written under results/ - nothing is retyped anywhere.
"""

import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

# Allow `python src/pipeline.py` and `python -m src.pipeline` alike.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import sklearn

import charts
import committee
from config import (
    KNN_TRAIN_CAP,
    METRICS_DIR,
    RESULTS,
    SEED,
    TABLES_DIR,
    TARGET,
    VAL_FRACTION,
)
from data import load_split
from ensembles import majority_vote, score_fusion
from errors import compute_error_analysis
from evaluate import run_binary_evaluation
from explain import explain
from features import build_preprocessor, encode_fit, encode_transform
from multiclass import run_multiclass
from tuning import tune_threshold


def main(progress=None, include_multiclass=True):
    """Run the full experiment: binary detection, tuning, multiclass, charts.

    Reads the official UNSW-NB15 split, trains the five-model committee,
    evaluates once on the locked test set, and writes all artefacts to
    results/. Re-running with the same seed reproduces identical numbers.

    Parameters
    ----------
    progress : callable, optional
        ``progress(key, label, detail)`` called as each stage starts. The
        GUI uses this to drive its stage list instead of a plain console.
    include_multiclass : bool
        Run the 10-class extension. The GUI exposes this as a checkbox;
        the binary run alone is enough to reproduce the main result.
    """

    def stage(key, label, detail=""):
        """Notify a GUI/progress listener that a stage has started."""
        if progress is not None:
            progress(key, label, detail)

    print("=" * 70)
    print("UNSW-NB15 IDS - Team Masters experiment run")
    print("=" * 70)

    # ---- 1+2. load and preprocess -------------------------------------
    t0 = time.time()
    train, test, cat_cols, num_cols = load_split()
    print(f"loaded train {train.shape}, test {test.shape} in {time.time() - t0:.1f}s")
    stage("load", "Load data", f"train {len(train):,} / test {len(test):,} rows")

    X_train = train[cat_cols + num_cols]
    y_train = train[TARGET].astype(int)
    X_test = test[cat_cols + num_cols]
    y_test = test[TARGET].astype(int)

    pre = build_preprocessor(cat_cols, num_cols)
    print("fitting preprocessing on TRAIN only ...")
    Xtr = encode_fit(pre, X_train)
    Xte = encode_transform(pre, X_test)  # transform only - never fit
    feat_names = list(pre.get_feature_names_out())
    print(f"matrix after encoding: train {Xtr.shape}, test {Xte.shape}")
    stage("prep", "Preprocess (train-only fit)", f"{Xtr.shape[1]} encoded features")

    # ---- 3. train + evaluate the five models ---------------------------
    print("\n" + "=" * 70)
    print("A. BINARY ATTACK DETECTION")
    print("=" * 70)
    results, scores_test, preds_test, timings, models = run_binary_evaluation(
        Xtr, y_train, Xte, y_test
    )
    names = list(models.keys())
    stage("train", "Train and evaluate 5 models", "LogReg, k-NN, Linear SVM, DT, RF")

    # ---- 4. ensembles ---------------------------------------------------
    mv, agreement = majority_vote(preds_test, names, y_test, timings)
    results["Majority Voting (3/5)"] = mv
    print(
        f"[Majority Voting   ] acc={mv['accuracy']:.4f} "
        f"rec={mv['recall']:.4f} F1={mv['f1']:.4f}"
    )

    sf, fused_score = score_fusion(scores_test, names, y_test, timings)
    results["Score Fusion (avg)"] = sf
    print(
        f"[Score Fusion      ] acc={sf['accuracy']:.4f} "
        f"rec={sf['recall']:.4f} F1={sf['f1']:.4f} AUC={sf['roc_auc']:.4f}"
    )
    stage("ensembles", "Majority voting + score fusion", "3/5 hard vote + mean score")

    # ---- 5. explainability ----------------------------------------------
    print("\n--- explainability ---")
    stage("explain", "Explainability", "RF importance, permutation, LR coefficients")
    importance = explain(models, feat_names, Xte, y_test)

    # ---- 6. threshold tuning --------------------------------------------
    print("\n" + "=" * 70)
    print("B. THRESHOLD TUNING (validation split carved from training data)")
    print("=" * 70)
    stage(
        "tune",
        "Threshold tuning on validation",
        "carving a validation split from train",
    )
    _tuning, sweep_df, rec_thr, operating = tune_threshold(
        X_train, y_train, cat_cols, num_cols, fused_score, y_test
    )

    # ---- 6b. error analysis at the selected operating point ---------------
    score_matrix = np.column_stack([scores_test[name] for name in names])
    family = test["attack_cat"].astype(str).str.strip()
    error_analysis, error_by_family = compute_error_analysis(
        y_test.to_numpy(), score_matrix, rec_thr, family.to_numpy()
    )
    error_by_family.to_csv(TABLES_DIR / "error_by_family.csv", index=False)
    with open(METRICS_DIR / "error_analysis.json", "w", encoding="utf-8") as handle:
        json.dump(error_analysis, handle, indent=2)
    stage(
        "error",
        "Error analysis by family",
        f"{error_analysis['missed_attacks']:,} missed / {error_analysis['false_alarms']:,} false alarms",
    )

    # ---- 7. multiclass extension -----------------------------------------
    if include_multiclass:
        print("\n" + "=" * 70)
        print("C. MULTICLASS ATTACK-FAMILY CLASSIFICATION")
        print("=" * 70)
        (
            _mc_models,
            _mc_results,
            _mc_fused_scores,
            mc_fused_pred,
            classes,
            per_class,
            y_test_mc,
        ) = run_multiclass(Xtr, train, test, Xte)
        stage("multiclass", "Multiclass attack-family extension", "10 classes")
    else:
        _mc_models = _mc_results = _mc_fused_scores = None
        mc_fused_pred = classes = per_class = y_test_mc = None
        print("\n(multi-class extension skipped)")
        stage("multiclass", "Multiclass attack-family extension", "skipped")

    # ---- 8a. save artefacts for the demo ---------------------------------
    print("\nsaving trained artefacts for the live demo ...")
    committee.save_committee(pre, models, rec_thr, classes)
    stage(
        "save",
        "Save committee + export charts/tables",
        "results/models, results/tables",
    )

    # ---- 8b. charts --------------------------------------------------------
    order = names + ["Majority Voting (3/5)", "Score Fusion (avg)"]
    charts.model_comparison(results, order)
    charts.confusion_matrices(results, order)
    charts.roc_curves(models, scores_test, fused_score, y_test)
    charts.feature_importance(importance["rf_importance"])
    charts.vote_agreement(agreement, y_test)
    charts.threshold_curve(sweep_df, rec_thr)
    charts.operating_points(y_test, fused_score, operating, rec_thr)
    if include_multiclass:
        charts.multiclass_per_class(per_class, classes)
        charts.multiclass_confusion(y_test_mc, mc_fused_pred, classes)
    stage(
        "charts", "Export figures and metric tables", "results/charts, results/tables"
    )

    # ---- 8c. final export --------------------------------------------------
    metrics_df = pd.DataFrame(results).T
    metrics_df.index.name = "model"
    metrics_df.to_csv(TABLES_DIR / "metrics_summary.csv")
    with open(METRICS_DIR / "metrics_summary.json", "w") as f:
        json.dump(results, f, indent=2)

    # run_metadata records the environment so a reviewer can reproduce the run
    run_meta = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "seed": SEED,
        "train_rows": len(train),
        "test_rows": len(test),
        "train_attack_share": float(y_train.mean()),
        "test_attack_share": float(y_test.mean()),
        "categorical_features": cat_cols,
        "numeric_feature_count": len(num_cols),
        "encoded_feature_count": int(Xtr.shape[1]),
        "knn_train_cap": KNN_TRAIN_CAP,
        "validation_fraction": VAL_FRACTION,
        "model_order": order,
        "inference_ms_per_1k": timings,
    }
    with open(METRICS_DIR / "run_metadata.json", "w") as f:
        json.dump(run_meta, f, indent=2)

    print("\nSaved to results/:")
    for p in sorted(RESULTS.rglob("*")):
        if p.is_file():
            print(" -", p.relative_to(RESULTS))
    print(
        "\n"
        + metrics_df[["accuracy", "precision", "recall", "f1", "roc_auc"]]
        .round(4)
        .to_string()
    )
    stage("done", "Complete", f"threshold {rec_thr:.2f}, results written to results/")


if __name__ == "__main__":
    main()
