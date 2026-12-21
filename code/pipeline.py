"""Main pipeline - the one command that reproduces every reported number.

Run:  python code/pipeline.py        (from the repository root)

Protocol (chosen to avoid every form of test-set leakage):
  1. load the official UNSW-NB15 split                      (data.py)
  2. carve a stratified fit/validation split from TRAIN only
  3. fit preprocessing on the fit part ONLY                 (features.py)
  4. train the five classifiers on the fit part             (train.py)
  5. select every model threshold + the final detector on
     VALIDATION only                                        (this file)
  6. score the locked test set exactly once                 (evaluate.py)
  7. re-score test with the 1,302 train-overlapping rows removed
  8. explainability + per-family error analysis             (explain.py, errors.py)
  9. multiclass attack-family extension                     (multiclass.py)
 10. save committee + export every chart/metric             (committee.py, charts.py)

Model selection, baseline choice and every threshold are fixed on the
validation split BEFORE the test set is touched. The test set is scored
once per model; nothing about it feeds back into any choice.
"""

import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

# Allow `python code/pipeline.py` and `python -m code.pipeline` alike.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import charts
import committee
import numpy as np
import pandas as pd
import sklearn
from config import (
    BOOTSTRAP_N,
    KNN_TRAIN_CAP,
    METRICS_DIR,
    RESULTS,
    SAFETY_FIRST_PRECISION_FLOOR,
    SEED,
    TABLES_DIR,
    TARGET,
    THRESHOLD_GRID,
    VAL_FRACTION,
)
from data import count_feature_overlap, load_split
from errors import compute_error_analysis
from explain import explain
from features import build_preprocessor, encode_fit, encode_transform
from metrics import binary_metrics
from models import build_models, model_scores
from multiclass import run_multiclass
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from train import fit_all
from tuning import bootstrap_ci

SELECTION_RULE = (
    "Every candidate threshold was chosen on the 20% validation split "
    "(stratified from the official training file, never touching test) by "
    "maximising F1 over the 0.05-0.95 grid. Candidates: the five single "
    "models at their own best threshold, score fusion at its best "
    "threshold, and 3-of-5 majority voting over the members' tuned "
    "predictions. The reported detector is the candidate with the highest "
    "validation F1; ties break on higher recall, then fixed model order. "
    "The test set was scored once, after this selection was frozen."
)


def _metrics_at(y, score, threshold):
    """binary_metrics for a continuous score at one decision threshold."""
    return binary_metrics(y, (np.asarray(score) >= threshold).astype(int), score)


def _sweep_best_f1(y, score):
    """Return (threshold, metrics) maximising F1 on the given labels/score."""
    best = None
    for t in THRESHOLD_GRID:
        pred = (np.asarray(score) >= float(t)).astype(int)
        f1 = f1_score(y, pred, zero_division=0)
        if best is None or f1 > best[0]:
            best = (f1, float(t))
    thr = best[1]
    return thr, _metrics_at(y, score, thr)


def _val_metrics_for_candidates(y_val, val_scores, names):
    """Validation metrics + chosen threshold for every candidate detector.

    Singles and fusion get a per-candidate threshold swept on validation;
    voting has no continuous score, so its members vote at their own tuned
    thresholds (3-of-5 rule).
    """
    candidates = {}
    member_val_preds = {}
    for name in names:
        thr, met = _sweep_best_f1(y_val, val_scores[name])
        candidates[name] = {"threshold": thr, "metrics": met}
        member_val_preds[name] = (np.asarray(val_scores[name]) >= thr).astype(int)

    fused_val = np.mean([val_scores[n] for n in names], axis=0)
    fthr, fmet = _sweep_best_f1(y_val, fused_val)
    candidates["Score Fusion (avg)"] = {"threshold": fthr, "metrics": fmet}
    # safety-first operating point on validation (precision floor respected)
    safe_rows = []
    for t in THRESHOLD_GRID:
        pred = (fused_val >= float(t)).astype(int)
        prec = precision_score(y_val, pred, zero_division=0)
        rec = recall_score(y_val, pred, zero_division=0)
        if prec >= SAFETY_FIRST_PRECISION_FLOOR:
            safe_rows.append((float(t), rec, f1_score(y_val, pred, zero_division=0)))
    safety_thr = max(safe_rows, key=lambda r: (r[1], r[2]))[0] if safe_rows else fthr

    votes_val = sum(member_val_preds[n] for n in names)
    vpred_val = (votes_val >= len(names) // 2 + 1).astype(int)
    candidates["Majority Voting (3/5)"] = {
        "threshold": None,
        "metrics": binary_metrics(y_val, vpred_val, None),
    }
    return candidates, safety_thr


def _test_metrics_for_candidates(y_test, test_scores, names, candidates, fused_test):
    """Score each candidate ONCE on test at its validation-frozen threshold."""
    out = {}
    member_test_preds = {}
    for name in names:
        thr = candidates[name]["threshold"]
        pred = (np.asarray(test_scores[name]) >= thr).astype(int)
        member_test_preds[name] = pred
        out[name] = binary_metrics(y_test, pred, test_scores[name])
        out[name]["threshold"] = thr

    fthr = candidates["Score Fusion (avg)"]["threshold"]
    fpred = (fused_test >= fthr).astype(int)
    out["Score Fusion (avg)"] = binary_metrics(y_test, fpred, fused_test)
    out["Score Fusion (avg)"]["threshold"] = fthr

    vpred = (
        sum(member_test_preds[n] for n in names) >= len(names) // 2 + 1
    ).astype(int)
    out["Majority Voting (3/5)"] = binary_metrics(y_test, vpred, None)
    out["Majority Voting (3/5)"]["threshold"] = None
    return out, member_test_preds


def _overlap_free_mask(train, test, cat_cols, num_cols):
    """Boolean mask of test rows whose feature vector is absent from train."""
    feature_cols = list(cat_cols) + list(num_cols)
    train_hashes = pd.util.hash_pandas_object(
        train[feature_cols], index=False
    ).to_numpy()
    test_hashes = pd.util.hash_pandas_object(
        test[feature_cols], index=False
    ).to_numpy()
    shared = count_feature_overlap(train, test, feature_cols)
    keep = ~np.isin(test_hashes, np.unique(train_hashes))
    return keep, int((~keep).sum()), shared


def _metrics_on_mask(y, pred, score, mask):
    """binary_metrics restricted to a row mask (score may be None)."""
    y_m = np.asarray(y)[mask]
    p_m = np.asarray(pred)[mask]
    s_m = None if score is None else np.asarray(score)[mask]
    return binary_metrics(y_m, p_m, s_m)


def _error_analysis_for_winner(y_test, winner, test_scores, candidates, family,
                               score_matrix, fused_test, fusion_thr):
    """Per-family error profile of the SELECTED detector on the test set."""
    if winner == "Score Fusion (avg)":
        out, by_family = compute_error_analysis(
            y_test, score_matrix, fusion_thr, family
        )
        out["selected_model"] = winner
        return out, by_family
    if winner == "Majority Voting (3/5)":
        names = list(test_scores.keys())
        member_preds = [
            (np.asarray(test_scores[n]) >= candidates[n]["threshold"]).astype(int)
            for n in names
        ]
        decision = (sum(member_preds) >= len(names) // 2 + 1).astype(int)
        score = None
        thr = None
    else:
        score = np.asarray(test_scores[winner])
        thr = candidates[winner]["threshold"]
        decision = (score >= thr).astype(int)
    y = np.asarray(y_test)
    fn = (y == 1) & (decision == 0)
    fp = (y == 0) & (decision == 1)
    rows = []
    fam = np.asarray(family).astype(str)
    for cat in sorted(pd.unique(fam)):
        mask = fam == cat
        attacks = int((mask & (y == 1)).sum())
        missed = int((mask & fn).sum())
        rows.append(
            {
                "family": cat,
                "test_support": int(mask.sum()),
                "attacks": attacks,
                "missed": missed,
                "family_recall": (attacks - missed) / attacks if attacks else None,
            }
        )
    by_family = pd.DataFrame(rows).sort_values(
        ["missed", "family"], ascending=[False, True]
    )
    out = {
        "selected_model": winner,
        "threshold": thr,
        "test_rows": len(y),
        "missed_attacks": int(fn.sum()),
        "false_alarms": int(fp.sum()),
        "by_family": rows,
        "vote_bands": [],
        "worst_family": by_family.iloc[0]["family"] if len(by_family) else "",
    }
    return out, by_family


def main(progress=None, include_multiclass=True):
    """Run the full experiment under the validation-frozen protocol.

    Reads the official UNSW-NB15 split, splits train into fit/validation,
    fits preprocessing on the fit part only, trains the committee there,
    selects thresholds and the final detector on validation, scores the
    locked test set once, and writes all artefacts to results/.
    """

    def stage(key, label, detail=""):
        """Notify a GUI/progress listener that a stage has started."""
        if progress is not None:
            progress(key, label, detail)

    print("=" * 70)
    print("UNSW-NB15 IDS - Team Masters experiment run")
    print("=" * 70)

    # ---- 1. load ---------------------------------------------------------
    t0 = time.time()
    train, test, cat_cols, num_cols = load_split()
    print(f"loaded train {train.shape}, test {test.shape} in {time.time() - t0:.1f}s")
    stage("load", "Load data", f"train {len(train):,} / test {len(test):,} rows")

    y_train = train[TARGET].astype(int)
    y_test = test[TARGET].astype(int)
    feature_cols = list(cat_cols) + list(num_cols)

    # ---- 2. fit/validation split BEFORE any fitting ----------------------
    idx_fit, idx_val = train_test_split(
        np.arange(len(train)),
        test_size=VAL_FRACTION,
        random_state=SEED,
        stratify=y_train,
    )
    fit_df = train.iloc[idx_fit].reset_index(drop=True)
    val_df = train.iloc[idx_val].reset_index(drop=True)
    y_fit = y_train.iloc[idx_fit].reset_index(drop=True)
    y_val = y_train.iloc[idx_val].reset_index(drop=True)
    print(
        f"fit/validation split: fit {len(y_fit):,} / val {len(y_val):,} "
        f"(stratified, seed {SEED})"
    )
    stage(
        "split",
        "Fit/validation split",
        f"{len(y_fit):,} fit / {len(y_val):,} validation rows",
    )

    # ---- 3. preprocessing fitted on the fit part ONLY --------------------
    pre = build_preprocessor(cat_cols, num_cols)
    print("fitting preprocessing on the FIT split only ...")
    X_fit = encode_fit(pre, fit_df[feature_cols])
    X_val = encode_transform(pre, val_df[feature_cols])
    Xte = encode_transform(pre, test[feature_cols])  # transform only
    feat_names = list(pre.get_feature_names_out())
    print(f"matrix after encoding: fit {X_fit.shape}, val {X_val.shape}, test {Xte.shape}")
    stage("prep", "Preprocess (fit-split only)", f"{X_fit.shape[1]} encoded features")

    # ---- 4. train the five models on the fit part ------------------------
    print("\n" + "=" * 70)
    print("A. MODEL TRAINING (fit split only)")
    print("=" * 70)
    models = build_models()
    t0 = time.time()
    fit_all(models, X_fit, y_fit)
    print(f"all models fitted in {time.time() - t0:.1f}s")
    names = list(models.keys())
    stage("train", "Train 5 models", "on fit split only")

    # ---- 5. score validation AND test once -------------------------------
    val_scores = {n: model_scores(m, X_val) for n, m in models.items()}
    test_scores = {n: model_scores(m, Xte) for n, m in models.items()}
    fused_val = np.mean([val_scores[n] for n in names], axis=0)
    fused_test = np.mean([test_scores[n] for n in names], axis=0)

    candidates_val, safety_val_thr = _val_metrics_for_candidates(
        y_val.to_numpy(), val_scores, names
    )
    results_test, member_test_preds = _test_metrics_for_candidates(
        y_test.to_numpy(), test_scores, names, candidates_val, fused_test
    )

    # selection on validation only
    order_candidates = names + ["Score Fusion (avg)", "Majority Voting (3/5)"]
    val_f1 = {
        n: candidates_val[n]["metrics"]["f1"] for n in order_candidates
    }
    winner = max(
        order_candidates,
        key=lambda n: (
            val_f1[n],
            candidates_val[n]["metrics"]["recall"],
            -order_candidates.index(n),
        ),
    )
    baseline = max(names, key=lambda n: (val_f1[n], -names.index(n)))
    fusion_thr = candidates_val["Score Fusion (avg)"]["threshold"]

    print("\nvalidation F1 (thresholds frozen here):")
    for n in order_candidates:
        m = candidates_val[n]["metrics"]
        thr = candidates_val[n]["threshold"]
        print(
            f"  {n:>22} thr={thr if thr is not None else 'vote'} "
            f"F1={m['f1']:.4f} P={m['precision']:.4f} R={m['recall']:.4f}"
        )
    print(f"baseline (best single on val): {baseline}")
    print(f"SELECTED detector: {winner}")
    stage(
        "select",
        "Validation-only selection",
        f"baseline {baseline}, selected {winner}",
    )

    # ---- 6. test operating points for fusion (evaluated once) ------------
    operating = {
        "default_0.50": _metrics_at(y_test, fused_test, 0.5),
        f"tuned_f1_{fusion_thr:.2f}": _metrics_at(y_test, fused_test, fusion_thr),
        f"safety_first_{safety_val_thr:.2f}": _metrics_at(
            y_test, fused_test, safety_val_thr
        ),
    }

    # ---- 7. overlap-free test re-evaluation -------------------------------
    keep_mask, n_overlap, n_shared_hashes = _overlap_free_mask(
        train, test, cat_cols, num_cols
    )
    print(
        f"\noverlap-free test eval: dropping {n_overlap:,} of {len(test):,} "
        f"test rows ({n_shared_hashes:,} shared feature hashes)"
    )
    overlap_excluded = {"rows_removed": n_overlap, "rows_kept": int(keep_mask.sum())}
    for n in order_candidates:
        if n == "Majority Voting (3/5)":
            member_preds = [member_test_preds[m] for m in names]
            pred = (sum(member_preds) >= len(names) // 2 + 1).astype(int)
            score = None
        elif n == "Score Fusion (avg)":
            pred = (fused_test >= fusion_thr).astype(int)
            score = fused_test
        else:
            thr = candidates_val[n]["threshold"]
            pred = (np.asarray(test_scores[n]) >= thr).astype(int)
            score = test_scores[n]
        overlap_excluded[n] = _metrics_on_mask(
            y_test.to_numpy(), pred, score, keep_mask
        )
    stage(
        "overlap",
        "Overlap-free test re-evaluation",
        f"{n_overlap:,} shared rows removed",
    )

    ci = bootstrap_ci(
        y_test.to_numpy(), fused_test, fusion_thr, n=BOOTSTRAP_N
    )
    print(
        "bootstrap 95% CI @ fusion operating point:",
        {k: [round(a, 4), round(b, 4)] for k, (a, b) in ci.items()},
    )

    # ---- 8. explainability + error analysis -------------------------------
    print("\n--- explainability ---")
    stage("explain", "Explainability", "RF importance, permutation, LR coefficients")
    importance = explain(models, feat_names, Xte, y_test)

    score_matrix = np.column_stack([test_scores[n] for n in names])
    family = test["attack_cat"].astype(str).str.strip()
    error_analysis, error_by_family = _error_analysis_for_winner(
        y_test.to_numpy(),
        winner,
        test_scores,
        candidates_val,
        family.to_numpy(),
        score_matrix,
        fused_test,
        fusion_thr,
    )
    error_by_family.to_csv(TABLES_DIR / "error_by_family.csv", index=False)
    with open(METRICS_DIR / "error_analysis.json", "w", encoding="utf-8") as handle:
        json.dump(error_analysis, handle, indent=2)
    stage(
        "error",
        "Error analysis by family",
        f"{error_analysis['missed_attacks']:,} missed / {error_analysis['false_alarms']:,} false alarms",
    )

    # ---- 9. multiclass extension (same fit split, test scored once) -------
    if include_multiclass:
        print("\n" + "=" * 70)
        print("B. MULTICLASS ATTACK-FAMILY CLASSIFICATION")
        print("=" * 70)
        (
            _mc_models,
            _mc_results,
            _mc_fused_scores,
            mc_fused_pred,
            classes,
            per_class,
            y_test_mc,
        ) = run_multiclass(X_fit, fit_df, test, Xte)
        stage("multiclass", "Multiclass attack-family extension", "10 classes")
    else:
        _mc_models = _mc_results = _mc_fused_scores = None
        mc_fused_pred = classes = per_class = y_test_mc = None
        print("\n(multi-class extension skipped)")
        stage("multiclass", "Multiclass attack-family extension", "skipped")

    # ---- 10a. save artefacts for the demo ---------------------------------
    print("\nsaving trained artefacts for the live demo ...")
    committee.save_committee(pre, models, fusion_thr, classes)
    stage(
        "save",
        "Save committee + export charts/tables",
        "results/models, results/tables",
    )

    # ---- 10b. charts -------------------------------------------------------
    order = names + ["Majority Voting (3/5)", "Score Fusion (avg)"]
    charts.model_comparison(results_test, order)
    charts.confusion_matrices(results_test, order)
    charts.roc_curves(models, test_scores, fused_test, y_test)
    charts.feature_importance(importance["rf_importance"])
    agreement = sum(member_test_preds[n] for n in names)
    charts.vote_agreement(agreement, y_test)
    sweep_records = [
        {
            "threshold": float(t),
            "precision": precision_score(
                y_val, (fused_val >= float(t)).astype(int), zero_division=0
            ),
            "recall": recall_score(
                y_val, (fused_val >= float(t)).astype(int), zero_division=0
            ),
            "f1": f1_score(
                y_val, (fused_val >= float(t)).astype(int), zero_division=0
            ),
            "accuracy": accuracy_score(
                y_val, (fused_val >= float(t)).astype(int)
            ),
        }
        for t in THRESHOLD_GRID
    ]
    sweep_df = pd.DataFrame(sweep_records)
    sweep_df.to_csv(TABLES_DIR / "threshold_sweep_validation.csv", index=False)
    charts.threshold_curve(sweep_df, fusion_thr)
    charts.operating_points(y_test, fused_test, operating, fusion_thr)
    if include_multiclass:
        charts.multiclass_per_class(per_class, classes)
        charts.multiclass_confusion(y_test_mc, mc_fused_pred, classes)
    stage(
        "charts", "Export figures and metric tables", "results/charts, results/tables"
    )

    # ---- 10c. final export --------------------------------------------------
    metrics_df = pd.DataFrame(results_test).T
    metrics_df.index.name = "model"
    metrics_df.to_csv(TABLES_DIR / "metrics_summary.csv")
    with open(METRICS_DIR / "metrics_summary.json", "w") as f:
        json.dump(results_test, f, indent=2)

    val_record = {
        "selection_rule": SELECTION_RULE,
        "fit_rows": len(y_fit),
        "validation_rows": len(y_val),
        "test_rows": len(y_test),
        "preprocessing_fit": "fit split only (80% of official train)",
        "candidates": {
            n: {
                "threshold": candidates_val[n]["threshold"],
                "metrics": {
                    k: (None if isinstance(v, float) and np.isnan(v) else v)
                    for k, v in candidates_val[n]["metrics"].items()
                },
            }
            for n in order_candidates
        },
        "baseline_single_model": baseline,
        "selected_detector": winner,
        "fusion_safety_first_threshold": float(safety_val_thr),
    }
    with open(METRICS_DIR / "validation_selection.json", "w", encoding="utf-8") as f:
        json.dump(val_record, f, indent=2)

    tuning_record = {
        "selection_rule": SELECTION_RULE,
        "fit_rows": len(y_fit),
        "validation_rows": len(y_val),
        "threshold_grid": [float(t) for t in THRESHOLD_GRID],
        "fusion_threshold": float(fusion_thr),
        "fusion_safety_first_threshold": float(safety_val_thr),
        "safety_first_precision_floor": SAFETY_FIRST_PRECISION_FLOOR,
        "test_operating_points": operating,
        "overlap_excluded": overlap_excluded,
        "recommended_threshold": float(fusion_thr),
        "bootstrap_ci_95": ci,
        "bootstrap_resamples": BOOTSTRAP_N,
    }
    with open(METRICS_DIR / "threshold_tuning.json", "w") as f:
        json.dump(tuning_record, f, indent=2)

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
        "fit_rows": len(y_fit),
        "validation_rows": len(y_val),
        "train_attack_share": float(y_train.mean()),
        "test_attack_share": float(y_test.mean()),
        "categorical_features": cat_cols,
        "numeric_feature_count": len(num_cols),
        "encoded_feature_count": int(X_fit.shape[1]),
        "knn_train_cap": KNN_TRAIN_CAP,
        "validation_fraction": VAL_FRACTION,
        "model_order": order,
        "selected_detector": winner,
        "baseline_single_model": baseline,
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
    stage(
        "done",
        "Complete",
        f"selected {winner}, fusion threshold {fusion_thr:.2f}, "
        "results written to results/",
    )
    return results_test


if __name__ == "__main__":
    main()
