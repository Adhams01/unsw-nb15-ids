"""Multiclass attack-family extension (attack_cat, 10 classes).

Beyond "is this an attack", this asks "which family". The features and the
preprocessing are reused unchanged - only the target column swaps from
label to attack_cat, so the comparison stays fair. The committee is trained
once more on the multiclass target, evaluated per model, then combined by
voting (mode) and score fusion (argmax of averaged class scores).
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
)

from config import METRICS_DIR, MULTICLASS_TARGET, TABLES_DIR
from metrics import multiclass_metrics
from models import build_models, class_scores
from train import fit_model


def _align_class_scores(model, X, classes):
    """Align a model's probability columns to the complete training class list.

    A k-NN model fitted on a subsample can lack a rare class. Its probability
    columns then describe only ``model.classes_``; assigning those columns to
    their actual labels prevents a shifted fusion matrix.
    """
    raw = np.asarray(class_scores(model, X), dtype=float)
    model_classes = list(getattr(model, "classes_", []))
    if raw.ndim != 2 or raw.shape[1] != len(model_classes):
        raise ValueError(f"Class score shape does not match classes for {model}")
    if not set(model_classes) <= set(classes):
        raise ValueError("Model predicted a class absent from the training class list")
    aligned = np.zeros((raw.shape[0], len(classes)), dtype=float)
    for source_index, label in enumerate(model_classes):
        aligned[:, classes.index(label)] = raw[:, source_index]
    return aligned


def run_multiclass(Xtr, train, test, Xte):
    """Train and evaluate all models on attack_cat.

    Parameters
    ----------
    Xtr, Xte : array-like
        The SAME encoded matrices used for the binary task.
    train, test : pandas.DataFrame
        Raw frames (attack_cat column is read from here).

    Returns
    -------
    mc_models : dict[str, estimator]
        Fitted multiclass models.
    mc_results : dict[str, dict]
        Metric dict per model plus the two fusion schemes.
    mc_fused_scores, mc_fused_pred : ndarray
        Averaged class-score matrix and argmax predictions.
    classes : list[str]
        Sorted class labels.
    per_class : dict[str, dict]
        classification_report output for fusion and best single model.
    """
    if Xtr.shape[0] != len(train) or Xte.shape[0] != len(test):
        raise ValueError(
            "Multiclass matrices and raw frames must have equal row counts"
        )
    if MULTICLASS_TARGET not in train or MULTICLASS_TARGET not in test:
        raise ValueError(f"Both frames need a '{MULTICLASS_TARGET}' column")
    if train[MULTICLASS_TARGET].isna().any() or test[MULTICLASS_TARGET].isna().any():
        raise ValueError("Multiclass labels cannot contain missing values")
    y_train_mc = train[MULTICLASS_TARGET].astype(str).str.strip()
    y_test_mc = test[MULTICLASS_TARGET].astype(str).str.strip()
    if y_train_mc.empty or y_test_mc.empty:
        raise ValueError("Multiclass labels must be present in both splits")
    classes = sorted(y_train_mc.unique())
    unseen = set(y_test_mc.unique()) - set(classes)
    if unseen:
        raise ValueError(
            f"Test contains classes absent from training: {sorted(unseen)}"
        )
    print(f"{len(classes)} classes: {classes}")

    mc_models = build_models()
    mc_results, mc_scores, mc_preds = {}, {}, {}
    for name, model in mc_models.items():
        import time

        t0 = time.time()
        fit_model(model, name, Xtr, y_train_mc)
        s = _align_class_scores(model, Xte, classes)
        p = np.asarray(model.predict(Xte))
        if not set(p) <= set(classes):
            raise ValueError(f"{name} predicted a class absent from training")
        mc_scores[name], mc_preds[name] = s, p
        r = multiclass_metrics(y_test_mc, p, labels=classes)
        r["train_seconds"] = round(time.time() - t0, 1)
        mc_results[name] = r
        print(
            f"[{name:>20}] acc={r['accuracy']:.4f} "
            f"macroF1={r['macro_f1']:.4f} ({r['train_seconds']}s)"
        )

    # --- voting: mode across the 5 models; exact ties broken by fused score
    classes_arr = np.array(classes)
    counts = np.zeros((len(y_test_mc), len(classes)), dtype=np.float32)
    row_idx = np.arange(len(y_test_mc))
    for n in mc_models:
        # classes_arr is sorted, so searchsorted maps a label to its column
        counts[row_idx, np.searchsorted(classes_arr, mc_preds[n])] += 1
    mc_fused_scores = np.mean([mc_scores[n] for n in mc_models], axis=0)
    # 1e-3 is too small to overturn a real vote difference, large enough to
    # settle a tie deterministically
    mc_vote_pred = classes_arr[(counts + 1e-3 * mc_fused_scores).argmax(axis=1)]
    mc_results["Majority Voting (3/5)"] = {
        **multiclass_metrics(y_test_mc, mc_vote_pred, labels=classes),
        "train_seconds": 0,
    }
    print(
        f"[Majority Voting   ] acc={mc_results['Majority Voting (3/5)']['accuracy']:.4f} "
        f"macroF1={mc_results['Majority Voting (3/5)']['macro_f1']:.4f}"
    )

    # --- score fusion: average class-probability matrix, argmax
    mc_fused_pred = classes_arr[mc_fused_scores.argmax(axis=1)]
    mc_results["Score Fusion (avg)"] = {
        **multiclass_metrics(y_test_mc, mc_fused_pred, labels=classes),
        "train_seconds": 0,
    }
    r = mc_results["Score Fusion (avg)"]
    print(f"[Score Fusion      ] acc={r['accuracy']:.4f} macroF1={r['macro_f1']:.4f}")

    # per-class report for the fused model and the best single model - kept
    # on purpose because the committee does NOT win on macro-F1
    best_single = max(mc_models, key=lambda n: mc_results[n]["macro_f1"])
    per_class = {}
    for label, pred in [
        ("Score Fusion (avg)", mc_fused_pred),
        (best_single, mc_preds[best_single]),
    ]:
        rep = classification_report(
            y_test_mc, pred, labels=classes, output_dict=True, zero_division=0
        )
        per_class[label] = rep
        rows = [
            {
                "model": label,
                "class": c,
                "precision": rep[c]["precision"],
                "recall": rep[c]["recall"],
                "f1": rep[c]["f1-score"],
                "support": int(rep[c]["support"]),
            }
            for c in classes
        ]
        pd.DataFrame(rows).to_csv(
            TABLES_DIR / f"multiclass_per_class_{label.split()[0].lower()}.csv",
            index=False,
        )

    with open(METRICS_DIR / "multiclass_summary.json", "w") as f:
        json.dump(
            {
                "classes": classes,
                "train_distribution": y_train_mc.value_counts().to_dict(),
                "test_distribution": y_test_mc.value_counts().to_dict(),
                "models": mc_results,
                "best_single_model": best_single,
                "per_class": per_class,
            },
            f,
            indent=2,
        )

    return (
        mc_models,
        mc_results,
        mc_fused_scores,
        mc_fused_pred,
        classes,
        per_class,
        y_test_mc,
    )
