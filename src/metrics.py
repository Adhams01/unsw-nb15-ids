"""Evaluation metrics for the binary and multiclass tasks.

binary_metrics() is the single metric definition used everywhere - the
report, the deck and the GUI all read the same numbers. Specificity is
computed by hand because sklearn has no direct helper; it answers "how
much normal traffic did we leave alone", which matters as much as recall
for a security operations centre.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _validate_binary_inputs(y_true, pred, score=None):
    """Return aligned binary arrays after checking shapes, labels and scores."""
    raw_y = np.asarray(y_true)
    raw_p = np.asarray(pred)
    if not np.isin(raw_y, [0, 1]).all() or not np.isin(raw_p, [0, 1]).all():
        raise ValueError("Binary labels and predictions must contain only 0 and 1")
    y = raw_y.astype(int)
    p = raw_p.astype(int)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p):
        raise ValueError(
            "y_true and pred must be one-dimensional arrays of equal length"
        )
    if not len(y):
        raise ValueError("Metrics require at least one observation")
    if not set(np.unique(y)) <= {0, 1} or not set(np.unique(p)) <= {0, 1}:
        raise ValueError("Binary labels and predictions must contain only 0 and 1")
    s = None
    if score is not None:
        s = np.asarray(score, dtype=float)
        if s.shape != y.shape or not np.isfinite(s).all():
            raise ValueError("Continuous scores must be finite and match y_true")
    return y, p, s


def binary_metrics(y_true, pred, score=None):
    """Compute the full binary metric set for one detector.

    Parameters
    ----------
    y_true : array-like
        True binary labels (1 = attack).
    pred : array-like
        Predicted binary labels.
    score : array-like, optional
        Continuous attack score; required for ROC-AUC and average precision.
        Voting (hard labels only) reports NaN rather than a fake value.
        The legacy ``pr_auc`` key stores average precision (AP), not a
        trapezoidal area-under-the-PR-curve calculation.

    Returns
    -------
    dict
        accuracy, precision, recall, specificity, f1, confusion counts,
        roc_auc and pr_auc. Input shape and label errors raise ValueError.
    """
    y, p, s = _validate_binary_inputs(y_true, pred, score)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    normal_total = tn + fp
    m = {
        "accuracy": accuracy_score(y, p),
        "precision": precision_score(y, p, zero_division=0),
        "recall": recall_score(y, p, zero_division=0),
        "specificity": tn / normal_total if normal_total else 0.0,
        "f1": f1_score(y, p, zero_division=0),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "roc_auc": np.nan,
        "pr_auc": np.nan,
    }
    if s is not None and len(np.unique(y)) == 2:
        m["roc_auc"] = roc_auc_score(y, s)
        m["pr_auc"] = average_precision_score(y, s)
    return m


def multiclass_metrics(y_true, pred, labels=None):
    """Compute accuracy and macro/weighted metrics for attack families.

    Parameters
    ----------
    y_true, pred : array-like
        True and predicted family labels with equal one-dimensional shapes.
    labels : list, optional
        Complete class list. Pass the training classes to keep macro averages
        well-defined when a test split has few or no examples of a family.

    Returns
    -------
    dict
        accuracy, macro_f1, weighted_f1, macro_precision and macro_recall.
    """
    y = np.asarray(y_true)
    p = np.asarray(pred)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p) or not len(y):
        raise ValueError("Multiclass inputs must be non-empty aligned vectors")
    class_labels = list(labels) if labels is not None else None
    return {
        "accuracy": accuracy_score(y, p),
        "macro_f1": f1_score(
            y, p, labels=class_labels, average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(
            y, p, labels=class_labels, average="weighted", zero_division=0
        ),
        "macro_precision": precision_score(
            y, p, labels=class_labels, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            y, p, labels=class_labels, average="macro", zero_division=0
        ),
    }
