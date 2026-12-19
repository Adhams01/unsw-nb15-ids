"""Evaluation metrics for the binary and multiclass tasks.

binary_metrics() is the single metric definition used everywhere - the
report, the deck and the GUI all read the same numbers. Specificity is
computed by hand because sklearn has no direct helper; it answers "how
much normal traffic did we leave alone", which matters as much as recall
for a security operations centre.
"""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)


def binary_metrics(y_true, pred, score=None):
    """Compute the full binary metric set for one detector.

    Parameters
    ----------
    y_true : array-like
        True binary labels (1 = attack).
    pred : array-like
        Predicted binary labels.
    score : array-like, optional
        Continuous attack score; required for ROC-AUC / PR-AUC.
        Voting (hard labels only) reports NaN rather than a fake value.

    Returns
    -------
    dict
        accuracy, precision, recall, specificity, f1, confusion counts,
        roc_auc and pr_auc.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    m = {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred),
        "recall": recall_score(y_true, pred),
        "specificity": tn / (tn + fp),
        "f1": f1_score(y_true, pred),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "roc_auc": np.nan,
        "pr_auc": np.nan,
    }
    if score is not None:
        m["roc_auc"] = roc_auc_score(y_true, score)
        m["pr_auc"] = average_precision_score(y_true, score)
    return m


def multiclass_metrics(y_true, pred):
    """Macro/weighted metrics for attack-family classification.

    Macro-F1 is the headline: the families are heavily imbalanced (Worms has
    a few dozen test rows), so accuracy alone would hide failures on the
    rare families that matter most.
    """
    return {
        "accuracy": accuracy_score(y_true, pred),
        "macro_f1": f1_score(y_true, pred, average="macro"),
        "weighted_f1": f1_score(y_true, pred, average="weighted"),
        "macro_precision": precision_score(y_true, pred, average="macro",
                                           zero_division=0),
        "macro_recall": recall_score(y_true, pred, average="macro",
                                     zero_division=0),
    }
