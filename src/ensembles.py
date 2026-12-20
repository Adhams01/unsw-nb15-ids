"""Ensemble combination - the two supervisor-requested methods.

Majority voting (hard fusion): each model votes attack/normal independently;
a record is flagged only when at least 3 of the 5 models agree.

Score fusion (soft fusion): the five continuous attack scores are averaged
into one confidence value, which is what makes threshold tuning possible.
"""

import numpy as np

from metrics import binary_metrics

# Contributor: Yassin Sameh - ensemble methods and voting logic

VOTE_THRESHOLD = 3  # of 5 models must vote 'attack'


def majority_vote(preds_test, names, y_test, timings):
    """3-of-5 hard voting over the per-model predictions.

    Returns the metric dict for the committee. No continuous score exists
    for hard voting, so ROC/PR AUC stay NaN - reported honestly.
    """
    vote_stack = np.vstack([preds_test[n] for n in names])
    pred = (vote_stack.sum(axis=0) >= VOTE_THRESHOLD).astype(int)
    agreement = vote_stack.sum(axis=0)  # kept for the agreement chart

    m = binary_metrics(y_test, pred)
    m["train_seconds"] = 0
    # inference costs all five models - reported, not hidden
    m["infer_ms_per_1k"] = round(sum(timings.values()), 2)
    return m, agreement


def score_fusion(scores_test, names, y_test, timings):
    """Average the five attack scores and evaluate at the 0.50 default."""
    fused = np.vstack([scores_test[n] for n in names]).mean(axis=0)
    pred = (fused >= 0.5).astype(int)

    m = binary_metrics(y_test, pred, fused)
    m["train_seconds"] = 0
    m["infer_ms_per_1k"] = round(sum(timings.values()), 2)
    return m, fused
