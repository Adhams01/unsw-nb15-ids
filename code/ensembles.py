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


def vote_summary(votes):
    """Count records per vote total (0..n_models voting 'attack').

    Parameters
    ----------
    votes : ndarray of int, shape (n_records, n_models)
        Per-model binary votes; 1 means that model flagged an attack.

    Returns
    -------
    dict[int, int]
        Mapping vote-total -> number of records.
    """
    totals = np.asarray(votes).sum(axis=1)
    return {int(v): int((totals == v).sum())
            for v in range(int(totals.max()) + 1)}


def vote_bands(votes, y, decision):
    """Break missed attacks and false alarms down by vote count.

    Parameters
    ----------
    votes : ndarray of int, shape (n_records, n_models)
        Per-model binary votes; 1 means that model flagged an attack.
    y : ndarray of int, shape (n_records,)
        True binary labels (1 = attack).
    decision : ndarray of int, shape (n_records,)
        Final committee decision (1 = alert).

    Returns
    -------
    list[dict]
        One row per possible vote total with records, missed_attacks
        and false_alarms counts.
    """
    votes = np.asarray(votes).astype(int)
    y = np.asarray(y).astype(int)
    decision = np.asarray(decision).astype(int)
    totals = votes.sum(axis=1)
    fn = (y == 1) & (decision == 0)
    fp = (y == 0) & (decision == 1)
    return [
        {
            "votes": int(v),
            "records": int((totals == v).sum()),
            "missed_attacks": int(((totals == v) & fn).sum()),
            "false_alarms": int(((totals == v) & fp).sum()),
        }
        for v in range(votes.shape[1] + 1)
    ]
