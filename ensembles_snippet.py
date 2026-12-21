"""Snippet to paste at the end of code/ensembles.py.

Copy BOTH functions below (not this docstring) into ensembles.py,
after the score_fusion function.
"""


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
