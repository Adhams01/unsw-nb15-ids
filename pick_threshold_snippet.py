"""Snippet to paste into code/tuning.py, before def tune_threshold.

numpy and the sklearn metric functions are already imported in
tuning.py, so this works as-is.
"""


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
