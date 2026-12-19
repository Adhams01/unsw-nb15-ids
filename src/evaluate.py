"""Binary evaluation: train the committee, score the test set once.

Produces per-model metrics, keeps every model's continuous score (needed
for fusion and ROC curves) and every hard prediction (needed for majority
voting). The test set is scored exactly once - no tuning happens here.
"""

import time

from .metrics import binary_metrics
from .models import build_models, model_scores
from .train import fit_model


def run_binary_evaluation(Xtr, y_train, Xte, y_test):
    """Train all five models and evaluate each on the test set.

    Parameters
    ----------
    Xtr, Xte : array-like
        Encoded train/test matrices (preprocessing already fitted on train).
    y_train, y_test : pandas.Series
        Binary labels for train and test.

    Returns
    -------
    results : dict[str, dict]
        Metric dict per model name.
    scores_test : dict[str, ndarray]
        Continuous attack score per model on the test set.
    preds_test : dict[str, ndarray]
        Hard 0/1 prediction per model at the default 0.50 point.
    timings : dict[str, float]
        Inference cost in ms per 1,000 records per model.
    """
    # Shape and class-count checks: a misaligned matrix or a single-class
    # split must fail here, not silently produce meaningless metrics.
    assert Xtr.shape[0] == len(y_train), "train matrix/label length mismatch"
    assert Xte.shape[0] == len(y_test), "test matrix/label length mismatch"
    assert Xtr.shape[1] == Xte.shape[1], "train/test feature count mismatch"
    assert set(y_train.unique()) == {0, 1}, "train labels must contain both classes"
    assert set(y_test.unique()) == {0, 1}, "test labels must contain both classes"

    models = build_models()
    results, scores_test, preds_test, timings = {}, {}, {}, {}

    for name, model in models.items():
        t0 = time.time()
        fit_model(model, name, Xtr, y_train)
        train_s = time.time() - t0

        t0 = time.time()
        s = model_scores(model, Xte)
        infer_s = time.time() - t0
        p = (s >= 0.5).astype(int)  # untuned baseline operating point

        m = binary_metrics(y_test, p, s)
        m["train_seconds"] = round(train_s, 1)
        # ms per 1k records: the throughput figure a SOC would ask for
        m["infer_ms_per_1k"] = round(infer_s / len(Xte) * 1000 * 1000, 2)
        results[name], scores_test[name], preds_test[name] = m, s, p
        timings[name] = m["infer_ms_per_1k"]
        print(
            f"[{name:>20}] acc={m['accuracy']:.4f} rec={m['recall']:.4f} "
            f"prec={m['precision']:.4f} F1={m['f1']:.4f} "
            f"AUC={m['roc_auc']:.4f} ({m['train_seconds']}s)"
        )

    return results, scores_test, preds_test, timings, models
