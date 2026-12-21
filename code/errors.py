"""Break the single locked test evaluation down by attack family and vote band.

Writes results/metrics/error_analysis.json and
results/tables/error_by_family.csv, which the technical report and the
results document read. This analyses the ONE evaluation that already
happened - nothing is retrained or re-tuned, and the test set is not used
to choose anything.

Run:  python src/errors.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import committee
from config import (
    CAT_COLS,
    DROP_COLS,
    METRICS_DIR,
    TABLES_DIR,
    TARGET,
    TEST_CSV,
)
from models import model_scores


def compute_error_analysis(y, scores, threshold, family):
    """Bucket errors of a scored test set by family and vote count.

    Parameters
    ----------
    y : array-like
        True binary labels (1 = attack).
    scores : array-like, shape (n_samples, n_models)
        Per-model attack scores; columns must match the committee order.
    threshold : float
        Fusion threshold (mean attack score).
    family : array-like
        Attack-family label per row (use "Normal" for benign rows).

    Returns
    -------
    out : dict
        Same shape as results/metrics/error_analysis.json.
    by_family : pandas.DataFrame
        Per-family support/attacks/missed/recall.
    """
    raw_y = np.asarray(y)
    if raw_y.ndim != 1 or not np.isin(raw_y, [0, 1]).all():
        raise ValueError(
            "Error analysis requires a one-dimensional binary label vector"
        )
    y = raw_y.astype(int)
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 2 or scores.shape[0] != len(y) or scores.shape[1] == 0:
        raise ValueError("Scores must have shape (n_samples, n_models) matching y")
    if not np.isfinite(scores).all():
        raise ValueError("Error-analysis scores must be finite")
    raw_family = np.asarray(family)
    if raw_family.ndim != 1 or len(raw_family) != len(y):
        raise ValueError("Family labels must be a vector matching y")
    if pd.isna(raw_family).any():
        raise ValueError("Family labels cannot contain missing values")
    family = raw_family.astype(str)
    if not 0 <= float(threshold) <= 1:
        raise ValueError("Fusion threshold must be between 0 and 1")
    votes = (scores >= 0.5).sum(axis=1)
    fused = scores.mean(axis=1)
    decision = (fused >= threshold).astype(int)
    required_votes = scores.shape[1] // 2 + 1
    majority = (votes >= required_votes).astype(int)

    fn = (y == 1) & (decision == 0)
    fp = (y == 0) & (decision == 1)

    rows = []
    for cat in sorted(pd.unique(family)):
        mask = family == cat
        attacks = int(((mask) & (y == 1)).sum())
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
    by_family = pd.DataFrame(rows).sort_values("missed", ascending=False)

    bands = [
        {
            "votes": int(v),
            "records": int((votes == v).sum()),
            "missed_attacks": int(((votes == v) & fn).sum()),
            "false_alarms": int(((votes == v) & fp).sum()),
        }
        for v in range(scores.shape[1] + 1)
    ]

    out = {
        "threshold": float(threshold),
        "test_rows": len(y),
        "missed_attacks": int(fn.sum()),
        "false_alarms": int(fp.sum()),
        "majority_missed_attacks": int(((y == 1) & (majority == 0)).sum()),
        "by_family": rows,
        "vote_bands": bands,
        "worst_family": by_family.iloc[0]["family"] if len(by_family) else "",
    }
    return out, by_family


def analyse():
    """Score the test set with the saved committee and bucket the errors."""

    pre, models, fusion_threshold = committee.load_committee()
    # The report analyses the detector SELECTED on validation, which may be
    # a single model rather than the fusion operating point.
    selection_path = METRICS_DIR / "validation_selection.json"
    winner = "Score Fusion (avg)"
    threshold = fusion_threshold
    if selection_path.exists():
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        winner = selection.get("selected_detector", winner)
        if winner not in ("Score Fusion (avg)", "Majority Voting (3/5)"):
            threshold = float(
                json.loads(
                    (METRICS_DIR / "metrics_summary.json").read_text(
                        encoding="utf-8"
                    )
                )[winner]["threshold"]
            )
    test = pd.read_csv(TEST_CSV)
    num_cols = [c for c in test.columns if c not in DROP_COLS + CAT_COLS]
    X = pre.transform(test[CAT_COLS + num_cols]).astype(np.float32)
    y = test[TARGET].astype(int).to_numpy()
    family = test["attack_cat"].astype(str).str.strip()

    scores = np.column_stack([model_scores(m, X) for m in models.values()])
    if winner == "Score Fusion (avg)":
        out, by_family = compute_error_analysis(y, scores, threshold, family)
    else:
        # Single-model winner: score matrix of one column so the family
        # buckets describe that detector's errors, not the committee's.
        idx = list(models.keys()).index(winner)
        out, by_family = compute_error_analysis(
            y, scores[:, [idx]], threshold, family
        )
        out["selected_model"] = winner
    by_family.to_csv(TABLES_DIR / "error_by_family.csv", index=False)
    with open(METRICS_DIR / "error_analysis.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(
        f"missed {out['missed_attacks']} attacks, "
        f"{out['false_alarms']} false alarms at threshold {threshold:.2f}"
    )
    for r in by_family.to_dict("records"):
        if r["missed"]:
            print(f"  - {r['family']}: {r['missed']} missed of {r['attacks']}")
    print(
        "wrote results/metrics/error_analysis.json "
        "and results/tables/error_by_family.csv"
    )
    return out


if __name__ == "__main__":
    analyse()
