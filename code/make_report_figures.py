"""Generate the figures the 4-page report requires.

  submission/figures/confusion_matrix.png - SELECTED detector at its
    validation-frozen threshold, raw counts, labelled axes.
  submission/figures/pr_curve.png         - precision-recall curve of the
    selected detector's attack score, showing alert reliability at
    different recall levels.

The selected model and threshold are read from
results/metrics/validation_selection.json + metrics_summary.json, so the
figures always match the numbers chosen on validation - never hard-coded.

Run:  python code/make_report_figures.py
"""

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    recall_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))

import committee
from config import (
    CAT_COLS,
    DROP_COLS,
    METRICS_DIR,
    SUBMISSION_FIGURES_DIR,
    TARGET,
    TEST_CSV,
)
from models import model_scores

FIG_DIR = SUBMISSION_FIGURES_DIR


def _selected_detector():
    """Return (model_name, threshold) chosen on validation."""
    selection = json.loads(
        (METRICS_DIR / "validation_selection.json").read_text(encoding="utf-8")
    )
    winner = selection["selected_detector"]
    if winner in ("Score Fusion (avg)", "Majority Voting (3/5)"):
        raise ValueError(
            "Report figures require a single-model winner; got "
            f"{winner}. Extend this script for ensemble winners."
        )
    metrics = json.loads(
        (METRICS_DIR / "metrics_summary.json").read_text(encoding="utf-8")
    )
    return winner, float(metrics[winner]["threshold"])


def main():
    """Score the test set once and draw the two report figures."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pre, models, _fusion_threshold = committee.load_committee()
    model_name, threshold = _selected_detector()

    test = pd.read_csv(TEST_CSV)
    num_cols = [c for c in test.columns if c not in DROP_COLS + CAT_COLS]
    X = pre.transform(test[CAT_COLS + num_cols]).astype(np.float32)
    y = test[TARGET].astype(int).to_numpy()

    score = model_scores(models[model_name], X)
    pred = (score >= threshold).astype(int)

    # ---- confusion matrix with counts ----------------------------------
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    cm = np.array([[tn, fp], [fn, tp]])
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(
            j,
            i,
            f"{v:,}",
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            color="white" if v > cm.max() * 0.55 else "#0d1420",
        )
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted normal", "Predicted attack"], fontsize=10)
    ax.set_yticklabels(["Actual normal", "Actual attack"], fontsize=10)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(
        f"UNSW-NB15 test set - {model_name} @ {threshold:.2f}\n"
        f"(TN={tn:,}  FP={fp:,}  FN={fn:,}  TP={tp:,})",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_matrix.png", dpi=200)
    plt.close(fig)

    # ---- precision-recall curve ----------------------------------------
    prec, rec, _ = precision_recall_curve(y, score)
    ap = average_precision_score(y, score)
    operating_recall = recall_score(y, pred, zero_division=0)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.plot(
        rec,
        prec,
        color="#3fb1e8",
        lw=2,
        label=f"{model_name} (average precision = {ap:.3f})",
    )
    ax.axvline(
        operating_recall,
        color="#f4a52c",
        ls="--",
        lw=1,
        label=(f"Chosen threshold {threshold:.2f} (recall = {operating_recall:.3f})"),
    )
    ax.set_xlabel("Recall (attack coverage)")
    ax.set_ylabel("Precision (alert reliability)")
    ax.set_title("UNSW-NB15 test set - precision-recall curve", fontsize=11)
    ax.legend(fontsize=9, loc="lower left")
    ax.set_ylim(0.6, 1.02)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "pr_curve.png", dpi=200)
    plt.close(fig)

    print(f"wrote {FIG_DIR / 'confusion_matrix.png'}")
    print(f"wrote {FIG_DIR / 'pr_curve.png'}")
    print(
        f"{model_name} @ {threshold}: TN={tn} FP={fp} FN={fn} TP={tp} "
        f"(AP={ap:.3f})"
    )


if __name__ == "__main__":
    main()
