"""Export every chart the report and deck need, on a dark canvas.

Each figure function takes the measured results and writes one PNG into
results/charts/. Nothing here computes metrics - it only plots values that
were already measured, so a figure can never disagree with the tables.
"""

import matplotlib

matplotlib.use("Agg")  # headless backend: charts are written, never shown
import matplotlib.pyplot as plt
import numpy as np
from config import CHART_COLORS, CHARTS_DIR, DARK
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def _style():
    """Apply the shared dark-theme matplotlib style used by every chart."""
    plt.rcParams.update(
        {
            "figure.facecolor": DARK,
            "axes.facecolor": DARK,
            "axes.edgecolor": "#33415c",
            "text.color": "white",
            "axes.labelcolor": "white",
            "xtick.color": "#9fb3c8",
            "ytick.color": "#9fb3c8",
            "font.size": 11,
        }
    )


def _save(fig, name):
    """Save a figure to results/charts and close it.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Finished figure to persist.
    name : str
        Output filename inside results/charts/.
    """
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / name, dpi=160, facecolor=DARK)
    plt.close(fig)
    print(f"  chart -> {name}")


def model_comparison(results, order):
    """Grouped bars: recall / precision / F1 per detector."""
    _style()
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(order))
    w = 0.25
    for i, (metric, color) in enumerate(
        [("recall", "#3fb1e8"), ("precision", "#f4a52c"), ("f1", "#46c78c")]
    ):
        ax.bar(
            x + (i - 1) * w,
            [results[n][metric] for n in order],
            w,
            label=metric.capitalize(),
            color=color,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=25, ha="right")
    ax.set_ylim(0.70, 1.0)  # full metric range: precision dips to ~0.76
    ax.set_ylabel("Score")
    ax.set_title("Model comparison on the held-out test set")
    ax.legend(facecolor=DARK)
    ax.grid(axis="y", alpha=0.2)
    _save(fig, "model_comparison.png")


def confusion_matrices(results, order):
    """2x4 grid of per-model confusion matrices with raw counts."""
    _style()
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.5))
    for ax, name in zip(axes.ravel(), order):
        r = results[name]
        cm = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(
                j,
                i,
                f"{v:,}",
                ha="center",
                va="center",
                color="white" if v < cm.max() * 0.6 else "#0d1420",
                fontweight="bold",
            )
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred normal", "Pred attack"], fontsize=8)
        ax.set_yticklabels(["Normal", "Attack"], fontsize=8)
        ax.set_title(name, fontsize=10)
    for ax in axes.ravel()[len(order) :]:
        ax.axis("off")
    fig.suptitle("Confusion matrices - held-out test set", fontsize=14)
    _save(fig, "confusion_matrices.png")


def roc_curves(models, scores_test, fused_score, y_test):
    """ROC curves for the five models plus score fusion (voting has none)."""
    _style()
    fig, ax = plt.subplots(figsize=(7.5, 7))
    series = list(models.keys()) + ["Score Fusion (avg)"]
    for name, color in zip(series, CHART_COLORS):
        s = fused_score if name == "Score Fusion (avg)" else scores_test[name]
        fpr, tpr, _ = roc_curve(y_test, s)
        ax.plot(
            fpr,
            tpr,
            color=color,
            lw=2,
            label=f"{name} ({roc_auc_score(y_test, s):.3f})",
        )
    ax.plot([0, 1], [0, 1], "--", color="#5c6b7f")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curves - held-out test set")
    ax.legend(facecolor=DARK, fontsize=9)
    ax.grid(alpha=0.2)
    _save(fig, "roc_curves.png")


def feature_importance(rf_importance):
    """Top-12 Random Forest feature importances, strongest bar on top."""
    _style()
    fig, ax = plt.subplots(figsize=(11, 8.5))
    top = rf_importance.head(12).iloc[::-1]
    ax.barh([n.split("__", 1)[-1] for n in top.index], top.values, color="#3fb1e8")
    ax.tick_params(axis="y", labelsize=16)
    ax.tick_params(axis="x", labelsize=13)
    ax.set_title("Top 12 features - Random Forest importance", fontsize=17)
    ax.set_xlabel("Importance")
    ax.grid(axis="x", alpha=0.2)
    _save(fig, "feature_importance.png")


def vote_agreement(agreement, y_test):
    """How many models voted 'attack' for normal vs attack records."""
    _style()
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.hist(
        agreement[y_test.values == 0],
        bins=np.arange(7) - 0.5,
        alpha=0.7,
        label="Actual normal",
        color="#46c78c",
    )
    ax.hist(
        agreement[y_test.values == 1],
        bins=np.arange(7) - 0.5,
        alpha=0.7,
        label="Actual attack",
        color="#e35d6a",
    )
    ax.set_xticks(range(6))
    ax.tick_params(labelsize=13)
    ax.set_xlabel("Number of models voting 'attack' (out of 5)")
    ax.set_ylabel("Records")
    ax.set_title("Majority-vote agreement: how often models agree", fontsize=15)
    ax.legend(facecolor=DARK, fontsize=12)
    ax.grid(axis="y", alpha=0.2)
    _save(fig, "vote_agreement.png")


def threshold_curve(sweep_df, recommended_threshold):
    """Validation sweep: recall/precision/F1 vs threshold + chosen point."""
    _style()
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.plot(
        sweep_df["threshold"], sweep_df["recall"], color="#3fb1e8", lw=2, label="Recall"
    )
    ax.plot(
        sweep_df["threshold"],
        sweep_df["precision"],
        color="#f4a52c",
        lw=2,
        label="Precision",
    )
    ax.plot(sweep_df["threshold"], sweep_df["f1"], color="#46c78c", lw=2, label="F1")
    ax.axvline(
        recommended_threshold,
        color="white",
        ls="--",
        lw=1.5,
        label=f"Chosen threshold {recommended_threshold:.2f}",
    )
    ax.axhline(0.80, color="#5c6b7f", ls=":", lw=1.2, label="Precision floor 0.80")
    ax.set_xlabel("Fusion threshold (validation set)")
    ax.set_ylabel("Score")
    ax.set_title("Threshold tuning on validation data (never on the test set)")
    ax.legend(facecolor=DARK, fontsize=9)
    ax.grid(alpha=0.2)
    _save(fig, "threshold_curve.png")


def operating_points(y_test, fused_score, operating, rec_thr):
    """PR curve with the default and tuned operating points marked."""
    _style()
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    prec_c, rec_c, _ = precision_recall_curve(y_test, fused_score)
    ax.plot(rec_c, prec_c, color="#a06ee8", lw=2, label="Score fusion (PR curve)")
    for label, color, marker, key in [
        ("default 0.50", "#f4a52c", "o", "default_0.50"),
        (f"tuned {rec_thr:.2f}", "#46c78c", "s", f"tuned_f1_{rec_thr:.2f}"),
    ]:
        op = operating[key]
        ax.scatter(
            op["recall"],
            op["precision"],
            color=color,
            s=110,
            marker=marker,
            zorder=5,
            label=f"{label} (F1 {op['f1']:.3f})",
        )
    ax.set_xlabel("Recall (attacks caught)")
    ax.set_ylabel("Precision (alerts that are real attacks)")
    ax.set_title("Precision-recall trade-off of the fused score")
    ax.legend(facecolor=DARK, fontsize=9)
    ax.grid(alpha=0.2)
    _save(fig, "operating_points.png")


def multiclass_per_class(per_class, classes):
    """Per-family F1 bars with support counts printed above each bar."""
    _style()
    fig, ax = plt.subplots(figsize=(11, 6))
    rep = per_class["Score Fusion (avg)"]
    f1s = [rep[c]["f1-score"] for c in classes]
    supports = [rep[c]["support"] for c in classes]
    bars = ax.bar(classes, f1s, color="#3fb1e8")
    for b, s in zip(bars, supports):
        # support printed so a low F1 on a tiny family is read in context
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.02,
            f"n={int(s):,}",
            ha="center",
            fontsize=8,
            color="#9fb3c8",
        )
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("F1-score")
    ax.set_title("Multiclass attack-family F1 - score fusion (test set)")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    ax.grid(axis="y", alpha=0.2)
    _save(fig, "multiclass_per_class.png")


def multiclass_confusion(y_test_mc, mc_fused_pred, classes):
    """Row-normalised multiclass confusion matrix (per-family recall)."""
    _style()
    fig, ax = plt.subplots(figsize=(9.5, 8))
    cm = confusion_matrix(y_test_mc, mc_fused_pred, labels=classes)
    # row-normalising turns counts into per-family recall so the huge families
    # do not wash out the rare ones in the colour scale
    cmn = cm / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(
                j,
                i,
                f"{cmn[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if cmn[i, j] < 0.6 else "#0d1420",
            )
    ax.set_xlabel("Predicted family")
    ax.set_ylabel("True family")
    ax.set_title("Multiclass confusion matrix (row-normalised) - score fusion")
    fig.colorbar(im, ax=ax, fraction=0.046)
    _save(fig, "multiclass_confusion.png")
