"""On-demand chart builders for the IDS console.

Every figure is drawn live with matplotlib from results/ data - the GUI
never shows a static PNG file. build() returns a matplotlib Figure; the
GUI embeds it with the TkAgg canvas and its zoom/pan/save toolbar.

Two charts need the models to re-score the 82k-row test set (~30 s), so
the caller passes score_fn() which returns the cached prediction scores:

    score_fn() -> {"y": np.array, "scores": {name: np.array},
                   "fused": np.array, "threshold": float}

Run:  imported by src/gui.py only - not a standalone script.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
)

from .config import (
    CHART_COLORS,
    METRICS_DIR,
    RESULTS,
    TABLES_DIR,
    TARGET,
    TEST_CSV,
    TRAIN_CSV,
)

BG, PANEL, EDGE = "#0d1420", "#131c2b", "#22304a"
TEXT, MUTED, ACCENT = "#e8eef7", "#8fa3bf", "#3fb1e8"
GREEN, RED = "#46c78c", "#e35d6a"

FIGURES_DIR = RESULTS / "figures"

# Charts that must re-score the test set before they can be drawn.
HEAVY = {"roc_curves", "pr_curve"}

_STATIC_CHARTS = [
    ("metrics_bars", "Model comparison - accuracy / precision / recall / F1"),
    ("class_distribution", "Class distribution - train vs test split"),
    ("threshold_curve", "Threshold tuning - validation F1 vs threshold"),
    ("error_by_family", "Missed attacks by attack family"),
    ("rf_importance", "Random Forest feature importance (top 10)"),
    ("perm_importance", "Permutation importance (top 10)"),
    ("lr_coef", "Logistic regression coefficients (top drivers)"),
    ("multiclass_f1", "Multiclass attack-family macro-F1 per model"),
    ("vote_bands", "Committee agreement vs errors"),
    ("roc_curves", "ROC curves - all models + score fusion (slow: ~30 s)"),
    ("pr_curve", "Precision-recall curve - score fusion (slow: ~30 s)"),
]


def load_json(path, default=None):
    """Read a JSON file, returning default when it does not exist yet."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return default if default is not None else {}


def chart_choices():
    """Return [(key, label)] for the chart dropdown.

    Adds one confusion-matrix entry per approach found in
    metrics_summary.json, so the list always matches the latest run.
    """
    choices = list(_STATIC_CHARTS)
    metrics = load_json(METRICS_DIR / "metrics_summary.json", {})
    for name in metrics:
        choices.append((f"confusion:{name}", f"Confusion matrix - {name}"))
    return choices


def _style(fig, ax):
    """Apply the console's dark theme to a figure and its axes."""
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    for spine in ax.spines.values():
        spine.set_color(EDGE)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    return ax


def _finish(fig, ax, title, ylabel=None):
    "_style a single-axes figure, set labels/title and tight layout."
    _style(fig, ax)
    ax.set_title(title, fontsize=10, color=TEXT)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT)
    fig.tight_layout()
    return fig


def _bars_metrics():
    """Grouped bars: accuracy / precision / recall / F1 per approach."""
    metrics = load_json(METRICS_DIR / "metrics_summary.json", {})
    names = list(metrics)
    keys = ["accuracy", "precision", "recall", "f1"]
    labels = ["Accuracy", "Precision", "Recall", "F1"]
    x = np.arange(len(names))
    w = 0.2
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for i, (k, lab) in enumerate(zip(keys, labels)):
        vals = [metrics[n][k] * 100 for n in names]
        ax.bar(
            x + (i - 1.5) * w,
            vals,
            w,
            label=lab,
            color=CHART_COLORS[i % len(CHART_COLORS)],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("score (%)", color=TEXT)
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8, facecolor=PANEL, labelcolor=TEXT)
    ax.grid(axis="y", alpha=0.2, color=MUTED)
    return _finish(fig, ax, "UNSW-NB15 test set - binary detection metrics")


def _bars_class_distribution():
    """Normal vs attack counts for train and test partitions."""
    rows = []
    for path, split in [(TRAIN_CSV, "train"), (TEST_CSV, "test")]:
        s = pd.read_csv(path, usecols=[TARGET])[TARGET].value_counts()
        rows.append((split, int(s.get(0, 0)), int(s.get(1, 0))))
    labels = ["normal", "attack"]
    x = np.arange(2)
    w = 0.35
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    for i, (split, normal, attack) in enumerate(rows):
        ax.bar(
            x + (i - 0.5) * w,
            [normal, attack],
            w,
            label=split,
            color=CHART_COLORS[i % len(CHART_COLORS)],
        )
        for xi, v in zip(x + (i - 0.5) * w, [normal, attack]):
            ax.text(xi, v, f"{v:,}", ha="center", va="bottom", fontsize=7, color=TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("flows", color=TEXT)
    ax.legend(fontsize=8, facecolor=PANEL, labelcolor=TEXT)
    ax.grid(axis="y", alpha=0.2, color=MUTED)
    return _finish(
        fig,
        ax,
        "UNSW-NB15 - class distribution (positive class = attack)",
    )


def _line_threshold_curve():
    """Validation F1 vs fusion threshold with the chosen 0.55 marked."""
    df = pd.read_csv(TABLES_DIR / "threshold_sweep_validation.csv")
    tuning = load_json(METRICS_DIR / "threshold_tuning.json", {})
    best = tuning.get("recommended_threshold", 0.55)
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.plot(
        df["threshold"], df["f1"] * 100, color=ACCENT, lw=1.8, label="validation F1"
    )
    ax.axvline(best, color=RED, ls="--", lw=1.2, label=f"chosen {best:.2f}")
    ax.set_xlabel("fusion threshold", color=TEXT)
    ax.set_ylabel("F1 (%)", color=TEXT)
    ax.set_ylim(80, 100)
    ax.legend(fontsize=8, facecolor=PANEL, labelcolor=TEXT)
    ax.grid(alpha=0.2, color=MUTED)
    return _finish(fig, ax, "Threshold tuning on validation split only")


def _bars_error_by_family():
    """Per-family attack recall; missed counts annotated on the bars."""
    df = pd.read_csv(TABLES_DIR / "error_by_family.csv")
    df = df[df["attacks"] > 0].sort_values("family_recall")
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    colors = [RED if r < 0.95 else CHART_COLORS[2] for r in df["family_recall"]]
    bars = ax.barh(df["family"], df["family_recall"] * 100, color=colors)
    for bar, (_, row) in zip(bars, df.iterrows()):
        ax.text(
            bar.get_width() + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{row['missed']:,} missed / {row['attacks']:,}",
            va="center",
            fontsize=7,
            color=MUTED,
        )
    ax.set_xlabel("recall (%)", color=TEXT)
    ax.set_xlim(0, 118)
    ax.grid(axis="x", alpha=0.2, color=MUTED)
    return _finish(fig, ax, "Missed attacks by family - score fusion @ 0.55")


def _bars_top_features(path, title, n=10):
    """Horizontal bar chart of the top-n rows of a feature CSV."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    val_col = df.columns[-1]
    df = df.head(n).iloc[::-1]  # largest on top
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    ax.barh(
        df.iloc[:, 0]
        .astype(str)
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False),
        df[val_col],
        color=ACCENT,
    )
    ax.set_xlabel(val_col, color=TEXT)
    ax.grid(axis="x", alpha=0.2, color=MUTED)
    return _finish(fig, ax, title)


def _bars_lr_coef():
    """Diverging bar chart: strongest attack vs normal LR coefficients."""
    df = pd.read_csv(TABLES_DIR / "lr_coefficients.csv")
    df = df.reindex(df["coef"].abs().sort_values(ascending=False).index)
    top = pd.concat([df.head(8), df.tail(8)]).iloc[::-1]
    colors = [RED if c > 0 else GREEN for c in top["coef"]]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.barh(
        top["feature"]
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False),
        top["coef"],
        color=colors,
    )
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("log-odds contribution (red = pushes toward attack)", color=TEXT)
    ax.grid(axis="x", alpha=0.2, color=MUTED)
    return _finish(fig, ax, "Logistic regression - strongest feature coefficients")


def _bars_multiclass_f1():
    """Macro-F1 per model on the 10-family attack-classification task."""
    mc = load_json(METRICS_DIR / "multiclass_summary.json", {})
    models = mc.get("models", {})
    names = list(models)
    vals = [models[n]["macro_f1"] * 100 for n in names]
    accs = [models[n]["accuracy"] * 100 for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.bar(x - 0.2, accs, 0.4, label="accuracy", color=CHART_COLORS[0])
    ax.bar(x + 0.2, vals, 0.4, label="macro-F1", color=CHART_COLORS[1])
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("score (%)", color=TEXT)
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8, facecolor=PANEL, labelcolor=TEXT)
    ax.grid(axis="y", alpha=0.2, color=MUTED)
    return _finish(
        fig,
        ax,
        "Multiclass attack-family classification (macro-F1 weights all "
        "10 families equally)",
    )


def _bars_vote_bands():
    """Missed attacks and false alarms per committee vote count."""
    ea = load_json(METRICS_DIR / "error_analysis.json", {})
    bands = ea.get("vote_bands", [])
    votes = [b["votes"] for b in bands]
    missed = [b["missed_attacks"] for b in bands]
    fp = [b["false_alarms"] for b in bands]
    x = np.arange(len(votes))
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.bar(x - 0.2, missed, 0.4, label="missed attacks", color=RED)
    ax.bar(x + 0.2, fp, 0.4, label="false alarms", color=CHART_COLORS[1])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v}/5" for v in votes])
    ax.set_xlabel("models voting attack", color=TEXT)
    ax.set_ylabel("flows", color=TEXT)
    ax.legend(fontsize=8, facecolor=PANEL, labelcolor=TEXT)
    ax.grid(axis="y", alpha=0.2, color=MUTED)
    return _finish(
        fig,
        ax,
        "Errors by committee agreement - more votes attack = fewer misses",
    )


def _heatmap_confusion(name):
    """2x2 confusion matrix with raw counts for one approach."""
    metrics = load_json(METRICS_DIR / "metrics_summary.json", {})
    m = metrics[name]
    cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(
            j,
            i,
            f"{v:,}",
            ha="center",
            va="center",
            fontsize=12,
            color="white" if v > cm.max() * 0.55 else TEXT,
        )
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted normal", "Predicted attack"])
    ax.set_yticklabels(["Actual normal", "Actual attack"])
    ax.set_xlabel("predicted label", color=TEXT)
    ax.set_ylabel("true label", color=TEXT)
    ax.set_title(
        f"{name}\nTN={m['TN']:,}  FP={m['FP']:,}  FN={m['FN']:,}  TP={m['TP']:,}",
        fontsize=9,
        color=TEXT,
    )
    for spine in ax.spines.values():
        spine.set_color(EDGE)
    ax.tick_params(colors=MUTED, labelsize=8)
    fig.patch.set_facecolor(BG)
    fig.tight_layout()
    return fig


def _line_roc_curves(score_fn):
    """ROC curves for all five models plus the fused score."""
    data = score_fn()
    y, scores, fused = data["y"], data["scores"], data["fused"]
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    for i, (name, s) in enumerate(scores.items()):
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(
            fpr,
            tpr,
            color=CHART_COLORS[i % len(CHART_COLORS)],
            lw=1.4,
            label=f"{name} (AUC {auc(fpr, tpr):.3f})",
        )
    fpr, tpr, _ = roc_curve(y, fused)
    ax.plot(
        fpr,
        tpr,
        color="#ffffff",
        lw=2.2,
        ls="--",
        label=f"Score fusion (AUC {auc(fpr, tpr):.3f})",
    )
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls=":")
    ax.set_xlabel("false positive rate", color=TEXT)
    ax.set_ylabel("true positive rate (attack recall)", color=TEXT)
    ax.legend(fontsize=7, facecolor=PANEL, labelcolor=TEXT, loc="lower right")
    ax.grid(alpha=0.2, color=MUTED)
    return _finish(fig, ax, "UNSW-NB15 test set - ROC curves")


def _line_pr_curve(score_fn):
    """Precision-recall curve of the fused attack score."""
    data = score_fn()
    y, fused, thr = data["y"], data["fused"], data["threshold"]
    prec, rec, _ = precision_recall_curve(y, fused)
    ap = average_precision_score(y, fused)
    fig, ax = plt.subplots(figsize=(6.0, 4.6))
    ax.plot(rec, prec, color=ACCENT, lw=2, label=f"score fusion (PR-AUC {ap:.3f})")
    ax.axvline(0.982, color=RED, ls="--", lw=1, label="operating recall ~0.98")
    ax.set_xlabel("recall", color=TEXT)
    ax.set_ylabel("precision", color=TEXT)
    ax.set_ylim(0.6, 1.02)
    ax.legend(fontsize=8, facecolor=PANEL, labelcolor=TEXT)
    ax.grid(alpha=0.2, color=MUTED)
    return _finish(
        fig,
        ax,
        f"UNSW-NB15 test set - precision-recall @ threshold {thr:.2f}",
    )


def build(key, score_fn=None):
    """Build the matplotlib Figure for a chart key.

    Parameters
    ----------
    key : str
        Chart identifier from chart_choices(); "confusion:<name>" selects
        a per-approach confusion matrix.
    score_fn : callable, optional
        Required for HEAVY charts; returns cached test-set scores.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if key.startswith("confusion:"):
        return _heatmap_confusion(key.split(":", 1)[1])
    builders = {
        "metrics_bars": _bars_metrics,
        "class_distribution": _bars_class_distribution,
        "threshold_curve": _line_threshold_curve,
        "error_by_family": _bars_error_by_family,
        "rf_importance": lambda: _bars_top_features(
            TABLES_DIR / "rf_feature_importance.csv",
            "UNSW-NB15 - top Random Forest features (Gini importance)",
        ),
        "perm_importance": lambda: _bars_top_features(
            TABLES_DIR / "permutation_importance.csv",
            "UNSW-NB15 - top permutation-importance features",
        ),
        "lr_coef": _bars_lr_coef,
        "multiclass_f1": _bars_multiclass_f1,
        "vote_bands": _bars_vote_bands,
        "roc_curves": lambda: _line_roc_curves(score_fn),
        "pr_curve": lambda: _line_pr_curve(score_fn),
    }
    return builders[key]()
