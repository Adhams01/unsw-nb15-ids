"""On-demand matplotlib figures for the Qt desktop console.

The active :class:`gui_session.Session` is the source of truth.  Chart
builders receive that session and calculate from its loaded CSV rows,
fitted models, cached scores and in-memory metrics.  They never load a PNG
or a saved chart preview.  The legacy ``build``/``build_custom`` entry
points remain available for callers of the previous GUI, but custom charts
use the same active-session path as the new interface.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from config import (
    CHART_COLORS,
    METRICS_DIR,
    TABLES_DIR,
    TARGET,
    TEST_CSV,
)
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

BG, PANEL, EDGE = "#0b1220", "#121c2e", "#2a3a52"
TEXT, MUTED, ACCENT = "#e8eef7", "#9aaac0", "#5b8cff"
GREEN, RED, AMBER = "#34d399", "#fb7185", "#fbbf24"

MODEL_ORDER = [
    "Logistic Regression",
    "k-NN (k=5)",
    "Linear SVM",
    "Decision Tree",
    "Random Forest",
]
MAJORITY = "Majority Voting (3/5)"
FUSION = "Score Fusion (avg)"


def load_json(path, default=None):
    """Read a JSON result, returning ``default`` when it is unavailable."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {} if default is None else default


def _read_series(path):
    """Read a legacy numeric importance table when compatibility needs it."""
    try:
        return pd.read_csv(path, index_col=0).iloc[:, 0]
    except (OSError, ValueError, IndexError):
        return None


def session_chart_choices(_session=None):
    """Return chart choices for whichever dataset/run is active."""
    return [
        ("metrics", "Model comparison"),
        ("class_distribution", "Class distribution"),
        ("threshold", "Threshold tuning"),
        ("confusion:fusion", "Fusion confusion matrix"),
        ("roc", "ROC curves"),
        ("pr", "Precision–recall curve"),
        ("family_errors", "Misses by attack family"),
        ("vote_bands", "Committee agreement"),
        ("rf_importance", "Random Forest importance"),
        ("permutation_importance", "Permutation importance"),
        ("lr_coefficients", "Logistic regression coefficients"),
    ]


def chart_choices():
    """Return the previous project-mode choices for API compatibility."""
    choices = [
        ("metrics_bars", "Model comparison"),
        ("class_distribution", "Class distribution"),
        ("threshold_curve", "Threshold tuning"),
        ("error_by_family", "Misses by attack family"),
        ("rf_importance", "Random Forest importance"),
        ("perm_importance", "Permutation importance"),
        ("lr_coef", "Logistic regression coefficients"),
        ("multiclass_f1", "Multiclass attack-family macro-F1"),
        ("vote_bands", "Committee agreement"),
        ("roc_curves", "ROC curves"),
        ("pr_curve", "Precision–recall curve"),
    ]
    metrics = load_json(METRICS_DIR / "metrics_summary.json", {})
    choices.extend((f"confusion:{name}", f"Confusion matrix — {name}") for name in metrics)
    return choices


def custom_chart_choices():
    """Return the previous custom-mode choices for API compatibility."""
    return [
        ("custom_metrics", "Model comparison — active CSV run"),
        ("custom_confusion", "Fusion confusion matrix — active CSV run"),
        ("custom_roc", "ROC curves — active CSV run"),
        ("custom_pr", "Precision–recall — active CSV run"),
        ("custom_threshold", "Threshold tuning — active CSV run"),
        ("custom_families", "Misses by family — active CSV run"),
        ("custom_importance", "Random Forest importance — active CSV run"),
        ("custom_perm_importance", "Permutation importance — active CSV run"),
        ("custom_lr_coef", "Logistic regression coefficients — active CSV run"),
        ("custom_vote_bands", "Committee agreement — active CSV run"),
    ]


def _style(fig, ax):
    """Apply the console palette and readable chart typography."""
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    for spine in ax.spines.values():
        spine.set_color(EDGE)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    ax.grid(alpha=0.16, color=MUTED)
    return ax


def _finish(fig, ax, title, xlabel=None, ylabel=None):
    """Finish a single-axis figure with consistent labels and spacing."""
    _style(fig, ax)
    ax.set_title(title, fontsize=12, color=TEXT, pad=12)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT, fontsize=10)
    fig.tight_layout()
    return fig


def _empty(message):
    """Return a useful empty state instead of a broken chart."""
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    _style(fig, ax)
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        color=MUTED,
        fontsize=11,
        transform=ax.transAxes,
        wrap=True,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    return fig


def _source_name(session):
    """Return a display name for the session's data source."""
    return str(getattr(session, "name", "Active data"))


def _operating(session):
    """Return the tuned test operating point for the active session."""
    threshold = float(getattr(session, "threshold", 0.5))
    points = getattr(session, "tuning", {}).get("test_operating_points", {})
    return points.get(f"tuned_f1_{threshold:.2f}", {})


def _metrics_with_tuned_fusion(session):
    """Copy metrics and show fusion at its recommended threshold."""
    results = dict(getattr(session, "results", {}) or {})
    operating = _operating(session)
    if operating and FUSION in results:
        results[FUSION] = {**results[FUSION], **operating}
    return results


def _metrics_figure(session):
    """Compare all five models and the two committee decision rules."""
    results = _metrics_with_tuned_fusion(session)
    names = [name for name in MODEL_ORDER + [MAJORITY, FUSION] if name in results]
    if not names:
        return _empty("Run the pipeline or train on your CSVs to see model metrics.")
    keys = ["accuracy", "precision", "recall", "f1"]
    labels = ["Accuracy", "Precision", "Recall", "F1"]
    x = np.arange(len(names))
    width = 0.2
    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    for index, (key, label_text) in enumerate(zip(keys, labels)):
        values = [float(results[name].get(key, 0) or 0) * 100 for name in names]
        ax.bar(
            x + (index - 1.5) * width,
            values,
            width,
            label=label_text,
            color=CHART_COLORS[index % len(CHART_COLORS)],
        )
    short_names = {
        "Logistic Regression": "LogReg",
        "k-NN (k=5)": "k-NN",
        "Linear SVM": "LinSVM",
        "Decision Tree": "Decision",
        "Random Forest": "RandForest",
        MAJORITY: "Majority",
        FUSION: "Fusion",
    }
    display_names = [short_names.get(name, name) for name in names]
    ax.set_xticks(x)
    ax.set_xticklabels(display_names, rotation=0, ha="center", fontsize=9)
    ax.set_ylim(0, 108)
    ax.legend(fontsize=9, facecolor=PANEL, labelcolor=TEXT, ncol=4, loc="upper center")
    threshold = float(getattr(session, "threshold", 0.5))
    return _finish(
        fig,
        ax,
        f"{_source_name(session)} — five models + committee (fusion @ {threshold:.2f})",
        ylabel="score (%)",
    )


def _class_distribution_figure(session):
    """Show normal/attack counts for train and test without reading PNGs."""
    metadata = getattr(session, "metadata", {}) or {}
    train = getattr(session, "train", None)
    test = getattr(session, "test", None)
    rows = []
    if isinstance(train, pd.DataFrame) and TARGET in train:
        counts = train[TARGET].value_counts()
        rows.append(("Train", int(counts.get(0, 0)), int(counts.get(1, 0))))
    elif metadata.get("train_rows") is not None:
        total = int(metadata["train_rows"])
        attack = round(total * float(metadata.get("train_attack_share", 0)))
        rows.append(("Train", total - attack, attack))
    if isinstance(test, pd.DataFrame) and TARGET in test:
        counts = test[TARGET].value_counts()
        rows.append(("Test", int(counts.get(0, 0)), int(counts.get(1, 0))))
    elif getattr(session, "y_test", None) is not None:
        y = np.asarray(session.y_test).astype(int)
        rows.append(("Test", int((y == 0).sum()), int((y == 1).sum())))
    if not rows:
        return _empty("Class counts will appear after a dataset is loaded.")
    x = np.arange(len(rows))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    normal = [row[1] for row in rows]
    attack = [row[2] for row in rows]
    ax.bar(x - width / 2, normal, width, label="Normal", color=GREEN)
    ax.bar(x + width / 2, attack, width, label="Attack", color=RED)
    for index, row in enumerate(rows):
        ax.text(index - width / 2, row[1], f"{row[1]:,}", ha="center", va="bottom", fontsize=9, color=TEXT)
        ax.text(index + width / 2, row[2], f"{row[2]:,}", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels([row[0] for row in rows])
    ax.set_ylim(0, max(max(normal + attack), 1) * 1.18)
    ax.legend(fontsize=9, facecolor=PANEL, labelcolor=TEXT)
    return _finish(fig, ax, f"{_source_name(session)} — class distribution", ylabel="flows")


def _threshold_figure(session):
    """Plot the validation sweep and the selected threshold."""
    sweep = getattr(session, "sweep", None)
    if sweep is None or getattr(sweep, "empty", True):
        return _empty("No validation sweep is available for this run.")
    threshold = float(getattr(session, "threshold", 0.5))
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for column, label_text, color in [
        ("recall", "Recall", ACCENT),
        ("precision", "Precision", AMBER),
        ("f1", "F1", GREEN),
    ]:
        if column in sweep:
            ax.plot(sweep["threshold"], sweep[column] * 100, lw=2, label=label_text, color=color)
    ax.axvline(threshold, color=RED, ls="--", lw=1.5, label=f"Chosen {threshold:.2f}")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=9, facecolor=PANEL, labelcolor=TEXT, ncol=2)
    return _finish(
        fig,
        ax,
        f"{_source_name(session)} — validation threshold sweep",
        xlabel="fusion threshold",
        ylabel="score (%)",
    )


def _confusion_figure(y, pred, title):
    """Draw a labelled 2×2 confusion matrix with raw counts."""
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    image = ax.imshow(cm, cmap="Blues")
    for (row, column), value in np.ndenumerate(cm):
        ax.text(
            column,
            row,
            f"{value:,}",
            ha="center",
            va="center",
            fontsize=14,
            fontweight="bold",
            color="white" if value > cm.max() * 0.55 else TEXT,
        )
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted normal", "Predicted attack"], fontsize=9)
    ax.set_yticklabels(["Actual normal", "Actual attack"], fontsize=9)
    ax.set_xlabel("Predicted label", color=TEXT)
    ax.set_ylabel("True label", color=TEXT)
    ax.set_title(
        f"{title}\nTN={cm[0, 0]:,}  FP={cm[0, 1]:,}  FN={cm[1, 0]:,}  TP={cm[1, 1]:,}",
        fontsize=11,
        color=TEXT,
    )
    for spine in ax.spines.values():
        spine.set_color(EDGE)
    ax.tick_params(colors=MUTED, labelsize=9)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def _confusion_for_session(session, approach):
    """Build a confusion matrix using the active scores and decisions."""
    data = session.ensure_scores()
    y = data["y"]
    if approach in {"fusion", FUSION, "Score Fusion"}:
        pred = (data["fused"] >= float(session.threshold)).astype(int)
        title = f"Score fusion @ {float(session.threshold):.2f}"
    elif approach in {"majority", MAJORITY, "Majority Voting"}:
        model_names = list(data["scores"])
        votes = np.vstack([data["scores"][name] for name in model_names])
        required_votes = len(model_names) // 2 + 1
        pred = (votes.sum(axis=0) >= required_votes).astype(int)
        title = f"Majority voting ({required_votes}/{len(model_names)})"
    else:
        name = approach
        if name not in data["scores"]:
            results = getattr(session, "results", {}).get(name, {})
            if not results:
                return _empty(f"No confusion data for {name}.")
            cm = np.array([[results["TN"], results["FP"]], [results["FN"], results["TP"]]])
            return _confusion_from_matrix(cm, name)
        pred = (data["scores"][name] >= 0.5).astype(int)
        title = name
    return _confusion_figure(y, pred, f"{_source_name(session)} — {title}")


def _confusion_from_matrix(cm, title):
    """Render a confusion matrix already stored as counts."""
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    image = ax.imshow(cm, cmap="Blues")
    for (row, column), value in np.ndenumerate(cm):
        ax.text(column, row, f"{value:,}", ha="center", va="center", fontsize=14, color="white" if value > cm.max() * 0.55 else TEXT)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted normal", "Predicted attack"])
    ax.set_yticklabels(["Actual normal", "Actual attack"])
    ax.set_title(title, color=TEXT, fontsize=11)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=MUTED)
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    return fig


def _roc_figure(session):
    """Plot ROC curves for the five active models and score fusion."""
    data = session.ensure_scores()
    y = data["y"]
    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    for index, (name, score) in enumerate(data["scores"].items()):
        try:
            fpr, tpr, _ = roc_curve(y, score)
            score_auc = roc_auc_score(y, score)
        except ValueError:
            continue
        ax.plot(fpr, tpr, lw=1.8, color=CHART_COLORS[index % len(CHART_COLORS)], label=f"{name} ({score_auc:.3f})")
    fpr, tpr, _ = roc_curve(y, data["fused"])
    ax.plot(fpr, tpr, lw=2.4, ls="--", color=TEXT, label=f"Score fusion ({roc_auc_score(y, data['fused']):.3f})")
    ax.plot([0, 1], [0, 1], ls=":", color=MUTED, lw=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, facecolor=PANEL, labelcolor=TEXT, loc="lower right")
    return _finish(fig, ax, f"{_source_name(session)} — ROC curves", xlabel="false positive rate", ylabel="attack recall")


def _pr_figure(session):
    """Plot PR curve and mark the actual tuned operating point."""
    data = session.ensure_scores()
    y = np.asarray(data["y"]).astype(int)
    fused = np.asarray(data["fused"])
    threshold = float(session.threshold)
    precision, recall, _ = precision_recall_curve(y, fused)
    ap = average_precision_score(y, fused)
    pred = (fused >= threshold).astype(int)
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    ax.plot(recall, precision, lw=2.2, color=ACCENT, label=f"Average precision (AP) {ap:.3f}")
    ax.scatter(
        [recall_score(y, pred, zero_division=0)],
        [precision_score(y, pred, zero_division=0)],
        s=90,
        color=AMBER,
        zorder=5,
        label=f"Chosen threshold {threshold:.2f}",
    )
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9, facecolor=PANEL, labelcolor=TEXT, loc="lower left")
    return _finish(fig, ax, f"{_source_name(session)} — precision–recall", xlabel="attack recall", ylabel="precision")


def _family_rows(session):
    """Return family error rows from the active error analysis."""
    error = getattr(session, "error", {}) or {}
    rows = error.get("by_family")
    if rows:
        return rows
    by_family = getattr(session, "by_family", None)
    if isinstance(by_family, pd.DataFrame) and not by_family.empty:
        return by_family.to_dict("records")
    return []


def _families_figure(session):
    """Show missed-attack counts, with family recall as supporting context."""
    rows = [row for row in _family_rows(session) if row.get("attacks", 0) > 0]
    if not rows:
        return _empty("No attack-family errors are available for this run.")
    rows = sorted(rows, key=lambda row: int(row.get("missed", 0)), reverse=True)
    names = [str(row["family"]) for row in rows]
    missed = [int(row.get("missed", 0)) for row in rows]
    colors = [RED if value else GREEN for value in missed]
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    bars = ax.barh(names, missed, color=colors)
    largest = max(missed, default=0)
    for bar, row, count in zip(bars, rows, missed):
        recall = row.get("family_recall")
        recall_text = f"{float(recall):.1%} recall" if recall is not None else "no attacks"
        ax.text(
            bar.get_width() + max(0.5, largest * 0.02),
            bar.get_y() + bar.get_height() / 2,
            f"{count:,} missed / {int(row['attacks']):,} · {recall_text}",
            va="center",
            fontsize=8,
            color=MUTED,
        )
    ax.set_xlim(0, max(1, largest * 1.55))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_yticks(range(len(rows)))
    ax.invert_yaxis()
    if len(rows) == 1:
        ax.set_ylim(1.0, -1.0)
    return _finish(fig, ax, f"{_source_name(session)} — missed attacks by family", xlabel="missed attacks")


def _vote_band_rows(session):
    """Return vote-band errors, deriving them if an old result lacks them."""
    error = getattr(session, "error", {}) or {}
    if error.get("vote_bands"):
        return error["vote_bands"]
    data = session.ensure_scores()
    y = np.asarray(data["y"]).astype(int)
    model_names = list(data["scores"])
    scores = np.vstack([data["scores"][name] for name in model_names])
    votes = (scores >= 0.5).sum(axis=0)
    fused_pred = data["fused"] >= float(session.threshold)
    rows = []
    for vote_count in range(len(model_names) + 1):
        mask = votes == vote_count
        rows.append({
            "votes": vote_count,
            "records": int(mask.sum()),
            "missed_attacks": int((mask & (y == 1) & ~fused_pred).sum()),
            "false_alarms": int((mask & (y == 0) & fused_pred).sum()),
        })
    return rows


def _vote_bands_figure(session):
    """Show where fusion errors occur relative to model agreement."""
    rows = _vote_band_rows(session)
    if not rows:
        return _empty("No committee agreement data is available.")
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.bar(x - 0.2, [row["missed_attacks"] for row in rows], 0.4, label="Missed attacks", color=RED)
    ax.bar(x + 0.2, [row["false_alarms"] for row in rows], 0.4, label="False alarms", color=AMBER)
    ax.set_xticks(x)
    model_count = len(getattr(session, "models", {}) or {}) or 5
    ax.set_xticklabels([f"{row['votes']}/{model_count}" for row in rows])
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(fontsize=9, facecolor=PANEL, labelcolor=TEXT)
    return _finish(fig, ax, f"{_source_name(session)} — errors by committee agreement", xlabel="models voting attack", ylabel="flows")


def _feature_series(session, kind):
    """Get an explanation series from the active fitted models or session cache."""
    importance = getattr(session, "importance", {}) or {}
    if kind == "rf":
        if importance.get("rf_importance") is not None:
            return importance["rf_importance"]
        model = (getattr(session, "models", None) or {}).get("Random Forest")
        if model is not None and hasattr(model, "feature_importances_"):
            return pd.Series(model.feature_importances_, index=session.feat_names).sort_values(ascending=False)
    if kind == "permutation":
        if importance.get("permutation") is not None:
            return importance["permutation"]
        method = getattr(session, "ensure_permutation_importance", None)
        if method is not None:
            return method()
    if kind == "lr":
        coefficients = getattr(session, "lr_coefficients", None)
        if isinstance(coefficients, pd.DataFrame) and not coefficients.empty:
            return coefficients
        model = (getattr(session, "models", None) or {}).get("Logistic Regression")
        if model is not None and hasattr(model, "coef_"):
            return pd.DataFrame({"feature": session.feat_names, "coef": model.coef_[0]})
    return None


def _importance_figure(session, kind):
    """Draw RF or permutation feature importance for the active run."""
    series = _feature_series(session, kind)
    if series is None or len(series) == 0:
        return _empty("Explainability data is not available for this run yet.")
    series = pd.Series(series).sort_values(ascending=False).head(12).iloc[::-1]
    names = [str(index).replace("num__", "").replace("cat__", "") for index in series.index]
    title = "Random Forest importance" if kind == "rf" else "Permutation importance"
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.barh(names, series.values, color=ACCENT if kind == "rf" else GREEN)
    return _finish(fig, ax, f"{_source_name(session)} — {title}", xlabel="importance")


def _lr_figure(session):
    """Draw the strongest positive and negative logistic coefficients."""
    coefficients = _feature_series(session, "lr")
    if coefficients is None or getattr(coefficients, "empty", True):
        return _empty("Logistic regression coefficients are not available.")
    frame = coefficients.copy()
    frame = frame.reindex(frame["coef"].abs().sort_values(ascending=False).index)
    top = pd.concat([frame.head(8), frame.tail(8)]).drop_duplicates().iloc[::-1]
    names = top["feature"].astype(str).str.replace("num__", "", regex=False).str.replace("cat__", "", regex=False)
    colors = [RED if value > 0 else GREEN for value in top["coef"]]
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    ax.barh(names, top["coef"], color=colors)
    ax.axvline(0, color=MUTED, lw=1)
    return _finish(fig, ax, f"{_source_name(session)} — logistic regression drivers", xlabel="coefficient (red = attack, green = normal)")


def build_session(key, session):
    """Build one chart from the active session.

    Supported keys are listed by :func:`session_chart_choices`; legacy
    ``confusion:<approach>`` keys are accepted as well.
    """
    if key == "metrics":
        return _metrics_figure(session)
    if key == "class_distribution":
        return _class_distribution_figure(session)
    if key == "threshold":
        return _threshold_figure(session)
    if key.startswith("confusion:"):
        return _confusion_for_session(session, key.split(":", 1)[1])
    if key == "roc":
        return _roc_figure(session)
    if key == "pr":
        return _pr_figure(session)
    if key == "family_errors":
        return _families_figure(session)
    if key == "vote_bands":
        return _vote_bands_figure(session)
    if key == "rf_importance":
        return _importance_figure(session, "rf")
    if key == "permutation_importance":
        return _importance_figure(session, "permutation")
    if key == "lr_coefficients":
        return _lr_figure(session)
    raise KeyError(f"unknown active-session chart: {key}")


def build_custom(key, session):
    """Compatibility wrapper: custom charts always use the active session."""
    mapping = {
        "custom_metrics": "metrics",
        "custom_confusion": "confusion:fusion",
        "custom_roc": "roc",
        "custom_pr": "pr",
        "custom_threshold": "threshold",
        "custom_families": "family_errors",
        "custom_importance": "rf_importance",
        "custom_perm_importance": "permutation_importance",
        "custom_lr_coef": "lr_coefficients",
        "custom_vote_bands": "vote_bands",
    }
    if key not in mapping:
        raise KeyError(f"unknown custom chart: {key}")
    return build_session(mapping[key], session)


class _LegacyProject:
    """Small adapter for callers of the old project-mode chart API."""

    def __init__(self, score_fn):
        """Initialise the embedded figure with the session's score function."""
        self.mode = "project"
        self.name = "Official UNSW-NB15"
        self.results = load_json(METRICS_DIR / "metrics_summary.json", {})
        self.tuning = load_json(METRICS_DIR / "threshold_tuning.json", {})
        self.error = load_json(METRICS_DIR / "error_analysis.json", {})
        self.metadata = load_json(METRICS_DIR / "run_metadata.json", {})
        self.threshold = float(self.tuning.get("recommended_threshold", 0.55))
        self.sweep = pd.read_csv(TABLES_DIR / "threshold_sweep_validation.csv") if (TABLES_DIR / "threshold_sweep_validation.csv").exists() else None
        self.importance = {
            "rf_importance": _read_series(TABLES_DIR / "rf_feature_importance.csv"),
            "permutation": _read_series(TABLES_DIR / "permutation_importance.csv"),
        }
        try:
            self.lr_coefficients = pd.read_csv(TABLES_DIR / "lr_coefficients.csv")
        except OSError:
            self.lr_coefficients = None
        self.models = {}
        self.feat_names = []
        self.train = None
        self.test = pd.read_csv(TEST_CSV)
        self.y_test = self.test[TARGET].astype(int).to_numpy()
        self.families = self.test["attack_cat"].astype(str).to_numpy() if "attack_cat" in self.test else None
        self._score_fn = score_fn
        self._scores = None

    def ensure_scores(self):
        """Return scores supplied by the old GUI callback."""
        if self._scores is None:
            if self._score_fn is None:
                raise ValueError("This chart needs the active model scores.")
            self._scores = self._score_fn()
        return self._scores


_LEGACY_TO_ACTIVE = {
    "metrics_bars": "metrics",
    "class_distribution": "class_distribution",
    "threshold_curve": "threshold",
    "error_by_family": "family_errors",
    "rf_importance": "rf_importance",
    "perm_importance": "permutation_importance",
    "lr_coef": "lr_coefficients",
    "vote_bands": "vote_bands",
    "roc_curves": "roc",
    "pr_curve": "pr",
}


def _multiclass_figure():
    """Render the optional legacy multiclass summary chart."""
    summary = load_json(METRICS_DIR / "multiclass_summary.json", {})
    models = summary.get("models", {})
    if not models:
        return _empty("Run the multiclass extension to see this chart.")
    names = list(models)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.bar(x - 0.2, [models[name].get("accuracy", 0) * 100 for name in names], 0.4, label="Accuracy", color=ACCENT)
    ax.bar(x + 0.2, [models[name].get("macro_f1", 0) * 100 for name in names], 0.4, label="Macro-F1", color=AMBER)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=24, ha="right")
    ax.set_ylim(0, 105)
    ax.legend(facecolor=PANEL, labelcolor=TEXT)
    return _finish(fig, ax, "Multiclass attack-family results", ylabel="score (%)")


def build(key, score_fn=None):
    """Compatibility entry point for the previous GUI.

    New code should call :func:`build_session` with its active ``Session``.
    """
    if hasattr(score_fn, "ensure_scores"):
        session = score_fn
    else:
        session = _LegacyProject(score_fn)
    if key == "multiclass_f1":
        return _multiclass_figure()
    if key.startswith("confusion:"):
        return build_session(key, session)
    active_key = _LEGACY_TO_ACTIVE.get(key, key)
    return build_session(active_key, session)
