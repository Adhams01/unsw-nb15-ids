"""The five classifiers that form the committee, plus score helpers.

All models are scikit-learn classifiers trained on the same encoded matrix.
Depth/leaf limits on the trees are regularisation - they stop a single deep
tree memorising individual flows in a 175k-row dataset.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from config import SEED

# Contributor: Maged - model definitions and hyperparameters

def build_models():
    """Return the five classifiers in reporting order.

    Returns
    -------
    dict[str, estimator]
        Unfitted models keyed by display name.
    """
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, C=1.0, random_state=SEED
        ),
        "k-NN (k=5)": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "Linear SVM": LinearSVC(C=1.0, max_iter=5000, random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=20, min_samples_leaf=50, random_state=SEED
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=SEED
        ),
    }


def sigmoid(x):
    """Squash a margin score into [0, 1]."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def model_scores(model, X):
    """Attack score in [0, 1] for any model type.

    predict_proba where available; LinearSVC has none, so its decision margin
    is passed through a sigmoid. That approximation is declared as a
    limitation in the report.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return sigmoid(model.decision_function(X))


def class_scores(model, X):
    """Return a finite per-class score matrix for a fitted classifier.

    LinearSVC exposes a one-dimensional margin for binary problems and a
    two-dimensional margin for multiclass problems. Both forms are converted
    to class-score columns without overflowing on large margins.
    """
    if hasattr(model, "predict_proba"):
        scores = np.asarray(model.predict_proba(X), dtype=float)
        if scores.ndim != 2:
            raise ValueError("predict_proba must return a two-dimensional matrix")
        return scores
    d = np.asarray(model.decision_function(X), dtype=float)
    classes = np.asarray(getattr(model, "classes_", []))
    if d.ndim == 1:
        if len(classes) == 1:
            return np.ones((len(d), 1), dtype=float)
        if len(classes) == 2:
            positive = sigmoid(d)
            return np.column_stack([1.0 - positive, positive])
        raise ValueError("Binary decision scores require two class labels")
    if d.ndim != 2:
        raise ValueError(
            "decision_function must return a one- or two-dimensional array"
        )
    # Subtract the row max so exp() cannot overflow, then normalise.
    e = np.exp(d - d.max(axis=1, keepdims=True))
    denominator = e.sum(axis=1, keepdims=True)
    if np.any(denominator <= 0) or not np.isfinite(denominator).all():
        raise ValueError("Could not normalise multiclass decision scores")
    return e / denominator
