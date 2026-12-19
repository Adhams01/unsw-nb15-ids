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

from config import KNN_TRAIN_CAP, SEED


def build_models():
    """Return the five classifiers in reporting order.

    Returns
    -------
    dict[str, estimator]
        Unfitted models keyed by display name.
    """
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, C=1.0),
        "k-NN (k=5)": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "Linear SVM": LinearSVC(C=1.0, max_iter=5000),
        "Decision Tree": DecisionTreeClassifier(max_depth=20,
                                                min_samples_leaf=50,
                                                random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=200,
                                                min_samples_leaf=2, n_jobs=-1,
                                                random_state=SEED),
    }


def sigmoid(x):
    """Squash a margin score into [0, 1]."""
    return 1.0 / (1.0 + np.exp(-x))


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
    """Per-class score matrix (n_samples, n_classes) for multiclass models."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    d = model.decision_function(X)
    # subtract the row max so exp() cannot overflow, then normalise
    e = np.exp(d - d.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)
