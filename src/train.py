"""Model fitting with the k-NN practicality cap.

k-NN stores the whole training set and scans it for every query, so
175k rows x 194 features x 82k queries is impractical on a laptop. It is
therefore trained on a fixed random subsample of KNN_TRAIN_CAP rows - the
same rows on every run because the RandomState is seeded.
"""

import numpy as np

from config import KNN_TRAIN_CAP, SEED


def fit_model(model, name, X, y):
    """Fit one model, subsampling k-NN when the training set is large.

    Parameters
    ----------
    model : estimator
        Unfitted scikit-learn classifier.
    name : str
        Display name; names starting with 'k-NN' trigger the cap.
    X : array-like
        Encoded training matrix.
    y : pandas.Series
        Training labels (positional iloc is used for the subsample).

    Returns
    -------
    estimator
        The fitted model (mutated in place and returned).
    """
    if len(X) == 0:
        raise ValueError(f"Cannot fit {name} on an empty training matrix")
    if len(X) != len(y):
        raise ValueError(
            f"Training matrix and labels have different row counts for {name}"
        )
    fit_X, fit_y = X, y
    if name.startswith("k-NN") and len(X) > KNN_TRAIN_CAP:
        idx = np.random.RandomState(SEED).choice(len(X), KNN_TRAIN_CAP, replace=False)
        fit_X, fit_y = X[idx], y.iloc[idx]
        print(f"    [{name}] subsampled to {KNN_TRAIN_CAP:,} rows")
    if name.startswith("k-NN") and len(fit_X) < model.n_neighbors:
        # Small custom CSVs cannot use five neighbours when fewer rows exist.
        model.n_neighbors = max(1, len(fit_X))
        print(f"    [{name}] using {model.n_neighbors} neighbour(s) for this small run")
    model.fit(fit_X, fit_y)
    return model


def fit_all(models, X, y):
    """Fit every model in the dict; returns the same dict, fitted."""
    for name, model in models.items():
        fit_model(model, name, X, y)
    return models
