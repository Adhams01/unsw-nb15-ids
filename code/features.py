"""Leakage-safe preprocessing for UNSW-NB15 flow records.

The ColumnTransformer is ALWAYS fitted on training data only and then applied
to other data with transform(). Fitting on the full dataset would let test
statistics leak into the model - the most common way IDS benchmarks get
inflated results.
"""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(cat_cols, num_cols):
    """One-hot encode categorical fields, standardise numeric fields.

    Parameters
    ----------
    cat_cols : list[str]
        Categorical column names present in the data.
    num_cols : list[str]
        Numeric column names present in the data.

    Returns
    -------
    ColumnTransformer
        Unfitted transformer. Call fit() on training data only.

    Notes
    -----
    handle_unknown="ignore" is deliberate: the test set contains protocol,
    service and state values never seen in training, and a deployed detector
    must encode them as all-zeros instead of crashing.
    """
    return ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
            ("num", StandardScaler(), num_cols),
        ]
    )


def encode_fit(pre, X_train):
    """Fit the preprocessor on training rows and return the matrix."""
    X = pre.fit_transform(X_train).astype(np.float32)
    assert X.shape[0] == len(X_train), "row count changed during encoding"
    return X


def encode_transform(pre, X_other):
    """Apply an already-fitted preprocessor - never fit here."""
    X = pre.transform(X_other).astype(np.float32)
    assert X.shape[0] == len(X_other), "row count changed during encoding"
    assert X.shape[1] > 0, "empty feature matrix"
    return X
