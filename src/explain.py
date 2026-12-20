"""Explainability - three independent ways to see what the models use.

A security model that cannot explain itself cannot be trusted. Each method
answers a different question, and all three are exported as CSV evidence:

  RF importance    - what the strongest model splits on (fast, but biased
                     towards high-cardinality features)
  LR coefficients  - direction and sign, a human-readable reason per feature
  permutation      - model-agnostic, measured on held-out data, confirms the
                     other two are not artefacts
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from config import SEED, TABLES_DIR

# Contributor: Yassin Farrag - explainability and feature importance


def explain(
    models,
    feat_names,
    Xte,
    y_test,
    tables_dir=TABLES_DIR,
    n_perm=4_000,
    n_repeats=2,
):
    """Compute and save the three explainability analyses.

    Parameters
    ----------
    models : dict[str, estimator]
        Fitted binary models (Random Forest and Logistic Regression are used).
    feat_names : list[str]
        ColumnTransformer output names.
    Xte : array-like
        Encoded test matrix (a subsample is used for permutation).
    y_test : pandas.Series
        Test labels.
    tables_dir : pathlib.Path, optional
        Where the importance CSVs are written (GUI custom runs use this).
    n_perm : int, optional
        Maximum number of test rows used for permutation importance.
    n_repeats : int, optional
        Number of permutation repeats; must be positive.

    Returns
    -------
    dict[str, pandas.Series]
        rf_importance and permutation_importance series for the charts.
    """
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    if len(Xte) == 0:
        raise ValueError("Explainability needs at least one test row.")
    if Xte.shape[1] != len(feat_names) or len(y_test) != len(Xte):
        raise ValueError(
            "Explainability features and labels do not match the test matrix"
        )
    if int(n_perm) <= 0 or int(n_repeats) <= 0:
        raise ValueError("n_perm and n_repeats must both be positive")
    y_values = np.asarray(y_test)
    rf = models["Random Forest"]
    imp = pd.Series(rf.feature_importances_, index=feat_names).sort_values(
        ascending=False
    )
    imp.head(20).to_csv(tables_dir / "rf_feature_importance.csv")
    print("top RF features:", list(imp.head(8).index))

    lr = models["Logistic Regression"]
    coef = pd.Series(lr.coef_[0], index=feat_names)
    pd.DataFrame({"feature": coef.index, "coef": coef.values}).sort_values(
        "coef"
    ).to_csv(tables_dir / "lr_coefficients.csv", index=False)
    print("LR top attack drivers:", list(coef.nlargest(5).index))
    print("LR top normal drivers:", list(coef.nsmallest(5).index))

    # A subsample keeps the permutation step cheap on smaller/custom datasets.
    rng = np.random.RandomState(SEED)
    sub = rng.choice(len(Xte), min(n_perm, len(Xte)), replace=False)
    pi = permutation_importance(
        rf,
        Xte[sub],
        y_values[sub],
        n_repeats=n_repeats,
        random_state=SEED,
        scoring="f1",
        n_jobs=1,
    )
    pi_s = pd.Series(pi.importances_mean, index=feat_names).sort_values(ascending=False)
    pi_s.head(20).to_csv(tables_dir / "permutation_importance.csv")
    print("top permutation features:", list(pi_s.head(8).index))

    return {"rf_importance": imp, "permutation": pi_s}
