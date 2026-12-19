"""Explainability - three independent ways to see what the models use.

A security model that cannot explain itself cannot be trusted. Each method
answers a different question, and all three are exported as CSV evidence:

  RF importance    - what the strongest model splits on (fast, but biased
                     towards high-cardinality features)
  LR coefficients  - direction and sign, a human-readable reason per feature
  permutation      - model-agnostic, measured on held-out data, confirms the
                     other two are not artefacts
"""

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from config import SEED, TABLES_DIR

# Contributor: Yassin Farrag - explainability and feature importance


def explain(models, feat_names, Xte, y_test):
    """Compute and save the three explainability analyses.

    Parameters
    ----------
    models : dict[str, estimator]
        Fitted binary models (Random Forest and Logistic Regression are used).
    feat_names : list[str]
        ColumnTransformer output names.
    Xte : array-like
        Encoded test matrix (a 10k subsample is used for permutation).
    y_test : pandas.Series
        Test labels.

    Returns
    -------
    dict[str, pandas.Series]
        rf_importance and permutation_importance series for the charts.
    """
    rf = models["Random Forest"]
    imp = pd.Series(rf.feature_importances_, index=feat_names).sort_values(
        ascending=False
    )
    imp.head(20).to_csv(TABLES_DIR / "rf_feature_importance.csv")
    print("top RF features:", list(imp.head(8).index))

    lr = models["Logistic Regression"]
    coef = pd.Series(lr.coef_[0], index=feat_names)
    pd.DataFrame({"feature": coef.index, "coef": coef.values}).sort_values(
        "coef"
    ).to_csv(TABLES_DIR / "lr_coefficients.csv", index=False)
    print("LR top attack drivers:", list(coef.nlargest(5).index))
    print("LR top normal drivers:", list(coef.nsmallest(5).index))

    # 10k rows x 3 repeats is enough for a stable ranking without shuffling
    # all 194 columns across all 82k test rows
    rng = np.random.RandomState(SEED)
    sub = rng.choice(len(Xte), min(10_000, len(Xte)), replace=False)
    pi = permutation_importance(
        rf,
        Xte[sub],
        y_test.iloc[sub],
        n_repeats=3,
        random_state=SEED,
        scoring="f1",
        n_jobs=-1,
    )
    pi_s = pd.Series(pi.importances_mean, index=feat_names).sort_values(ascending=False)
    pi_s.head(20).to_csv(TABLES_DIR / "permutation_importance.csv")
    print("top permutation features:", list(pi_s.head(8).index))

    return {"rf_importance": imp, "permutation": pi_s}
