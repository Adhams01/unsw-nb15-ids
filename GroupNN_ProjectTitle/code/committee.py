"""Save and load the trained committee for the live demo and error analysis.

Persisting the fitted preprocessor alongside the models lets the demo score
a raw CSV row without retraining: the exact same encoding and scaling are
replayed. The recommended threshold travels with the models so the demo can
never silently fall back to 0.50.
"""

import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import joblib

from config import MODELS_DIR

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "k-NN (k=5)": "k-nn_k=5.joblib",
    "Linear SVM": "linear_svm.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
}


def save_committee(pre, models, recommended_threshold, classes):
    """Write preprocessor, models and metadata to results/models/."""
    joblib.dump(pre, MODELS_DIR / "preprocessor.joblib", compress=3)
    for name, model in models.items():
        slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        joblib.dump(model, MODELS_DIR / f"{slug}.joblib", compress=3)
    joblib.dump(
        {
            "model_names": list(models.keys()),
            "recommended_threshold": recommended_threshold,
            "classes": classes,
        },
        MODELS_DIR / "committee_meta.joblib",
        compress=3,
    )
    print(f"saved {len(models) + 2} artefacts to {MODELS_DIR}")


def load_committee():
    """Load the saved committee.

    Returns
    -------
    pre : fitted ColumnTransformer
    models : dict[str, estimator]
    threshold : float
        The validation-tuned fusion threshold.

    Raises
    ------
    FileNotFoundError
        If the committee has not been trained yet (run pipeline.py first).
    """
    required = [
        MODELS_DIR / "preprocessor.joblib",
        MODELS_DIR / "committee_meta.joblib",
    ]
    required.extend(MODELS_DIR / filename for filename in MODEL_FILES.values())
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Saved committee is incomplete (missing: "
            + ", ".join(missing)
            + "). Run `python src/pipeline.py` first."
        )
    pre = joblib.load(MODELS_DIR / "preprocessor.joblib")
    meta = joblib.load(MODELS_DIR / "committee_meta.joblib")
    expected_names = list(MODEL_FILES)
    if meta.get("model_names") != expected_names:
        raise ValueError(
            "Saved committee metadata does not match the required model order"
        )
    threshold = float(meta["recommended_threshold"])
    if not 0 <= threshold <= 1:
        raise ValueError("Saved committee threshold must be between 0 and 1")
    models = {
        name: joblib.load(MODELS_DIR / fname) for name, fname in MODEL_FILES.items()
    }
    return pre, models, threshold
