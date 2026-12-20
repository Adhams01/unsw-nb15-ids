"""Active dataset/model state shared by every desktop GUI page.

Project mode loads the saved official committee and its measured results.
Custom mode trains the same five models on the user's train/test CSVs and
keeps the resulting detector in memory.  Charts, flow analysis, explanations
and error examples all read this one object, so they cannot silently mix
official and user data.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import committee
import demo
from config import (
    CAT_COLS,
    CUSTOM_METRICS,
    CUSTOM_ROOT,
    CUSTOM_TABLES,
    DROP_COLS,
    METRICS_DIR,
    RESULTS,
    SEED,
    TABLES_DIR,
    TARGET,
    TEST_CSV,
    TRAIN_CSV,
    VAL_FRACTION,
)
from data import count_feature_overlap
from ensembles import majority_vote, score_fusion
from errors import compute_error_analysis
from evaluate import run_binary_evaluation
from explain import explain
from features import build_preprocessor, encode_fit, encode_transform
from models import model_scores
from tuning import tune_threshold


def _ensure_dirs():
    """Create custom-run output directories."""
    for directory in (CUSTOM_METRICS, CUSTOM_TABLES):
        directory.mkdir(parents=True, exist_ok=True)


def _write_json(path, data):
    """Write JSON, creating its parent directory when necessary."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=float), encoding="utf-8")


def _clean_name(name):
    """Drop preprocessing prefixes for display."""
    return str(name).replace("num__", "").replace("cat__", "")


class Session:
    """One active detector, its source rows, metrics and cached analyses."""

    def __init__(self):
        """Start with no detector loaded."""
        self.mode = "project"
        self.name = "Official UNSW-NB15"
        self.base = RESULTS
        self.train = None
        self.test = None
        self.cat_cols = None
        self.num_cols = None
        self.feat_names = None
        self.pre = None
        self.models = None
        self.threshold = None
        self.results = {}
        self.tuning = {}
        self.error = {}
        self.by_family = None
        self.sweep = None
        self.importance = {}
        self.lr_coefficients = None
        self.metadata = {}
        self.y_test = None
        self.families = None
        self._scores = None
        self._encoded_test = None
        self._background = None
        self._permutation = None
        self._loaded = False

    @property
    def tables_dir(self):
        """Return the table directory belonging to the active run."""
        return CUSTOM_TABLES if self.mode == "custom" else TABLES_DIR

    @property
    def metrics_dir(self):
        """Return the metrics directory belonging to the active run."""
        return CUSTOM_METRICS if self.mode == "custom" else METRICS_DIR

    # ---------------------------------------------------------- loading --
    def load_project(self, progress=None):
        """Load the official committee and measured project artefacts."""
        if progress:
            progress("load", "Load project data", "reading results/ and test CSV")
        pre, models, threshold = committee.load_committee()
        test = pd.read_csv(TEST_CSV)
        if TARGET not in test:
            raise ValueError(f"Official test CSV has no '{TARGET}' column")
        if "attack_cat" not in test:
            test["attack_cat"] = "Unknown"
        cat_cols = [column for column in CAT_COLS if column in test.columns]
        feature_cols = [column for column in test.columns if column not in DROP_COLS]
        num_cols = [
            column
            for column in feature_cols
            if column not in cat_cols and pd.api.types.is_numeric_dtype(test[column])
        ]
        # The official files have numeric behavioural features plus the three
        # known categorical fields.  Keep any other numeric field as well.
        metadata = _read_json(METRICS_DIR / "run_metadata.json", {})
        self._set_state(
            mode="project",
            name="Official UNSW-NB15",
            train=None,
            test=test,
            cat_cols=cat_cols,
            num_cols=num_cols,
            pre=pre,
            models=models,
            threshold=threshold,
            results=_read_json(METRICS_DIR / "metrics_summary.json", {}),
            tuning=_read_json(METRICS_DIR / "threshold_tuning.json", {}),
            error=_read_json(METRICS_DIR / "error_analysis.json", {}),
            by_family=_read_csv(TABLES_DIR / "error_by_family.csv"),
            sweep=_read_csv(TABLES_DIR / "threshold_sweep_validation.csv"),
            importance={},
            lr_coefficients=None,
            metadata=metadata,
            base=RESULTS,
            feat_names=list(pre.get_feature_names_out()),
        )
        if progress:
            progress("done", "Project data ready", f"{len(test):,} test flows")
        return self

    def run_custom(self, train_csv, test_csv, progress=None):
        """Train the five-model committee on the user's train/test CSVs.

        Both files need a binary ``label`` column and the same feature
        columns.  ``attack_cat`` is optional and is used only for error
        breakdowns.  Preprocessing and threshold tuning remain train-only.
        """
        _ensure_dirs()
        train_path, test_path = Path(train_csv), Path(test_csv)
        if train_path.resolve() == test_path.resolve():
            raise ValueError("Choose two different files for training and testing.")
        if progress:
            progress("load", "Load your CSVs", f"{train_path.name} / {test_path.name}")
        train = pd.read_csv(train_path)
        test = pd.read_csv(test_path)
        self._validate_frames(train, test)
        train = train.copy()
        test = test.copy()
        train[TARGET] = train[TARGET].astype(int)
        test[TARGET] = test[TARGET].astype(int)
        if "attack_cat" not in train:
            train["attack_cat"] = "Unknown"
        if "attack_cat" not in test:
            test["attack_cat"] = "Unknown"

        excluded = set(DROP_COLS) | {"id"}
        train_features = [column for column in train.columns if column not in excluded]
        test_features = [column for column in test.columns if column not in excluded]
        missing_test = [column for column in train_features if column not in test.columns]
        extra_test = [column for column in test_features if column not in train.columns]
        if missing_test or extra_test:
            raise ValueError(
                "Train/test feature mismatch. "
                f"Missing in test: {missing_test}; unexpected in test: {extra_test}."
            )
        if not train_features:
            raise ValueError("The training CSV has no feature columns.")

        cat_cols = [column for column in CAT_COLS if column in train_features]
        for column in train_features:
            if column not in cat_cols and not pd.api.types.is_numeric_dtype(train[column]):
                cat_cols.append(column)
        num_cols = [column for column in train_features if column not in cat_cols]
        if not num_cols:
            raise ValueError("At least one numeric feature column is required.")

        # Clean messy user files without fitting any statistic on test rows.
        for column in num_cols:
            train[column] = pd.to_numeric(train[column], errors="coerce")
            test[column] = pd.to_numeric(test[column], errors="coerce")
            median = train[column].median()
            if pd.isna(median):
                raise ValueError(f"Numeric feature '{column}' has no usable training values.")
            train[column] = train[column].fillna(median)
            test[column] = test[column].fillna(median)
            for frame_name, frame in (("train", train), ("test", test)):
                values = frame[column].to_numpy(dtype=float)
                if not np.isfinite(values).all():
                    raise ValueError(
                        f"Numeric feature '{column}' contains infinite or "
                        f"unusable values in the {frame_name} CSV."
                    )
        for column in cat_cols:
            train[column] = train[column].astype("object").where(train[column].notna(), "unknown").astype(str)
            test[column] = test[column].astype("object").where(test[column].notna(), "unknown").astype(str)

        if progress:
            progress(
                "prep",
                "Preprocess (train-only fit)",
                f"{len(cat_cols)} categorical / {len(num_cols)} numeric features",
            )
        pre = build_preprocessor(cat_cols, num_cols)
        feature_order = cat_cols + num_cols
        overlap = count_feature_overlap(train, test, feature_order)
        official_pair = (
            train_path.resolve() == TRAIN_CSV.resolve()
            and test_path.resolve() == TEST_CSV.resolve()
        )
        if overlap and not official_pair:
            raise ValueError(
                f"Train/test contain {overlap:,} identical feature rows. "
                "Remove cross-split duplicates before training so evaluation "
                "does not leak training rows into the test set."
            )
        if overlap:
            print(
                f"note: official CSV pair contains {overlap:,} shared feature "
                "rows; this known UNSW-NB15 limitation is retained and disclosed"
            )
        X_train = train[feature_order]
        X_test = test[feature_order]
        y_train = train[TARGET].astype(int)
        y_test = test[TARGET].astype(int)
        Xtr = encode_fit(pre, X_train)
        Xte = encode_transform(pre, X_test)
        feat_names = list(pre.get_feature_names_out())
        if progress:
            progress("prep", "Preprocess (train-only fit)", f"{len(feat_names)} encoded features")

        if progress:
            progress("train", "Train and evaluate 5 models", "LogReg, k-NN, Linear SVM, DT, RF")
        results, scores_test, preds_test, timings, models = run_binary_evaluation(
            Xtr, y_train, Xte, y_test
        )
        names = list(models.keys())
        mv, _agreement = majority_vote(preds_test, names, y_test, timings)
        results[MAJORITY_NAME] = mv
        _sf, fused_score = score_fusion(scores_test, names, y_test, timings)
        results[FUSION_NAME] = _sf
        if progress:
            progress("ensembles", "Majority voting + score fusion", "3/5 hard vote + mean score")

        if progress:
            progress("explain", "Explainability", "RF importance, permutation, LR coefficients")
        importance = explain(
            models,
            feat_names,
            Xte,
            y_test,
            tables_dir=CUSTOM_TABLES,
            n_perm=min(4_000, len(Xte)),
            n_repeats=2,
        )

        if progress:
            progress("tune", "Threshold tuning on validation", "carving a validation split from train")
        tuning, sweep_df, rec_thr, _operating = tune_threshold(
            X_train,
            y_train,
            cat_cols,
            num_cols,
            fused_score,
            y_test,
            metrics_dir=CUSTOM_METRICS,
            tables_dir=CUSTOM_TABLES,
        )

        if progress:
            progress("error", "Error analysis by family", "missed attacks / false alarms")
        score_matrix = np.column_stack([scores_test[name] for name in names])
        family = test["attack_cat"].astype(str).str.strip()
        error, by_family = compute_error_analysis(
            y_test.to_numpy(), score_matrix, rec_thr, family.to_numpy()
        )
        by_family.to_csv(CUSTOM_TABLES / "error_by_family.csv", index=False)
        _write_json(CUSTOM_METRICS / "error_analysis.json", error)
        _write_json(CUSTOM_METRICS / "metrics_summary.json", results)
        pd.DataFrame(results).T.to_csv(CUSTOM_TABLES / "metrics_summary.csv")

        run_meta = {
            "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
            "mode": "custom",
            "train_file": train_path.name,
            "test_file": test_path.name,
            "train_rows": len(train),
            "test_rows": len(test),
            "train_attack_share": float(y_train.mean()),
            "test_attack_share": float(y_test.mean()),
            "categorical_features": cat_cols,
            "numeric_feature_count": len(num_cols),
            "encoded_feature_count": len(feat_names),
            "knn_train_cap": 50_000,
            "validation_fraction": VAL_FRACTION,
            "recommended_threshold": rec_thr,
            "model_order": names + [MAJORITY_NAME, FUSION_NAME],
            "inference_ms_per_1k": timings,
        }
        _write_json(CUSTOM_METRICS / "run_metadata.json", run_meta)
        lr_coefficients = pd.DataFrame(
            {"feature": feat_names, "coef": models["Logistic Regression"].coef_[0]}
        )
        self._set_state(
            mode="custom",
            name=f"{train_path.stem} → {test_path.stem}",
            train=train,
            test=test,
            cat_cols=cat_cols,
            num_cols=num_cols,
            feat_names=feat_names,
            pre=pre,
            models=models,
            threshold=rec_thr,
            results=results,
            tuning=tuning,
            error=error,
            by_family=by_family,
            sweep=sweep_df,
            importance=importance,
            lr_coefficients=lr_coefficients,
            metadata=run_meta,
            base=CUSTOM_ROOT,
        )
        if progress:
            progress("done", "Custom run complete", f"{len(test):,} test flows scored")
        return self

    # ---------------------------------------------------------- helpers --
    def _set_state(
        self,
        mode,
        name,
        train,
        test,
        cat_cols,
        num_cols,
        pre,
        models,
        threshold,
        results,
        tuning,
        error,
        by_family,
        sweep,
        importance,
        base,
        feat_names=None,
        lr_coefficients=None,
        metadata=None,
    ):
        """Assign all active-run state in one place and invalidate caches."""
        self.mode = mode
        self.name = name
        self.train = train
        self.test = test
        self.cat_cols = cat_cols
        self.num_cols = num_cols
        self.feat_names = feat_names or list(pre.get_feature_names_out())
        self.pre = pre
        self.models = models
        self.threshold = float(threshold)
        self.results = results or {}
        self.tuning = tuning or {}
        self.error = error or {}
        self.by_family = by_family
        self.sweep = sweep
        self.importance = importance or {}
        self.lr_coefficients = lr_coefficients
        self.metadata = metadata or {}
        self.base = base
        self.y_test = test[TARGET].astype(int).to_numpy()
        self.families = (
            test["attack_cat"].astype(str).str.strip().to_numpy()
            if "attack_cat" in test
            else np.repeat("Unknown", len(test))
        )
        self._scores = None
        self._encoded_test = None
        self._background = None
        self._permutation = None
        self._loaded = True

    @staticmethod
    def _validate_frames(train, test):
        """Validate labels and non-empty frames before model training."""
        for name, frame in (("train", train), ("test", test)):
            if TARGET not in frame.columns:
                raise ValueError(f"{name} CSV has no '{TARGET}' column")
            if frame.empty:
                raise ValueError(f"{name} CSV is empty")
            if frame[TARGET].isna().any():
                raise ValueError(f"{name} label column contains missing values")
            labels = pd.to_numeric(frame[TARGET], errors="coerce")
            if labels.isna().any() or not set(labels.unique()) <= {0, 1}:
                raise ValueError(f"{name} label column must contain only 0/1")
            if set(labels.unique()) != {0, 1}:
                raise ValueError(f"{name} must contain both classes 0 and 1")
            if name == "train":
                counts = labels.value_counts()
                if counts.get(0, 0) < 2 or counts.get(1, 0) < 2:
                    raise ValueError(
                        "train must contain at least two rows per class so "
                        "both classes can appear in the validation split"
                    )

    def _get_encoded_test(self):
        """Transform and cache the active test matrix once."""
        if self._encoded_test is None:
            self._encoded_test = self.pre.transform(
                self.test[self.cat_cols + self.num_cols]
            ).astype(np.float32)
        return self._encoded_test

    def ensure_scores(self):
        """Return cached per-model and fused scores for the active test set."""
        if self._scores is not None:
            return self._scores
        if not self._loaded:
            raise RuntimeError("No detector is loaded.")
        X = self._get_encoded_test()
        scores = {name: model_scores(model, X) for name, model in self.models.items()}
        fused = np.mean(list(scores.values()), axis=0)
        self._scores = {
            "y": self.y_test,
            "scores": scores,
            "fused": fused,
            "threshold": self.threshold,
        }
        return self._scores

    def classify(self, pos):
        """Score one positional test row through both committee rules."""
        if not self._loaded:
            raise RuntimeError("No detector is loaded.")
        if not 0 <= int(pos) < len(self.test):
            raise IndexError(f"row must be between 0 and {len(self.test) - 1}")
        row = self.test.iloc[int(pos) : int(pos) + 1]
        return demo.classify_rows(
            self.pre,
            self.models,
            self.threshold,
            row,
            self.num_cols,
            cat_cols=self.cat_cols,
        )[0]

    def pick_index(self, kind, rng):
        """Return a positional index for attack/normal/any selection."""
        if not self._loaded:
            raise RuntimeError("No detector is loaded.")
        labels = self.test[TARGET].to_numpy()
        if kind == "attack":
            pool = np.flatnonzero(labels == 1)
        elif kind == "normal":
            pool = np.flatnonzero(labels == 0)
        else:
            pool = np.arange(len(self.test))
        if not len(pool):
            raise ValueError(f"No {kind} rows are available in this test CSV.")
        return int(rng.choice(pool))

    def explain_flow(self, pos, n_repeats=3, background=32):
        """Estimate per-feature contributions to one flow's fused score.

        Each encoded feature is replaced with values from a background sample
        and the mean score change is averaged over all five models.  This is
        an approximate local explanation, not a causal claim.
        """
        if not self._loaded:
            raise RuntimeError("No detector is loaded.")
        pos = int(pos)
        if not 0 <= pos < len(self.test):
            raise IndexError(f"row must be between 0 and {len(self.test) - 1}")
        encoded = self._get_encoded_test()
        x = encoded[pos : pos + 1]
        if self._background is None:
            rng = np.random.RandomState(SEED)
            indices = rng.choice(len(encoded), min(background, len(encoded)), replace=False)
            self._background = encoded[indices]
        bg = self._background
        baseline = float(np.mean([model_scores(model, x)[0] for model in self.models.values()]))
        n_features = x.shape[1]
        drops = np.zeros(n_features)
        for repeat in range(max(1, int(n_repeats))):
            rng = np.random.RandomState(SEED + repeat)
            perm = np.repeat(x, n_features, axis=0)
            picks = rng.randint(0, len(bg), size=n_features)
            for feature_index in range(n_features):
                perm[feature_index, feature_index] = bg[picks[feature_index], feature_index]
            for model in self.models.values():
                drops += baseline - model_scores(model, perm)
        drops /= len(self.models) * max(1, int(n_repeats))
        order = np.argsort(np.abs(drops))[::-1][:15]
        return [
            {
                "feature": _clean_name(self.feat_names[index]),
                "drop": float(drops[index]),
                "baseline": baseline,
                "permuted": float(baseline - drops[index]),
                "score": float(baseline - drops[index]),
            }
            for index in order
        ]

    def ensure_permutation_importance(self):
        """Compute and cache global permutation importance for the active RF."""
        if self._permutation is not None:
            return self._permutation
        if not self._loaded:
            raise RuntimeError("No detector is loaded.")
        from sklearn.inspection import permutation_importance

        encoded = self._get_encoded_test()
        rng = np.random.RandomState(SEED)
        sample = rng.choice(len(encoded), min(2_000, len(encoded)), replace=False)
        result = permutation_importance(
            self.models["Random Forest"],
            encoded[sample],
            self.y_test[sample],
            n_repeats=2,
            random_state=SEED,
            scoring="f1",
            n_jobs=1,
        )
        self._permutation = pd.Series(
            result.importances_mean, index=self.feat_names
        ).sort_values(ascending=False)
        self.importance["permutation"] = self._permutation
        return self._permutation

    def error_examples(self, kind="all", limit=100):
        """Return sampled failed flows for the error-analysis triage table.

        ``kind`` can be ``all``, ``missed``, ``false``, ``majority_missed`` or
        ``disagreement``.  ``row`` is one-based for display and ``position`` is
        the zero-based positional index used to reopen the flow.
        """
        data = self.ensure_scores()
        y = np.asarray(data["y"]).astype(int)
        fused_pred = data["fused"] >= float(self.threshold)
        model_names = [name for name in self.models if name in data["scores"]]
        votes = np.vstack([data["scores"][name] >= 0.5 for name in model_names]).sum(axis=0)
        majority_pred = votes >= 3
        missed = (y == 1) & ~fused_pred
        false_alarms = (y == 0) & fused_pred
        if kind == "missed":
            mask = missed
        elif kind == "false":
            mask = false_alarms
        elif kind == "majority_missed":
            mask = (y == 1) & ~majority_pred
        elif kind == "disagreement":
            mask = (votes > 0) & (votes < len(model_names))
        else:
            mask = missed | false_alarms
        indices = np.flatnonzero(mask)[: int(limit)]
        rows = []
        for index in indices:
            rows.append(
                {
                    "row": int(index) + 1,
                    "position": int(index),
                    "family": str(self.families[index]),
                    "actual": "attack" if y[index] else "normal",
                    "fusion": "attack" if fused_pred[index] else "normal",
                    "majority": "attack" if majority_pred[index] else "normal",
                    "votes": int(votes[index]),
                    "fused_score": float(data["fused"][index]),
                }
            )
        return rows


MAJORITY_NAME = "Majority Voting (3/5)"
FUSION_NAME = "Score Fusion (avg)"


def _read_json(path, default):
    """Read JSON or return a default when the file is unavailable."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _read_csv(path):
    """Read a CSV or return ``None`` when it is unavailable."""
    try:
        return pd.read_csv(path)
    except OSError:
        return None
