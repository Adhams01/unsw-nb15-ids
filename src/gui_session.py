"""Session state for the IDS console.

The GUI has two ways to get a working detector:

* project mode - load the committee saved by ``pipeline.py`` and the official
  test split, then read every metric from ``results/``;
* custom mode - train the same five-model committee on the user's own
  train/test CSVs, tune the fusion threshold on a validation split carved
  from their training file, and keep everything in memory (plus a mirror in
  ``results/user_run/``).

A Session owns the preprocessor, the five models, the test frame, the cached
scores and the error analysis, so the Analyze Flow, Charts, Tables and Error
Analysis pages all read the same object instead of re-reading files or
re-scoring the test set.
"""

import json
import time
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
from ensembles import majority_vote, score_fusion
from evaluate import run_binary_evaluation
from explain import explain
from features import build_preprocessor, encode_fit, encode_transform
from models import model_scores
from tuning import tune_threshold
from errors import compute_error_analysis

def _ensure_dirs():
    """Create the custom-run output folders if they do not exist."""
    for d in (CUSTOM_METRICS, CUSTOM_TABLES):
        d.mkdir(parents=True, exist_ok=True)


def _write_json(path, data):
    """Write a JSON file, creating the parent folder."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, default=float))


def _clean_name(name):
    """Drop the ColumnTransformer prefixes for display."""
    return str(name).replace("num__", "").replace("cat__", "")


class Session:
    """One trained detector plus the metrics and test data around it."""

    def __init__(self):
        """Start in project mode with nothing loaded."""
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
        self.y_test = None
        self.families = None
        self._scores = None
        self._loaded = False

    # ---------------------------------------------------------- loading --
    def load_project(self, progress=None):
        """Load the saved committee and the official results/ artefacts.

        Parameters
        ----------
        progress : callable, optional
            ``progress(key, label, detail)`` stage callback.
        """
        if progress:
            progress("load", "Load project data", "reading results/ and test CSV")
        pre, models, threshold = committee.load_committee()
        test = pd.read_csv(TEST_CSV)
        cat_cols = [c for c in CAT_COLS if c in test.columns]
        keep = [c for c in test.columns if c not in DROP_COLS + ["id"]]
        num_cols = [c for c in keep if c not in cat_cols]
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
            base=RESULTS,
        )
        self._scores = None
        if progress:
            progress("done", "Project data ready", f"{len(test):,} test flows")
        return self

    def run_custom(self, train_csv, test_csv, progress=None):
        """Train the five-model committee on the user's train/test CSVs.

        This is the same supervised path as ``pipeline.py`` for the binary
        task: leakage-safe preprocessing, five models, 3/5 majority vote,
        mean score fusion, validation-tuned threshold, error analysis and
        explainability. The 10-class extension is not run here - the GUI
        focuses on the binary detector the supervisor asked for.

        Parameters
        ----------
        train_csv, test_csv : str or Path
            User CSV files with a ``label`` column (0/1) and the flow
            features. ``attack_cat`` is optional; missing families become
            "Unknown".
        progress : callable, optional
            Stage callback.
        """
        _ensure_dirs()
        if progress:
            progress("load", "Load your CSVs", f"{Path(train_csv).name} / {Path(test_csv).name}")
        train = pd.read_csv(train_csv)
        test = pd.read_csv(test_csv)
        self._validate_frames(train, test)
        if "attack_cat" not in train.columns:
            train["attack_cat"] = "Unknown"
        if "attack_cat" not in test.columns:
            test["attack_cat"] = "Unknown"

        cat_cols = [c for c in CAT_COLS if c in train.columns]
        num_cols = [
            c
            for c in train.columns
            if c not in DROP_COLS and c not in cat_cols
        ]
        # Any remaining non-numeric feature (e.g. an extra label-like column)
        # is one-hot encoded rather than silently dropped.
        for c in list(num_cols):
            if not pd.api.types.is_numeric_dtype(train[c]):
                cat_cols.append(c)
                num_cols.remove(c)
        if not num_cols:
            raise ValueError("no numeric feature columns found in the training CSV")
        # Be forgiving about messy user files: numeric gaps become the column
        # median, categorical gaps become an explicit "unknown" category.
        train = train.copy()
        test = test.copy()
        for c in num_cols:
            train[c] = pd.to_numeric(train[c], errors="coerce")
            test[c] = pd.to_numeric(test[c], errors="coerce")
            median = train[c].median()
            train[c] = train[c].fillna(median)
            test[c] = test[c].fillna(median)
        for c in cat_cols:
            train[c] = train[c].astype("object").fillna("unknown")
            test[c] = test[c].astype("object").fillna("unknown")
        missing_train = [c for c in cat_cols + num_cols if c not in train.columns]
        missing_test = [c for c in cat_cols + num_cols if c not in test.columns]
        if missing_train or missing_test:
            raise ValueError(
                "train/test feature mismatch - missing in train: "
                f"{missing_train}; missing in test: {missing_test}"
            )
        if progress:
            progress(
                "prep",
                "Preprocess (train-only fit)",
                f"{len(cat_cols)} categorical / {len(num_cols)} numeric features",
            )

        pre = build_preprocessor(cat_cols, num_cols)
        X_train = train[cat_cols + num_cols]
        y_train = train[TARGET].astype(int)
        X_test = test[cat_cols + num_cols]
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

        mv, agreement = majority_vote(preds_test, names, y_test, timings)
        results["Majority Voting (3/5)"] = mv
        sf, fused_score = score_fusion(scores_test, names, y_test, timings)
        results["Score Fusion (avg)"] = sf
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
        )

        if progress:
            progress("tune", "Threshold tuning on validation", "carving a validation split from train")
        tuning, sweep_df, rec_thr, operating = tune_threshold(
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
        score_matrix = np.column_stack([scores_test[n] for n in names])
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
            "train_file": str(Path(train_csv)),
            "test_file": str(Path(test_csv)),
            "train_rows": len(train),
            "test_rows": len(test),
            "train_attack_share": float(y_train.mean()),
            "test_attack_share": float(y_test.mean()),
            "categorical_features": cat_cols,
            "numeric_feature_count": len(num_cols),
            "encoded_feature_count": int(len(feat_names)),
            "knn_train_cap": 50_000,
            "validation_fraction": VAL_FRACTION,
            "recommended_threshold": rec_thr,
            "model_order": names + ["Majority Voting (3/5)", "Score Fusion (avg)"],
            "inference_ms_per_1k": timings,
        }
        _write_json(CUSTOM_METRICS / "run_metadata.json", run_meta)
        if progress:
            progress("done", "Custom run complete", f"{len(test):,} test flows scored")

        self._set_state(
            mode="custom",
            name=f"{Path(train_csv).stem} -> {Path(test_csv).stem}",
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
            base=CUSTOM_ROOT,
        )
        self._scores = None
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
    ):
        """Assign every piece of state in one place."""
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
        self.results = results
        self.tuning = tuning
        self.error = error or {}
        self.by_family = by_family
        self.sweep = sweep
        self.importance = importance or {}
        self.y_test = test[TARGET].astype(int).to_numpy()
        self.families = test["attack_cat"].astype(str).str.strip().to_numpy()
        self.base = base
        self._scores = None
        self._loaded = True

    @staticmethod
    def _validate_frames(train, test):
        """Check the two CSVs have a binary label and no empty frames."""
        for name, frame in (("train", train), ("test", test)):
            if TARGET not in frame.columns:
                raise ValueError(f"{name} CSV has no '{TARGET}' column")
            if frame.empty:
                raise ValueError(f"{name} CSV is empty")
            labels = set(frame[TARGET].dropna().unique())
            if not labels <= {0, 1}:
                raise ValueError(f"{name} label column must contain only 0/1")
            if not {0, 1}.issubset(labels):
                raise ValueError(f"{name} must contain both classes 0 and 1")
        if train[TARGET].equals(test[TARGET]) and len(train) == len(test):
            # Cheap guard against accidentally pointing both pickers at one file.
            feature_cols = [c for c in train.columns if c not in DROP_COLS]
            if train[feature_cols].reset_index(drop=True).equals(
                test[feature_cols].reset_index(drop=True)
            ):
                raise ValueError("train and test look like the same file")

    def ensure_scores(self):
        """Return cached per-model + fused scores for the whole test set."""
        if self._scores is not None:
            return self._scores
        X = self.pre.transform(self.test[self.cat_cols + self.num_cols]).astype(np.float32)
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
        """Score one test row through the committee (same result as demo.py)."""
        row = self.test.iloc[pos : pos + 1]
        return demo.classify_rows(
            self.pre, self.models, self.threshold, row, self.num_cols
        )[0]

    def pick_index(self, kind, rng):
        """Random positional index for attack/normal/any."""
        if kind == "attack":
            pool = self.test.index[self.test[TARGET] == 1]
        elif kind == "normal":
            pool = self.test.index[self.test[TARGET] == 0]
        else:
            pool = self.test.index
        return int(rng.choice(list(pool)))

    def explain_flow(self, pos, n_repeats=3, background=32):
        """Per-feature contribution for one flow by permutation.

        For every encoded feature we replace that feature with values from a
        small background sample and measure how far the mean attack score
        falls. Averaging the drop across all five models gives one ranking
        that explains the committee's verdict, not just one model's split.

        Returns a list of dicts: feature, drop, baseline, permuted, score.
        """
        row_df = self.test.iloc[pos : pos + 1]
        x = self.pre.transform(
            row_df[self.cat_cols + self.num_cols]
        ).astype(np.float32).reshape(1, -1)
        bg_rows = self.test.sample(
            n=min(background, len(self.test)), random_state=SEED
        )
        bg = self.pre.transform(
            bg_rows[self.cat_cols + self.num_cols]
        ).astype(np.float32)
        baseline = float(np.mean([model_scores(m, x)[0] for m in self.models.values()]))
        n_features = x.shape[1]
        drops = np.zeros(n_features)
        # Batch the permutations: one row per feature per repeat, so each model
        # scores the whole block at once. This is far faster than looping
        # single-row k-NN queries and gives the same per-feature drops.
        for r in range(n_repeats):
            rng = np.random.RandomState(SEED + r)
            perm = np.repeat(x, n_features, axis=0)
            picks = rng.randint(0, len(bg), size=n_features)
            for j in range(n_features):
                perm[j, j] = bg[picks[j], j]
            for model in self.models.values():
                drops += baseline - model_scores(model, perm)
        drops /= len(self.models) * n_repeats
        order = np.argsort(drops)[::-1][:15]
        return [
            {
                "feature": _clean_name(self.feat_names[j]),
                "drop": float(drops[j]),
                "baseline": baseline,
                "permuted": float(baseline - drops[j]),
                "score": float(baseline - drops[j]),
            }
            for j in order
        ]


def _read_json(path, default):
    """Read JSON or return default when missing/corrupt."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return default


def _read_csv(path):
    """Read a CSV or return None when missing."""
    try:
        return pd.read_csv(path)
    except OSError:
        return None