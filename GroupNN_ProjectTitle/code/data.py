"""Data loading and sanity checks for the official UNSW-NB15 split.

The provided train/test partition is used exactly as published - we never
re-split, so our numbers stay comparable with the literature. load_split()
fails loudly if the files are missing, empty, or structurally wrong. The
official release contains some overlapping feature rows; that known property
is reported explicitly rather than described as a disjoint split.
"""

from pathlib import Path

import pandas as pd

from config import (
    CAT_COLS,
    DROP_COLS,
    MAX_OFFICIAL_FEATURE_OVERLAP_FRACTION,
    TARGET,
    TEST_CSV,
    TRAIN_CSV,
)

EXPECTED_TRAIN_ROWS = 175_341
EXPECTED_TEST_ROWS = 82_332


def count_feature_overlap(train, test, columns):
    """Count rows shared by two frames using only the supplied features.

    Parameters
    ----------
    train, test : pandas.DataFrame
        Frames to compare. Rows are compared position-independently.
    columns : list[str]
        Feature columns to hash. Identifiers and target columns should be
        excluded when checking leakage through model inputs.

    Returns
    -------
    int
        Number of distinct hashed rows present in both frames.
    """
    if not columns:
        raise ValueError("At least one feature column is required for overlap checks")
    missing = [
        column for column in columns if column not in train or column not in test
    ]
    if missing:
        raise ValueError(f"Feature columns missing from a split: {missing}")
    train_hashes = pd.util.hash_pandas_object(train[columns], index=False)
    test_hashes = pd.util.hash_pandas_object(test[columns], index=False)
    return len(set(train_hashes) & set(test_hashes))


def load_split():
    """Load the official UNSW-NB15 train/test CSVs.

    Returns
    -------
    train, test : pandas.DataFrame
        Raw frames including id, attack_cat and label columns.

    Raises
    ------
    AssertionError
        If a file is missing, row counts differ from the documented split,
        labels are not binary, values are missing, or feature overlap exceeds
        the documented official-release sanity bound.
    """
    for path in (TRAIN_CSV, TEST_CSV):
        if not Path(path).exists():
            raise FileNotFoundError(
                f"Dataset file missing: {path}. Download the official "
                "UNSW-NB15 CSV release (see README, 'Data')."
            )

    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)
    if set(train.columns) != set(test.columns):
        missing = sorted(set(train.columns) - set(test.columns))
        extra = sorted(set(test.columns) - set(train.columns))
        raise AssertionError(
            f"Train/test schema mismatch; missing in test: {missing}; "
            f"unexpected in test: {extra}"
        )
    if train.columns.duplicated().any() or test.columns.duplicated().any():
        raise AssertionError("Train/test CSVs must not contain duplicate column names")

    assert len(train) == EXPECTED_TRAIN_ROWS, (
        f"train rows {len(train)} != documented {EXPECTED_TRAIN_ROWS}"
    )
    assert len(test) == EXPECTED_TEST_ROWS, (
        f"test rows {len(test)} != documented {EXPECTED_TEST_ROWS}"
    )
    assert set(train[TARGET].unique()) <= {0, 1}, "label must be binary 0/1"
    assert set(test[TARGET].unique()) <= {0, 1}, "label must be binary 0/1"
    # The published CSVs contain zero missing cells; fail loudly if a
    # different file version is ever dropped in.
    assert not train.isna().any().any(), "missing values in train CSV"
    assert not test.isna().any().any(), "missing values in test CSV"

    # The id column repeats across files, so compare actual inputs instead.
    # UNSW-NB15 is not perfectly disjoint: this release has 1,302 shared
    # model-feature rows (1.58% of test), including 940 fully identical rows.
    # Report both counts and retain a guard for accidentally replaced files.
    feature_cols = [c for c in train.columns if c not in DROP_COLS]
    overlap = count_feature_overlap(train, test, feature_cols)
    full_cols = [c for c in train.columns if c != "id"]
    full_overlap = count_feature_overlap(train, test, full_cols)
    overlap_fraction = overlap / len(test)
    print(
        f"note: {overlap:,} model-feature rows ({overlap_fraction:.2%} of test) "
        f"and {full_overlap:,} fully identical rows occur across the official "
        "train/test split; this known overlap must be disclosed as a limitation"
    )
    if overlap_fraction > MAX_OFFICIAL_FEATURE_OVERLAP_FRACTION:
        raise AssertionError(
            f"train/test feature overlap is too high: {overlap:,} shared rows "
            f"({overlap_fraction:.2%}); expected the documented official release"
        )

    # Feature columns shared by both files, minus targets/identifiers.
    cat_cols = [c for c in CAT_COLS if c in train.columns]
    num_cols = [c for c in train.columns if c not in DROP_COLS + cat_cols]
    assert num_cols, "no numeric feature columns found"

    return train, test, cat_cols, num_cols
