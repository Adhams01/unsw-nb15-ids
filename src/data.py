"""Data loading and sanity checks for the official UNSW-NB15 split.

The provided train/test partition is used exactly as published - we never
re-split, so our numbers stay comparable with the literature. load_split()
fails loudly if the files are missing, empty, or structurally wrong.
"""
from pathlib import Path

import pandas as pd

from config import CAT_COLS, DROP_COLS, TARGET, TEST_CSV, TRAIN_CSV

EXPECTED_TRAIN_ROWS = 175_341
EXPECTED_TEST_ROWS = 82_332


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
        labels are not binary, or train/test share any record id.
    """
    for path in (TRAIN_CSV, TEST_CSV):
        if not Path(path).exists():
            raise FileNotFoundError(
                f"Dataset file missing: {path}. Download the official "
                "UNSW-NB15 CSV release (see README, 'Data').")

    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)

    assert len(train) == EXPECTED_TRAIN_ROWS, \
        f"train rows {len(train)} != documented {EXPECTED_TRAIN_ROWS}"
    assert len(test) == EXPECTED_TEST_ROWS, \
        f"test rows {len(test)} != documented {EXPECTED_TEST_ROWS}"
    assert set(train[TARGET].unique()) <= {0, 1}, "label must be binary 0/1"
    assert set(test[TARGET].unique()) <= {0, 1}, "label must be binary 0/1"

    # Leakage guard: no record id may appear in both partitions.
    if "id" in train.columns and "id" in test.columns:
        overlap = set(train["id"]) & set(test["id"])
        assert not overlap, f"{len(overlap)} ids appear in both splits"

    # Feature columns shared by both files, minus targets/identifiers.
    cat_cols = [c for c in CAT_COLS if c in train.columns]
    num_cols = [c for c in train.columns
                if c not in DROP_COLS + cat_cols]
    assert num_cols, "no numeric feature columns found"

    return train, test, cat_cols, num_cols
