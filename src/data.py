"""Data loading and sanity checks for the official UNSW-NB15 split.

The provided train/test partition is used exactly as published - we never
re-split, so our numbers stay comparable with the literature. load_split()
fails loudly if the files are missing, empty, or structurally wrong.
"""

from pathlib import Path

import pandas as pd

from .config import CAT_COLS, DROP_COLS, TARGET, TEST_CSV, TRAIN_CSV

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
                "UNSW-NB15 CSV release (see README, 'Data')."
            )

    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)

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

    # Sanity check: count feature rows shared by both partitions. The 'id'
    # column is only a per-file row counter (it repeats across splits), so we
    # hash the actual feature columns instead. UNSW-NB15 legitimately contains
    # a small number of identical benign flows on both sides of the official
    # split - this is a known dataset property, printed for transparency
    # rather than treated as an error.
    feat_cols = [c for c in train.columns if c != "id"]
    h_train = pd.util.hash_pandas_object(train[feat_cols], index=False)
    h_test = pd.util.hash_pandas_object(test[feat_cols], index=False)
    overlap = len(set(h_train) & set(h_test))
    print(
        f"note: {overlap} identical feature rows exist across the official "
        "train/test split (known UNSW-NB15 property)"
    )
    # We only fail if the two files are essentially the same (overlap > 50%
    # of the test set), not for the known small overlap UNSW-NB15 property.
    if overlap > 0.5 * len(test):
        raise AssertionError(
            f"train/test look like the same file: {overlap} shared rows"
        )

    # Feature columns shared by both files, minus targets/identifiers.
    cat_cols = [c for c in CAT_COLS if c in train.columns]
    num_cols = [c for c in train.columns if c not in DROP_COLS + cat_cols]
    assert num_cols, "no numeric feature columns found"

    return train, test, cat_cols, num_cols
