"""
Unit tests for src/data_loader.py

Run with:  python -m pytest tests/test_data_loader.py -v

What is tested and WHY
----------------------
test_output_shapes
    Verifies that make_splits() produces arrays of the expected sizes.
    If the pool or validation set has wrong size, the AL loop will silently
    use wrong data — catching it early avoids hard-to-trace downstream bugs.

test_no_data_leakage
    Checks the core correctness guarantee of the pipeline:
    StandardScaler must be fitted ONLY on X_train (secondary training split).
    After fitting, X_train columns must have mean ≈ 0 and std ≈ 1.
    X_test / X_pool / X_val are merely transformed and must NOT share
    these properties — if they did, it would mean the scaler saw them
    during fitting (data leakage).

test_different_seeds_give_different_splits
    Reproducibility check: two different random seeds must produce
    different training sets.  If they were identical, the 20-seed
    experiment would be redundant.

test_no_nan_in_outputs
    Any NaN that survives into X_train / y_train will silently make
    every GPR prediction NaN.  This test catches missing-value bugs
    that dropna() should have removed.

test_y_values_unchanged_by_scaling
    The scaler must only transform features (X), never targets (y).
    This test confirms that y_train values are a subset of the original
    CS column — if the target were accidentally scaled, predicted MPa
    values would be meaningless.

test_describe_datasets_columns
    describe_datasets() must return exactly the five statistics
    (Min, Max, Mean, Std Dev, Skewness) used in Table 2 of the paper.
    A missing or misspelt column name would silently produce wrong output.

test_describe_datasets_saves_files
    Confirms that eda_statistics.xlsx and eda_distribution.pdf are
    actually written to disk — a broken save would mean results cannot
    be shared without error.
"""

import numpy as np
import pandas as pd
import os
import pytest
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import config as cfg

FEATURES = [
    "FA", "GGBS", "SF", "Fib", "SS", "Ms-SS",
    "SH", "M-SH", "B/A", "B/L", "Agg", "CT", "Age",
]
TARGET = "CS"
VAL    = 10

cfg.FEATURES  = FEATURES
cfg.TARGET    = TARGET
cfg.VAL_SIZE  = VAL
cfg.SEC_SPLIT = 0.30

from src.data_loader import make_splits, describe_datasets


# ── Synthetic helpers ──────────────────────────────────────────────────────────

def _make_df(n: int, seed: int) -> pd.DataFrame:
    rng  = np.random.default_rng(seed)
    data = rng.uniform(0, 100, size=(n, len(FEATURES) + 1))
    return pd.DataFrame(data, columns=FEATURES + [TARGET])


@pytest.fixture
def sec_df():
    return _make_df(80, seed=0)

@pytest.fixture
def org_df():
    return _make_df(20, seed=1)


# ── Tests: make_splits ────────────────────────────────────────────────────────

class TestMakeSplits:

    def test_output_shapes(self, sec_df, org_df):
        """
        Pool size  = len(org_df) - VAL_SIZE.
        Val size   = VAL_SIZE (fixed).
        Feature dim must equal len(FEATURES) for every split.
        """
        (X_tr, y_tr, X_te, y_te,
         X_po, y_po, X_va, y_va, scaler) = make_splits(sec_df, org_df, seed=42)

        assert y_va.shape[0] == VAL,                   "Validation size mismatch"
        assert y_po.shape[0] == len(org_df) - VAL,     "Pool size mismatch"
        assert X_tr.shape[1] == len(FEATURES),         "Train feature dim wrong"
        assert X_te.shape[1] == len(FEATURES),         "Test feature dim wrong"

    def test_no_data_leakage(self, sec_df, org_df):
        """
        StandardScaler fitted on X_train → X_train must have
        column-wise mean ≈ 0 and std ≈ 1.

        X_test / X_pool / X_val are only transformed (not fitted),
        so their column means and stds must differ from 0 and 1 —
        if they matched, the scaler would have been fitted on them
        too (leakage).
        """
        (X_tr, _, X_te, _,
         X_po, _, X_va, _, _) = make_splits(sec_df, org_df, seed=0)

        np.testing.assert_allclose(
            X_tr.mean(axis=0), 0.0, atol=1e-6,
            err_msg="X_train column means are not ≈ 0 — scaler fitted on wrong set."
        )
        np.testing.assert_allclose(
            X_tr.std(axis=0), 1.0, atol=1e-6,
            err_msg="X_train column stds are not ≈ 1 — scaler fitted on wrong set."
        )

        for name, X in [("X_test", X_te), ("X_pool", X_po), ("X_val", X_va)]:
            assert not np.allclose(X.mean(axis=0), 0.0, atol=1e-2), (
                f"{name} column means are all ≈ 0, which implies the scaler "
                "was incorrectly fitted on this split (data leakage)."
            )

    def test_different_seeds_give_different_splits(self, sec_df, org_df):
        """Two different seeds must produce genuinely different training sets."""
        (X_tr0, *_) = make_splits(sec_df, org_df, seed=0)
        (X_tr1, *_) = make_splits(sec_df, org_df, seed=1)
        assert not np.allclose(X_tr0, X_tr1), (
            "Seeds 0 and 1 produced identical training splits."
        )

    def test_no_nan_in_outputs(self, sec_df, org_df):
        """NaN in any array would silently corrupt GPR predictions."""
        splits = make_splits(sec_df, org_df, seed=42)
        for i, arr in enumerate(splits[:-1]):   # skip scaler object
            assert not np.isnan(arr).any(), f"NaN found in split index {i}"

    def test_y_values_unchanged_by_scaling(self, sec_df, org_df):
        """
        The scaler must transform features only, never targets.
        Every y_train value must be present in the original CS column.
        """
        (_, y_tr, *_) = make_splits(sec_df, org_df, seed=42)
        original_cs = sec_df[TARGET].values
        assert all(y in original_cs for y in y_tr), (
            "y_train contains values not found in the original CS column — "
            "the target may have been accidentally scaled."
        )


# ── Tests: describe_datasets ──────────────────────────────────────────────────

class TestDescribeDatasets:

    def test_describe_datasets_columns(self, sec_df, org_df, tmp_path):
        """
        The returned DataFrame must have exactly the five statistics
        used in Table 2 of the paper: Min, Max, Mean, Std Dev, Skewness.
        """
        cfg.OUT_DIR = str(tmp_path)
        result = describe_datasets(sec_df, org_df, save_dir=str(tmp_path))
        expected_stats = {"Min", "Max", "Mean", "Std Dev", "Skewness"}

        # result has MultiIndex columns (dataset, stat)
        inner_cols = set(result.columns.get_level_values(1))
        assert expected_stats == inner_cols, (
            f"Statistics columns mismatch.\n"
            f"  Expected : {sorted(expected_stats)}\n"
            f"  Got      : {sorted(inner_cols)}"
        )

    def test_describe_datasets_saves_files(self, sec_df, org_df, tmp_path):
        """
        eda_statistics.xlsx and eda_distribution.pdf must be written to disk.
        Missing files means the reviewer cannot reproduce the EDA output.
        """
        cfg.OUT_DIR = str(tmp_path)
        describe_datasets(sec_df, org_df, save_dir=str(tmp_path))

        assert os.path.exists(tmp_path / "eda_statistics.xlsx"), (
            "eda_statistics.xlsx was not saved."
        )
        assert os.path.exists(tmp_path / "eda_distribution.pdf"), (
            "eda_distribution.pdf was not saved."
        )

    def test_describe_datasets_index_is_all_columns(self, sec_df, org_df, tmp_path):
        """
        The stats table must have one row per feature + target.
        """
        cfg.OUT_DIR = str(tmp_path)
        result = describe_datasets(sec_df, org_df, save_dir=str(tmp_path))
        expected_index = set(FEATURES + [TARGET])
        assert set(result.index) == expected_index, (
            f"Stats table index mismatch: {set(result.index)} vs {expected_index}"
        )
