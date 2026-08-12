"""
Data loading and splitting utilities.

Implements Sec. 2.2 of the manuscript:
  - Secondary dataset (191 samples): 70% train (init) / 30% test, repeated
    over 20 random seeds.
  - Experimental dataset (40 samples): 30 candidate pool / 10 validation,
    repeated over 20 random seeds.
  - Features standardized with StandardScaler fit on the training subset
    only (no leakage).
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from . import config as cfg


def load_secondary():
    df = pd.read_excel(cfg.SECONDARY_PATH)
    return df[cfg.FEATURE_COLS].to_numpy(dtype=float), df[cfg.TARGET_COL].to_numpy(dtype=float)


def load_experimental():
    df = pd.read_excel(cfg.EXPERIMENTAL_PATH)
    return df[cfg.FEATURE_COLS].to_numpy(dtype=float), df[cfg.TARGET_COL].to_numpy(dtype=float)


def secondary_train_test_split(seed):
    """70/30 split of the secondary dataset for a given random seed."""
    X, y = load_secondary()
    return train_test_split(X, y, test_size=cfg.SECONDARY_TEST_SIZE, random_state=seed)


def experimental_pool_val_split(seed):
    """Split the 40 experimental samples into 30 candidate pool / 10 validation."""
    X, y = load_experimental()
    return train_test_split(X, y, test_size=cfg.EXPERIMENTAL_VAL_SIZE, random_state=seed)


def get_seeded_splits(seed_idx):
    """
    Build all data splits for one AL run at seed_idx, mirroring Sec. 2.2:
      - Secondary train/test (70/30)
      - Experimental pool (30) / validation (10)
      - StandardScaler fit ONLY on the secondary training subset

    Returns a dict of raw + scaled arrays.
    """
    seed = cfg.BASE_SEED + seed_idx

    X_sec_train_raw, X_sec_test_raw, y_sec_train, y_sec_test = secondary_train_test_split(seed)
    X_pool_raw, X_val_raw, y_pool, y_val = experimental_pool_val_split(seed)

    scaler = StandardScaler().fit(X_sec_train_raw)

    return {
        "seed": seed,
        "scaler": scaler,
        "X_sec_train": scaler.transform(X_sec_train_raw),
        "y_sec_train": y_sec_train,
        "X_sec_test": scaler.transform(X_sec_test_raw),
        "y_sec_test": y_sec_test,
        "X_pool": scaler.transform(X_pool_raw),
        "y_pool": y_pool,
        "X_val": scaler.transform(X_val_raw),
        "y_val": y_val,
    }


def get_feature_names():
    return list(cfg.FEATURE_COLS)
