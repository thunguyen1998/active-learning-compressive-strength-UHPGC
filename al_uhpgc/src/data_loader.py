"""
Data loading, exploratory analysis, and train/pool/val splitting.

Scaler
------
StandardScaler is used (zero mean, unit variance).  This is preferred over
MinMaxScaler for GPR because the RBF-family kernels measure distances in
feature space; StandardScaler ensures every feature contributes proportionally
regardless of physical scale (kg/m³, mol/L, days, …).

Leakage prevention
------------------
The scaler is fit exclusively on the secondary TRAINING split.
Test, pool, and validation sets are only *transformed*.
An assertion at the end of make_splits() verifies this numerically.
"""

import logging
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from scipy.stats import skew

from config import FEATURES, TARGET, SEC_PATH, ORG_PATH, VAL_SIZE, SEC_SPLIT, OUT_DIR

logger = logging.getLogger(__name__)

mpl.rcParams["font.family"] = "serif"
mpl.rcParams["font.serif"]  = ["Times New Roman", "DejaVu Serif"]

# Colours that match the paper figure
_COL_SEC = "#4878cf"   # blue  — Secondary Data
_COL_ORG = "#e8855a"   # orange — Experimental Data


# ── Public API ─────────────────────────────────────────────────────────────────

def load_and_validate(
    sec_path: str = SEC_PATH,
    org_path: str = ORG_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load both Excel files, validate required columns, and remove NaN rows.

    Returns
    -------
    sec_df : pd.DataFrame  — cleaned Secondary (literature) dataset
    org_df : pd.DataFrame  — cleaned Origin (experimental) dataset
    """
    sec_df = pd.read_excel(sec_path)
    org_df = pd.read_excel(org_path)

    required = FEATURES + [TARGET]
    for name, df in [("Secondary", sec_df), ("Origin", org_df)]:
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"[{name}] missing columns: {missing}")

    sec_df = sec_df[required].dropna().reset_index(drop=True)
    org_df = org_df[required].dropna().reset_index(drop=True)

    min_rows = VAL_SIZE + 1
    if len(org_df) < min_rows:
        raise ValueError(
            f"Origin dataset has only {len(org_df)} rows; "
            f"need at least {min_rows} (VAL_SIZE={VAL_SIZE} + 1 pool sample)."
        )

    logger.info(
        "Data loaded → Secondary: %d rows | Origin: %d rows",
        len(sec_df), len(org_df),
    )
    print(f"Data loaded  →  Secondary: {len(sec_df)} | Origin: {len(org_df)}")
    return sec_df, org_df


def describe_datasets(
    sec_df:   pd.DataFrame,
    org_df:   pd.DataFrame,
    save_dir: str = OUT_DIR,
) -> pd.DataFrame:
    """
    Compute and display descriptive statistics (Min, Max, Mean, Std Dev,
    Skewness) for both datasets, then produce a data-distribution figure
    matching Figure 4 of the paper.

    Statistics saved to : outputs/eda_statistics.xlsx
    Figure saved to     : outputs/eda_distribution.pdf

    Returns
    -------
    pd.DataFrame — statistics table (MultiIndex columns: dataset × stat)
    """
    cols = FEATURES + [TARGET]

    stats = {}
    for label, df in [("Secondary", sec_df), ("Experimental", org_df)]:
        sub = df[cols]
        stats[label] = pd.DataFrame({
            "Min":      sub.min(),
            "Max":      sub.max(),
            "Mean":     sub.mean(),
            "Std Dev":  sub.std(),
            "Skewness": sub.apply(lambda s: skew(s.dropna())),
        }).round(3)

    # Combine into one table: outer key = dataset name
    combined = pd.concat(stats, axis=1)

    print("\n── Descriptive Statistics ─────────────────────────────────────")
    print(combined.to_string())
    print("─" * 65)

    # Save to Excel
    path_xlsx = os.path.join(save_dir, "eda_statistics.xlsx")
    combined.to_excel(path_xlsx)
    print(f"[SAVED] {path_xlsx}")

    # Plot distribution
    plot_data_distribution(sec_df, org_df, save_dir=save_dir)

    return combined


def plot_data_distribution(
    sec_df:   pd.DataFrame,
    org_df:   pd.DataFrame,
    save_dir: str = OUT_DIR,
) -> None:
    """
    Reproduce Figure 4 — scatter plots for key features vs CS (rows 1-2)
    plus a KDE density plot for CS (bottom-right), coloured by dataset.

    Layout matches the paper:
      Row 1: FA, GGBS, SF, Fib
      Row 2: SS, SH, CS-density, legend
    """
    # Features shown as scatter (matching Figure 4)
    scatter_feats = ["FA", "GGBS", "SF", "Fib", "SS", "SH"]

    n_scatter = len(scatter_feats)
    # Grid: 2 rows × 4 cols
    #   row 0: FA GGBS SF Fib
    #   row 1: SS SH  KDE  legend
    fig = plt.figure(figsize=(16, 8))
    gs  = fig.add_gridspec(2, 4, hspace=0.45, wspace=0.35)

    axes_scatter = [
        fig.add_subplot(gs[0, 0]),  # FA
        fig.add_subplot(gs[0, 1]),  # GGBS
        fig.add_subplot(gs[0, 2]),  # SF
        fig.add_subplot(gs[0, 3]),  # Fib
        fig.add_subplot(gs[1, 0]),  # SS
        fig.add_subplot(gs[1, 1]),  # SH
    ]
    ax_kde    = fig.add_subplot(gs[1, 2])
    ax_legend = fig.add_subplot(gs[1, 3])
    ax_legend.axis("off")

    # ── Scatter plots ─────────────────────────────────────────────────────────
    for ax, feat in zip(axes_scatter, scatter_feats):
        ax.scatter(
            sec_df[feat], sec_df[TARGET],
            color=_COL_SEC, alpha=0.55, s=22, edgecolors="none",
            label="Secondary Data",
        )
        ax.scatter(
            org_df[feat], org_df[TARGET],
            color=_COL_ORG, alpha=0.75, s=28, edgecolors="none",
            label="Experimental Data",
        )
        ax.set_xlabel(feat, fontsize=10)
        ax.set_ylabel("CS", fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, alpha=0.25, linewidth=0.6)

        # Uniform y-axis range across all scatter plots
        ax.set_ylim(
            min(sec_df[TARGET].min(), org_df[TARGET].min()) - 5,
            max(sec_df[TARGET].max(), org_df[TARGET].max()) + 10,
        )

    # ── KDE for CS ────────────────────────────────────────────────────────────
    sns.kdeplot(
        sec_df[TARGET], ax=ax_kde,
        color=_COL_SEC, fill=True, alpha=0.45, linewidth=1.5,
        label="Secondary Data",
    )
    sns.kdeplot(
        org_df[TARGET], ax=ax_kde,
        color=_COL_ORG, fill=True, alpha=0.45, linewidth=1.5,
        label="Experimental Data",
    )
    ax_kde.set_xlabel("CS", fontsize=10)
    ax_kde.set_ylabel("Density", fontsize=10)
    ax_kde.spines["top"].set_visible(False)
    ax_kde.spines["right"].set_visible(False)
    ax_kde.grid(True, alpha=0.25, linewidth=0.6)

    # ── Shared legend ─────────────────────────────────────────────────────────
    handles = [
        plt.Line2D([0], [0], marker="o", color="w",
                   markerfacecolor=_COL_SEC, markersize=9,
                   label="Secondary Data"),
        plt.Line2D([0], [0], marker="o", color="w",
                   markerfacecolor=_COL_ORG, markersize=9,
                   label="Experimental Data"),
    ]
    ax_legend.legend(
        handles=handles,
        title="Dataset", title_fontsize=10,
        fontsize=10, loc="center",
        frameon=True, framealpha=0.9,
        edgecolor="lightgray",
    )

    fig.suptitle(
        "Comparative distributions of mixture constituents "
        "(binders, fibers, and alkaline activators) and CS\n"
        "in the secondary and experimental datasets",
        fontsize=11, y=1.01,
    )

    path = os.path.join(save_dir, "eda_distribution.pdf")
    plt.savefig(path, dpi=400, bbox_inches="tight")
    plt.close()
    logger.info("Saved %s", path)
    print(f"[SAVED] {path}")


# ── Splitting ──────────────────────────────────────────────────────────────────

def make_splits(
    sec_df: pd.DataFrame,
    org_df: pd.DataFrame,
    seed:   int,
) -> tuple:
    """
    Create train / test / pool / validation splits for one experiment seed.

    Splitting logic
    ---------------
    Secondary data  →  (1 - SEC_SPLIT) train  |  SEC_SPLIT test
    Origin data     →  (n - VAL_SIZE) pool     |  VAL_SIZE  validation

    Scaler
    ------
    StandardScaler is fit on X_sec_train ONLY so no information from
    test, pool, or validation sets can influence feature scaling.

    Returns
    -------
    X_train, y_train : scaled secondary training arrays
    X_test,  y_test  : scaled secondary test arrays
    X_pool,  y_pool  : scaled Origin pool (unlabelled during AL)
    X_val,   y_val   : scaled Origin validation arrays
    scaler           : fitted StandardScaler (for inverse transforms in plotting)
    """
    X_sec_raw = sec_df[FEATURES].values.astype(float)
    y_sec      = sec_df[TARGET].values.astype(float)
    X_org_raw = org_df[FEATURES].values.astype(float)
    y_org      = org_df[TARGET].values.astype(float)

    # Secondary split
    X_tr_raw, X_te_raw, y_train, y_test = train_test_split(
        X_sec_raw, y_sec, test_size=SEC_SPLIT, random_state=seed
    )

    # Origin split  (validation size is fixed; rest becomes pool)
    X_pool_raw, X_val_raw, y_pool, y_val = train_test_split(
        X_org_raw, y_org, test_size=VAL_SIZE, random_state=seed
    )

    # ── Fit scaler on secondary training split ONLY ──────────────────────────
    scaler = StandardScaler()
    scaler.fit(X_tr_raw)

    X_train = scaler.transform(X_tr_raw)
    X_test  = scaler.transform(X_te_raw)
    X_pool  = scaler.transform(X_pool_raw)
    X_val   = scaler.transform(X_val_raw)

    # ── Leakage assertion ────────────────────────────────────────────────────
    # After StandardScaler fitted on X_train: mean≈0, std≈1 on training data.
    # If this fails, the scaler was fitted on something else — data leakage.
    train_means = X_train.mean(axis=0)
    train_stds  = X_train.std(axis=0)
    assert np.allclose(train_means, 0.0, atol=1e-6), (
        f"Leakage check failed: X_train column means are not ~0: {train_means}"
    )
    assert np.allclose(train_stds, 1.0, atol=1e-6), (
        f"Leakage check failed: X_train column stds are not ~1: {train_stds}"
    )

    return (
        X_train, y_train,
        X_test,  y_test,
        X_pool,  y_pool,
        X_val,   y_val,
        scaler,
    )
