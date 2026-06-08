"""
Aggregate per-seed results and run pairwise statistical tests.
"""

import logging
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

logger = logging.getLogger(__name__)


# ── Summary ────────────────────────────────────────────────────────────────────

def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute mean ± std of R², MAE, RMSE, MAPE grouped by
    (Strategy, BatchSize, Iter, Split).

    Returns
    -------
    pd.DataFrame with flat column names: R2_mean, R2_std, MAE_mean, …
    """
    metrics = ["R2", "MAE", "RMSE", "MAPE"]
    agg     = {m: ["mean", "std"] for m in metrics}

    summary = (
        df.groupby(["Strategy", "BatchSize", "Iter", "Split"])
        .agg(agg)
        .reset_index()
    )
    summary.columns = ["_".join(c).strip("_") for c in summary.columns]
    return summary


# ── Wilcoxon at fixed iteration ────────────────────────────────────────────────

def wilcoxon_tests(
    df:         pd.DataFrame,
    split:      str = "Validation",
    batch_size: int = 1,
    at_iter:    int = 5,
) -> pd.DataFrame:
    """
    Pairwise Wilcoxon signed-rank tests on R² at a specific AL iteration
    (default iter=5, i.e. after querying 5 samples) across all 20 seeds.

    Using a fixed iteration (rather than "final") lets readers compare
    strategies at the same sample budget — which is the key question in
    the paper.

    Parameters
    ----------
    df         : raw results DataFrame from run_experiment()
    split      : "Validation" or "Test"
    batch_size : batch-size experiment to use (default 1)
    at_iter    : AL iteration at which to compare (default 5)

    Returns
    -------
    pd.DataFrame with columns:
        Strategy A | Strategy B | Mean R² A | Mean R² B | Statistic | p-value | Significant
    """
    sub = df[
        (df["Split"]     == split) &
        (df["BatchSize"] == batch_size) &
        (df["Iter"]      == at_iter)
    ]

    if sub.empty:
        logger.warning(
            "No records found for split=%s, batch=%d, iter=%d. "
            "Using last available iteration per seed instead.",
            split, batch_size, at_iter,
        )
        # Fallback: use final available iteration per seed × strategy
        sub_all = df[(df["Split"] == split) & (df["BatchSize"] == batch_size)]
        sub = (
            sub_all.groupby(["Strategy", "Seed"])
            .apply(lambda g: g.loc[g["Iter"].idxmax()])
            .reset_index(drop=True)
        )

    # R² per seed × strategy at the chosen iteration
    r2_by_strategy = {}
    for strategy in df["Strategy"].unique():
        vals = sub[sub["Strategy"] == strategy]["R2"].values
        if len(vals):
            r2_by_strategy[strategy] = vals

    rows = []
    for s_a, s_b in combinations(r2_by_strategy.keys(), 2):
        a = r2_by_strategy[s_a]
        b = r2_by_strategy[s_b]

        # Align lengths (truncate to shortest — can differ if early stopping hit)
        n   = min(len(a), len(b))
        a, b = a[:n], b[:n]

        if np.allclose(a, b) or n < 2:
            stat, p = np.nan, np.nan
        else:
            stat, p = wilcoxon(a, b)

        rows.append({
            "Strategy A":  s_a,
            "Strategy B":  s_b,
            "Mean R² A":   round(float(np.mean(a)), 4),
            "Mean R² B":   round(float(np.mean(b)), 4),
            "Statistic":   round(stat, 4) if not np.isnan(stat) else np.nan,
            "p-value":     round(p,    6) if not np.isnan(p)    else np.nan,
            "Significant": "Yes" if (not np.isnan(p) and p < 0.05) else "No",
        })
        logger.info(
            "Wilcoxon (iter=%d) %s vs %s: W=%.4f  p=%.6f",
            at_iter, s_a, s_b,
            rows[-1]["Statistic"] if not np.isnan(rows[-1]["Statistic"]) else -1,
            rows[-1]["p-value"]   if not np.isnan(rows[-1]["p-value"])   else -1,
        )

    return pd.DataFrame(rows)
