"""
Statistical analyses for Sec. 3.2.1(b) — Table 4 / Fig. 8 (Wilcoxon signed-rank
test + rank-biserial correlation effect sizes) and Table 5 (reliability of the
uncertainty-guided acquisition).
"""
import itertools
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, rankdata, spearmanr, ttest_1samp

from . import config as cfg
from .gpr_model import new_gpr
from .query_strategies import query_uncertainty


def rank_biserial_wilcoxon(x, y):
    """
    Paired Wilcoxon signed-rank test + rank-biserial correlation effect size.
    r = (W+ - W-) / (W+ + W-), following Kerby (2014) / Gignac & Szodorai [44].
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    diff = x - y
    diff = diff[diff != 0]
    if len(diff) == 0:
        return 0.0, 1.0
    ranks = rankdata(np.abs(diff))
    r_plus = ranks[diff > 0].sum()
    r_minus = ranks[diff < 0].sum()
    denom = r_plus + r_minus
    r = (r_plus - r_minus) / denom if denom > 0 else 0.0
    try:
        _, p = wilcoxon(x, y)
    except ValueError:
        p = 1.0
    return float(r), float(p)


def effect_size_label(r):
    ar = abs(r)
    if ar < 0.3:
        return "Small"
    elif ar < 0.5:
        return "Medium"
    else:
        return "Large"


def build_table4_effect_sizes(df_metrics, n_query=5):
    """
    Table 4: pairwise Wilcoxon signed-rank + rank-biserial r between the four
    query strategies, evaluated at `n_query` queried samples on the
    Validation split, paired by seed. Computed for both R2 and RMSE.
    """
    rows = []
    for metric in ["R2", "RMSE"]:
        # Build seed x strategy matrix at Samples == n_query, Validation split
        sub = df_metrics[(df_metrics["Split"] == "Validation") &
                          (df_metrics["Samples"] == n_query)]
        pivot = sub.pivot_table(index="Seed", columns="Strategy", values=metric, aggfunc="mean")
        for s1, s2 in itertools.combinations(cfg.STRATEGIES, 2):
            if s1 not in pivot.columns or s2 not in pivot.columns:
                continue
            common = pivot[[s1, s2]].dropna()
            r, p = rank_biserial_wilcoxon(common[s1].values, common[s2].values)
            rows.append({
                "Metric": metric,
                "Model 1": cfg.STRAT_LABELS[s1],
                "Model 2": cfg.STRAT_LABELS[s2],
                "r": round(r, 3),
                "p-value": round(p, 4),
                "Significant": "Yes" if p < 0.05 else "No",
                "Effect Size": effect_size_label(r),
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Table 5: Reliability of uncertainty-guided acquisition (first 5 iterations)
# --------------------------------------------------------------------------
def _stars(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def build_table5_reliability(seed_splits, n_iters=5):
    """
    For the Uncertainty strategy, re-run the AL loop (batch=1) and at each
    of the first `n_iters` iterations record, BEFORE querying:
      - error percentile of the sample about to be queried within the
        available pool's |true - predicted| error distribution
      - Precision@20%: whether that sample's error percentile >= 80th pct
      - Spearman rank correlation between predictive std and |error| across
        the available pool
    Aggregated as mean +/- SE over seeds, tested against the random baseline
    (50th percentile, 0.20 precision, 0 correlation) with a one-sample t-test.
    """
    from .al_engine import compute_metrics  # noqa: local import to avoid cycle

    per_iter = {i: {"pct": [], "prec": [], "rho": []} for i in range(1, n_iters + 1)}

    for seed_idx, splits in seed_splits.items():
        X_sec_train, y_sec_train = splits["X_sec_train"], splits["y_sec_train"]
        X_pool_full, y_pool_full = splits["X_pool"], splits["y_pool"]
        seed = cfg.BASE_SEED + seed_idx

        X_train, y_train = X_sec_train.copy(), y_sec_train.copy()
        avail_mask = np.ones(len(X_pool_full), dtype=bool)

        model = new_gpr(seed)
        model.fit(X_train, y_train)

        for it in range(1, n_iters + 1):
            avail_idx = np.where(avail_mask)[0]
            if avail_idx.size == 0:
                break
            X_avail, y_avail = X_pool_full[avail_idx], y_pool_full[avail_idx]

            mean_pred, std_pred = model.predict(X_avail, return_std=True)
            abs_err = np.abs(y_avail - mean_pred)

            # sample about to be queried (argmax std)
            q_local = int(np.argmax(std_pred))

            pct = 100.0 * (abs_err < abs_err[q_local]).mean()
            hit = 1.0 if pct >= 80.0 else 0.0
            rho = spearmanr(std_pred, abs_err).correlation if len(std_pred) > 2 else np.nan

            per_iter[it]["pct"].append(pct)
            per_iter[it]["prec"].append(hit)
            per_iter[it]["rho"].append(rho)

            # advance the loop exactly like the Uncertainty AL run (batch=1)
            g_idx = avail_idx[q_local]
            X_train = np.vstack([X_train, X_pool_full[g_idx:g_idx + 1]])
            y_train = np.concatenate([y_train, y_pool_full[g_idx:g_idx + 1]])
            avail_mask[g_idx] = False
            model = new_gpr(seed)
            model.fit(X_train, y_train)

    rows = []
    all_pct, all_prec, all_rho = [], [], []
    for it in range(1, n_iters + 1):
        pct_arr = np.array(per_iter[it]["pct"])
        prec_arr = np.array(per_iter[it]["prec"])
        rho_arr = np.array([r for r in per_iter[it]["rho"] if not np.isnan(r)])

        _, p_pct = ttest_1samp(pct_arr, 50.0) if len(pct_arr) > 1 else (None, 1.0)
        _, p_prec = ttest_1samp(prec_arr, 0.20) if len(prec_arr) > 1 else (None, 1.0)
        _, p_rho = ttest_1samp(rho_arr, 0.0) if len(rho_arr) > 1 else (None, 1.0)

        rows.append({
            "Iteration": it,
            "Error percentile (%)": f"{pct_arr.mean():.1f} ± {pct_arr.std(ddof=1) / np.sqrt(len(pct_arr)):.1f} {_stars(p_pct)}",
            "Precision@20%": f"{prec_arr.mean():.3f} ± {prec_arr.std(ddof=1) / np.sqrt(len(prec_arr)):.3f} {_stars(p_prec)}",
            "Spearman (sigma, |e|)": f"{rho_arr.mean():.3f} ± {rho_arr.std(ddof=1) / np.sqrt(len(rho_arr)):.3f} {_stars(p_rho)}",
        })
        all_pct.extend(pct_arr.tolist())
        all_prec.extend(prec_arr.tolist())
        all_rho.extend(rho_arr.tolist())

    all_pct, all_prec, all_rho = np.array(all_pct), np.array(all_prec), np.array(all_rho)
    _, p_pct = ttest_1samp(all_pct, 50.0)
    _, p_prec = ttest_1samp(all_prec, 0.20)
    _, p_rho = ttest_1samp(all_rho, 0.0)
    rows.append({
        "Iteration": "Mean (Iter 1-5)",
        "Error percentile (%)": f"{all_pct.mean():.1f} ± {all_pct.std(ddof=1) / np.sqrt(len(all_pct)):.1f} {_stars(p_pct)}",
        "Precision@20%": f"{all_prec.mean():.3f} ± {all_prec.std(ddof=1) / np.sqrt(len(all_prec)):.3f} {_stars(p_prec)}",
        "Spearman (sigma, |e|)": f"{all_rho.mean():.3f} ± {all_rho.std(ddof=1) / np.sqrt(len(all_rho)):.3f} {_stars(p_rho)}",
    })
    return pd.DataFrame(rows)
