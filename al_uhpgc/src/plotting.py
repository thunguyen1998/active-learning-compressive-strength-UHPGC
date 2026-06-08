"""
All plotting functions.

Figures produced
----------------
1.  plot_learning_curves()    — 2×2 grid, 4 metrics, Validation set
                                matching Image 1 of the paper
2.  plot_batch_comparison()   — 2×2 grid, 4 metrics, Uncertainty & Greedy Y
                                matching Image 2 of the paper
3.  plot_pca_tsne()           — PCA & t-SNE of queried samples
4.  plot_shap()               — SHAP beeswarm, bar, dependence, waterfall
5.  plot_pdp()                — PDP + ICE curves

Visual style
------------
* Markers on every data point (matching the paper figures)
* Shaded band = mean ± 1 std across 20 seeds
* Times New Roman serif font, 400 dpi PDF
* Axes: no top/right spine; light grid
"""

import os
import logging

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.ticker as mticker

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.inspection import partial_dependence
import shap

from config import (
    FEATURES, OUT_DIR, COLORS, LABELS, MARKERS,
    STRATEGIES, BATCH_SIZES, N_SEEDS,
)

logger = logging.getLogger(__name__)

mpl.rcParams["font.family"]        = "serif"
mpl.rcParams["font.serif"]         = ["Times New Roman", "DejaVu Serif"]
mpl.rcParams["axes.titleweight"]   = "bold"
mpl.rcParams["axes.titlesize"]     = 12
mpl.rcParams["axes.labelsize"]     = 10
mpl.rcParams["xtick.labelsize"]    = 9
mpl.rcParams["ytick.labelsize"]    = 9
mpl.rcParams["legend.fontsize"]    = 9
mpl.rcParams["legend.framealpha"] = 0.85

_SHAP_NSAMPLES = 300

# Batch colours matching Image 2
_BATCH_COLORS = {
    1:  "#1f77b4",
    2:  "#ff7f0e",
    3:  "#2ca02c",
    5:  "#d62728",
    10: "#9467bd",
}


# ── helpers ────────────────────────────────────────────────────────────────────

def _style_ax(ax):
    """Remove top/right spines, add light grid — applied to every subplot."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.3, linewidth=0.7, linestyle="-")
    ax.set_axisbelow(True)


def _save(save_dir: str, filename: str) -> None:
    path = os.path.join(save_dir, filename)
    plt.savefig(path, dpi=400, bbox_inches="tight")
    plt.close()
    logger.info("Saved %s", path)
    print(f"[SAVED] {path}")


# ── 1. Learning curves (Image 1) ───────────────────────────────────────────────

def plot_learning_curves(
    summary:    pd.DataFrame,
    batch_size: int = 1,
    split:      str = "Validation",
    save_dir:   str = OUT_DIR,
) -> None:
    """
    2×2 grid of learning curves matching Image 1 of the paper.

    Panels (top-left → bottom-right): R², MAE, RMSE, MAPE
    One coloured line per strategy, with marker on every data point
    and shaded ±1 std band across 20 seeds.

    Parameters
    ----------
    summary    : output of aggregation.summarise()
    batch_size : which batch-size experiment to plot (default 1)
    split      : "Validation" (default) or "Test"
    """
    metric_cfg = [
        # (column, y-label, panel title)
        ("R2",   r"$R^2$",     f"R2 - {split} Set"),
        ("MAE",  "MAE",        f"MAE - {split} Set"),
        ("RMSE", "RMSE",       f"RMSE - {split} Set"),
        ("MAPE", "MAPE",       f"MAPE - {split} Set"),
    ]

    sub = summary[
        (summary["BatchSize"] == batch_size) &
        (summary["Split"]     == split)
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()

    for ax, (metric, ylabel, title) in zip(axes, metric_cfg):
        for strategy in STRATEGIES:
            d = sub[sub["Strategy"] == strategy].sort_values("Iter")
            if d.empty:
                continue

            x   = d["Iter"].values
            mu  = d[f"{metric}_mean"].values
            sig = d[f"{metric}_std"].values
            c   = COLORS[strategy]
            mk  = MARKERS[strategy]

            # Line + marker on every point (matching paper style)
            ax.plot(
                x, mu,
                color=c, marker=mk, markersize=5,
                linewidth=1.8, markevery=1,
                label=LABELS[strategy], zorder=3,
            )
            ax.fill_between(
                x, mu - sig, mu + sig,
                color=c, alpha=0.18, zorder=2,
            )

        ax.set_title(title)
        ax.set_xlabel("Number of samples")
        ax.set_ylabel(ylabel)
        ax.legend(loc="best")
        _style_ax(ax)

    fig.suptitle(
        f"Learning Curves — {split} Set  (mean ± std, {N_SEEDS} seeds)",
        fontsize=13, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    _save(save_dir, f"learning_curves_{split.lower()}.pdf")


# ── 2. Batch comparison (Image 2) ─────────────────────────────────────────────

def plot_batch_comparison(
    summary:  pd.DataFrame,
    split:    str = "Validation",
    save_dir: str = OUT_DIR,
) -> None:
    """
    2×2 grid of R², MAE, RMSE, MAPE for Uncertainty AND Greedy Y,
    one coloured line per batch size — matching Image 2 of the paper.

    Two separate PDF files are produced:
      batch_comparison_uncertainty_<split>.pdf
      batch_comparison_greedyy_<split>.pdf

    Each file has a 2×2 panel layout (R², MAE, RMSE, MAPE).
    """
    metric_cfg = [
        ("R2",   r"$R^2$", "R2"),
        ("MAE",  "MAE",    "MAE"),
        ("RMSE", "RMSE",   "RMSE"),
        ("MAPE", "MAPE",   "MAPE"),
    ]

    for strategy in ["uncertainty", "greedy_y"]:
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        axes = axes.flatten()

        for ax, (metric, ylabel, title) in zip(axes, metric_cfg):
            for bs in BATCH_SIZES:
                d = summary[
                    (summary["Strategy"]  == strategy) &
                    (summary["BatchSize"] == bs) &
                    (summary["Split"]     == split)
                ].sort_values("Iter")

                if d.empty:
                    continue

                x   = d["Iter"].values
                mu  = d[f"{metric}_mean"].values
                sig = d[f"{metric}_std"].values
                c   = _BATCH_COLORS.get(bs, "gray")

                ax.plot(
                    x, mu,
                    color=c, marker="o", markersize=5,
                    linewidth=1.8, markevery=1,
                    label=f"Batch = {bs}", zorder=3,
                )
                ax.fill_between(
                    x, mu - sig, mu + sig,
                    color=c, alpha=0.15, zorder=2,
                )

            ax.set_title(title)
            ax.set_xlabel("Number of Samples")
            ax.set_ylabel(ylabel)

            # 2-column legend matching Image 2
            ax.legend(
                ncol=2, loc="best",
                columnspacing=0.8, handlelength=1.5,
            )
            _style_ax(ax)

        strat_label = LABELS[strategy]
        fig.suptitle(
            f"{strat_label} — Batch Size Comparison  "
            f"(mean ± std, {N_SEEDS} seeds, {split} Set)",
            fontsize=13, fontweight="bold", y=1.01,
        )
        plt.tight_layout()
        fname = f"batch_comparison_{strategy}_{split.lower()}.pdf"
        _save(save_dir, fname)


# ── 3. PCA & t-SNE ────────────────────────────────────────────────────────────

def plot_pca_tsne(
    X_pool_raw:           np.ndarray,
    queried_per_strategy: dict,
    n_show:               int = 5,
    save_dir:             str = OUT_DIR,
) -> None:
    """
    PCA (top row) and t-SNE (bottom row) for the first n_show queried samples.

    X_pool_raw : raw (unscaled) pool feature matrix for physical-space distances.
    queried_per_strategy : {strategy: [pool_idx_iter1, …]}
    """
    iter_colors = {
        1: "#f5c542", 2: "#f5a623", 3: "#e05c00",
        4: "#c0392b", 5: "#7b0000",
    }

    pca  = PCA(n_components=2, random_state=0).fit(X_pool_raw)
    tsne = TSNE(
        n_components=2, random_state=0,
        perplexity=min(30, len(X_pool_raw) - 1),
    )
    X_pca  = pca.transform(X_pool_raw)
    X_tsne = tsne.fit_transform(X_pool_raw)

    fig, axes = plt.subplots(2, len(STRATEGIES),
                             figsize=(4 * len(STRATEGIES), 8))

    for col, strategy in enumerate(STRATEGIES):
        queried = queried_per_strategy.get(strategy, [])[:n_show]

        for row, (X_2d, xlabel, ylabel) in enumerate([
            (X_pca,  "PC 1",    "PC 2"),
            (X_tsne, "t-SNE 1", "t-SNE 2"),
        ]):
            ax = axes[row][col]
            ax.scatter(X_2d[:, 0], X_2d[:, 1],
                       c="lightgray", s=18, alpha=0.5, zorder=1)
            for rank, idx in enumerate(queried, start=1):
                ax.scatter(X_2d[idx, 0], X_2d[idx, 1],
                           c=iter_colors.get(rank, "#333"), s=80, zorder=3,
                           label=f"Iter {rank}" if col == 0 else "")
            if row == 0:
                ax.set_title(LABELS[strategy])
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            _style_ax(ax)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w",
                   markerfacecolor=iter_colors[i], markersize=8,
                   label=f"Iter {i}")
        for i in range(1, n_show + 1)
    ] + [plt.Line2D([0], [0], marker="o", color="w",
                    markerfacecolor="lightgray", markersize=8, label="Pool")]
    fig.legend(handles=handles, loc="lower center",
               ncol=n_show + 1, fontsize=9, bbox_to_anchor=(0.5, -0.02))

    plt.suptitle("PCA and t-SNE — First 5 Queried Samples per Strategy",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    _save(save_dir, "pca_tsne_queried.pdf")


# ── 4. SHAP ───────────────────────────────────────────────────────────────────

def plot_shap(
    model,
    X_train:       np.ndarray,
    scaler,
    feature_names: list = FEATURES,
    save_dir:      str  = OUT_DIR,
) -> None:
    """
    Four SHAP figures: beeswarm, bar, dependence (top-4), waterfall (median sample).
    X_train must be in StandardScaler space (same as training).
    scaler is used to inverse-transform feature values for axis labels.
    """
    print(f"Computing SHAP values (nsamples={_SHAP_NSAMPLES}) …")
    background = shap.kmeans(X_train, min(10, len(X_train)))
    explainer  = shap.KernelExplainer(model.predict, background)
    shap_vals  = explainer.shap_values(X_train, nsamples=_SHAP_NSAMPLES)

    # (a) Beeswarm
    plt.figure(figsize=(8, 6))
    shap.summary_plot(shap_vals, X_train, feature_names=feature_names,
                      show=False, plot_type="dot")
    plt.xlabel("SHAP value (impact on model output)")
    plt.title("SHAP Beeswarm — Feature Importance", fontweight="bold")
    plt.tight_layout()
    _save(save_dir, "shap_beeswarm.pdf")

    # (b) Bar
    plt.figure(figsize=(7, 5))
    shap.summary_plot(shap_vals, X_train, feature_names=feature_names,
                      show=False, plot_type="bar")
    plt.title("Mean |SHAP| — Global Feature Ranking", fontweight="bold")
    plt.tight_layout()
    _save(save_dir, "shap_bar.pdf")

    # (c) Dependence — top-4 features
    mean_abs   = np.abs(shap_vals).mean(axis=0)
    top4_idx   = np.argsort(mean_abs)[::-1][:4]
    X_original = scaler.inverse_transform(X_train)

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, fi in zip(axes.flatten(), top4_idx):
        ax.scatter(X_original[:, fi], shap_vals[:, fi],
                   c=X_original[:, fi], cmap="coolwarm",
                   alpha=0.7, s=30, edgecolors="none")
        ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
        ax.set_xlabel(feature_names[fi])
        ax.set_ylabel("SHAP value")
        ax.set_title(f"Dependence: {feature_names[fi]}", fontweight="bold")
        _style_ax(ax)
    plt.suptitle("SHAP Dependence Plots — Top 4 Features",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    _save(save_dir, "shap_dependence.pdf")

    # (d) Waterfall — sample with median predicted CS
    y_pred  = model.predict(X_train)
    med_idx = int(np.argmin(np.abs(y_pred - np.median(y_pred))))
    exp_val = float(explainer.expected_value)
    sv      = shap_vals[med_idx]
    order   = np.argsort(np.abs(sv))[::-1]
    cumulative = [exp_val]
    for i in order:
        cumulative.append(cumulative[-1] + sv[i])

    fig, ax = plt.subplots(figsize=(8, 6))
    for rank, fi in enumerate(order):
        val   = sv[fi]
        color = "#d62728" if val > 0 else "#1f77b4"
        ax.barh(rank, val, left=cumulative[rank], color=color, alpha=0.85)
        ax.text(
            cumulative[rank] + val + (0.2 if val > 0 else -0.2), rank,
            f"{val:+.2f}", va="center",
            ha="left" if val > 0 else "right", fontsize=8,
        )
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([feature_names[i] for i in order])
    ax.axvline(exp_val, color="black", linewidth=1.2, linestyle="--",
               label=f"Base = {exp_val:.2f}")
    ax.set_xlabel("CS (MPa)")
    ax.set_title(
        f"SHAP Waterfall — Median Sample (pred={y_pred[med_idx]:.1f} MPa)",
        fontweight="bold",
    )
    ax.legend(fontsize=8, loc="lower right")
    _style_ax(ax)
    plt.tight_layout()
    _save(save_dir, "shap_waterfall.pdf")


# ── 5. PDP + ICE ──────────────────────────────────────────────────────────────

def plot_pdp(
    model,
    X_train:       np.ndarray,
    scaler,
    feature_names: list = FEATURES,
    save_dir:      str  = OUT_DIR,
) -> None:
    """
    PDP + ICE for every feature. X-axes inverse-transformed to original units.
    ICE = thin gray lines; PDP = bold blue average.
    """
    n_cols = 5
    n_rows = int(np.ceil(len(feature_names) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4 * n_cols, 3.5 * n_rows))
    axes = axes.flatten()

    for i, feat in enumerate(feature_names):
        fi = feature_names.index(feat)
        pd_result = partial_dependence(
            model, X_train, features=[fi],
            kind="both", grid_resolution=50,
        )
        grid_sc    = pd_result["grid_values"][0]
        pdp_vals   = pd_result["average"][0]
        ice_vals   = pd_result["individual"][0]

        dummy = np.zeros((len(grid_sc), len(feature_names)))
        dummy[:, fi] = grid_sc
        grid_orig = scaler.inverse_transform(dummy)[:, fi]

        ax = axes[i]
        for ice_row in ice_vals:
            ax.plot(grid_orig, ice_row, color="gray", alpha=0.15, linewidth=0.6)
        ax.plot(grid_orig, pdp_vals, color="#1f77b4", linewidth=2.2, label="PDP")
        ax.set_xlabel(feat)
        ax.set_ylabel("CS (MPa)")
        ax.set_title(feat, fontweight="bold")
        _style_ax(ax)

    axes[0].legend(fontsize=8)
    for j in range(len(feature_names), len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Partial Dependence Plots with ICE Curves",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    _save(save_dir, "pdp_ice.pdf")
