import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib as mpl
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from . import config as cfg

mpl.rcParams["font.family"] = "serif"
mpl.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
sns.set_theme(style="ticks", font="serif")

R2_TITLE = "R\u00b2"  # "R²"


def _save(fig, name):
    path = os.path.join(cfg.FIG_DIR, f"{name}.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED FIGURE] {path}")


# --------------------------------------------------------------------------
# Table 1 / Table 2: descriptive statistics
# --------------------------------------------------------------------------
def descriptive_stats_table(X, y, feature_names, target_name="CS"):
    from scipy.stats import skew
    df = pd.DataFrame(X, columns=feature_names)
    df[target_name] = y
    rows = []
    for col in df.columns:
        v = df[col].values
        rows.append({
            "Feature": col, "Min": np.min(v), "Max": np.max(v),
            "Mean": np.mean(v), "Std Dev": np.std(v, ddof=1), "Skewness": skew(v),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Fig. 4: comparative distributions (secondary vs experimental)
# --------------------------------------------------------------------------
def plot_fig4_distributions(X_sec, y_sec, X_org, y_org, feature_names, plot_features=None):
    plot_features = plot_features or ["FA", "GGBS", "SF", "Fib", "SS", "SH"]
    idx_map = {f: i for i, f in enumerate(feature_names)}

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    axes = axes.flatten()

    for i, feat in enumerate(plot_features):
        ax = axes[i]
        j = idx_map[feat]
        ax.scatter(X_sec[:, j], y_sec, s=10, alpha=0.5, color="#4c72b0", label="Secondary Data")
        ax.scatter(X_org[:, j], y_org, s=10, alpha=0.5, color="#dd8452", label="Experimental Data")
        ax.set_xlabel(feat)
        ax.set_ylabel("CS")

    ax_density = axes[6]
    sns.kdeplot(y_sec, ax=ax_density, fill=True, color="#4c72b0", alpha=0.4, label="Secondary Data")
    sns.kdeplot(y_org, ax=ax_density, fill=True, color="#dd8452", alpha=0.4, label="Experimental Data")
    ax_density.set_xlabel("CS")
    ax_density.set_ylabel("Density")
    ax_density.legend(title="Dataset", fontsize=8)

    # 8th panel: standalone, larger legend (no axes/ticks), matching the
    # reference figure's dedicated legend box.
    axes[7].axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[7].legend(handles, labels, title="Dataset", loc="center",
                    fontsize=11, title_fontsize=12, frameon=True, markerscale=2)

    fig.tight_layout()
    _save(fig, "fig04_distributions_secondary_vs_experimental")


# --------------------------------------------------------------------------
# Fig. 5 / Fig. 6: learning curves on the validation set
# --------------------------------------------------------------------------
def plot_learning_curve(df_metrics, split, mode, fname, title=None):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sub_all = df_metrics[(df_metrics["Split"] == split) & (df_metrics["Mode"] == mode)]

    for ax, metric, ylabel in zip(axes, ["R2", "RMSE"], [R2_TITLE, "RMSE (MPa)"]):
        for strategy in cfg.STRATEGIES:
            sub = sub_all[sub_all["Strategy"] == strategy]
            if sub.empty:
                continue
            g = sub.groupby("Samples")[metric]
            samples = sorted(g.groups.keys())
            means = np.array([g.get_group(s).mean() for s in samples])
            mins = np.array([g.get_group(s).min() for s in samples])
            maxs = np.array([g.get_group(s).max() for s in samples])
            color = cfg.STRAT_COLORS[strategy]
            ax.plot(samples, means, marker="o", markersize=4, linewidth=2,
                     color=color, label=cfg.STRAT_LABELS[strategy])
            ax.fill_between(samples, mins, maxs, color=color, alpha=0.15)
        ax.set_xlabel("Number of samples")
        ax.set_ylabel(ylabel)
        if metric == "R2":
            ax.set_ylim(0, 1)
        ax.set_title(f"{ylabel} \u2014 {split} Set", fontweight="bold")
        ax.legend(fontsize=9, loc="best")
        ax.grid(alpha=0.3)


    fig.tight_layout()
    _save(fig, fname)


# --------------------------------------------------------------------------
# Fig. 7: R2/RMSE bar chart at 5/15/30 queries (with-secondary, validation)
# --------------------------------------------------------------------------
def plot_fig7_bar_comparison(df_metrics):
    sub_all = df_metrics[(df_metrics["Split"] == "Validation") & (df_metrics["Mode"] == "with_secondary")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    titles = [R2_TITLE, "RMSE"]

    for ax, metric, title in zip(axes, ["R2", "RMSE"], titles):
        width = 0.25
        x = np.arange(len(cfg.STRATEGIES))
        shades = ["#2f2f2f", "#7f7f7f", "#c7c7c7"]
        for k, n_q in enumerate(cfg.PRINT_AT):
            vals, errs = [], []
            for strategy in cfg.STRATEGIES:
                sub = sub_all[(sub_all["Strategy"] == strategy) & (sub_all["Samples"] == n_q)]
                vals.append(sub[metric].mean())
                errs.append(sub[metric].std(ddof=1) if len(sub) > 1 else 0.0)
            bars = ax.bar(x + (k - 1) * width, vals, width, yerr=errs, capsize=3,
                           color=shades[k], label=f"{n_q}")
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.2f}",
                        ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([cfg.STRAT_LABELS[s] for s in cfg.STRATEGIES])
        ax.set_title(title, fontweight="bold")
        ax.grid(alpha=0.3, axis="y")

    # Legend (with its title) appears once, on the RMSE panel only.
    axes[1].legend(title="Number of experimental samples", fontsize=8, loc="upper left")

    fig.tight_layout()
    _save(fig, "fig07_r2_rmse_5_15_30_queries")


# --------------------------------------------------------------------------
# Fig. 8: rank-biserial effect sizes
# --------------------------------------------------------------------------
def plot_fig8_effect_sizes(df_table4):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    titles = [R2_TITLE, "RMSE"]

    for ax, metric, title in zip(axes, ["R2", "RMSE"], titles):
        sub = df_table4[df_table4["Metric"] == metric].copy()
        labels = [f"{r['Model 1']}  vs  {r['Model 2']}" for _, r in sub.iterrows()]
        colors = ["#2ca02c" if s == "Yes" else "#b0b0b0" for s in sub["Significant"]]
        y_pos = np.arange(len(sub))
        ax.barh(y_pos, sub["r"], color=colors)
        for yp, r, sig in zip(y_pos, sub["r"], sub["Significant"]):
            marker = "*" if sig == "Yes" else ""
            ax.text(r + (0.02 if r >= 0 else -0.02), yp, f"{r:.3f}{marker}",
                     va="center", ha="left" if r >= 0 else "right", fontsize=8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8)
        ax.axvline(0, color="k", linewidth=0.8)


        from matplotlib.transforms import blended_transform_factory
        trans = blended_transform_factory(ax.transData, ax.transAxes)
        for lvl in (0.1, 0.2, 0.3, 0.4):
            ax.axvline(lvl, color="gray", linestyle=":", linewidth=0.8, alpha=0.7)
        ax.text(0.18, 0.99, "Small", transform=trans, fontsize=8, style="italic",
                color="gray", rotation=90, va="top", ha="center")
        ax.text(0.28, 0.99, "Medium", transform=trans, fontsize=8, style="italic",
                color="gray", rotation=90, va="top", ha="center")
        ax.text(0.38, 0.99, "Large", transform=trans, fontsize=8, style="italic",
                color="gray", rotation=90, va="top", ha="center")

        ax.set_xlim(-1.1, 1.1)
        ax.set_xlabel("Rank-Biserial $r$")
        ax.set_title(title, fontweight="bold")
        ax.grid(alpha=0.3, axis="x")

    sig_patch = mpatches.Patch(color="#2ca02c", label="Significant ($p$ < 0.05)")
    ns_patch = mpatches.Patch(color="#b0b0b0", label="Not significant")
    fig.legend(handles=[sig_patch, ns_patch], loc="lower center", ncol=2,
               fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.05))

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    _save(fig, "fig08_rank_biserial_effect_sizes")


# --------------------------------------------------------------------------
# Fig. 9: PCA / t-SNE of first 5 queried samples per strategy
# --------------------------------------------------------------------------
def plot_fig9_pca_tsne(case_results, n_show=5):
    fig, axes = plt.subplots(2, len(cfg.STRATEGIES), figsize=(4 * len(cfg.STRATEGIES), 7))

    for col, strategy in enumerate(cfg.STRATEGIES):
        res = case_results[strategy]
        X_pool = res["X_pool"]
        sel = res["selected_indices"][:n_show]

        pca = PCA(n_components=2, random_state=cfg.RANDOM_STATE_MISC)
        pcs = pca.fit_transform(X_pool)
        n_tsne = len(X_pool)
        perpl = max(5, min(30, n_tsne - 1))
        tsne = TSNE(n_components=2, random_state=cfg.RANDOM_STATE_MISC, perplexity=perpl, init="pca")
        ts = tsne.fit_transform(X_pool)

        for row, coords, ylabel in [(0, pcs, "PCA\nPC2"), (1, ts, "t-SNE\nt-SNE 2")]:
            ax = axes[row, col]
            ax.scatter(coords[:, 0], coords[:, 1], s=15, color="lightgray", label="Pool")
            cmap = plt.cm.autumn_r
            for k, gidx in enumerate(sel):
                pos = np.where(np.arange(len(X_pool)) == gidx)[0]
                if len(pos) == 0:
                    continue
                ax.scatter(coords[pos, 0], coords[pos, 1], s=60,
                           color=cmap((k + 1) / n_show), edgecolor="k",
                           label=f"Iter {k + 1}")
            if row == 0:
                ax.set_title(cfg.STRAT_LABELS[strategy], fontweight="bold")
                ax.set_xlabel("PC1")
            else:
                ax.set_xlabel("t-SNE 1")
            if col == 0:
                ax.set_ylabel(ylabel)
            if col == len(cfg.STRATEGIES) - 1:
                ax.legend(fontsize=6, loc="upper right")

    # No figure-level suptitle, matching the reference figure.
    fig.tight_layout()
    _save(fig, "fig09_pca_tsne_first5_queries")


# --------------------------------------------------------------------------
# Fig. 10: sample selection behavior (query order + CS distribution)
# --------------------------------------------------------------------------
def plot_fig10_selection_behavior(case_results, n_show=5):
    strategies_shown = ["uncertainty", "greedy_x", "greedy_y"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    pool_cs = case_results["uncertainty"]["y_pool"]
    ax.scatter(pool_cs, np.zeros_like(pool_cs) - 1, color="lightgray", s=25, label="Pool", zorder=1)

    for row, strategy in enumerate(strategies_shown):
        res = case_results[strategy]
        sel = res["selected_indices"][:n_show]
        cs_vals = res["y_pool"][sel]
        color = cfg.STRAT_COLORS[strategy]
        ax.scatter(cs_vals, [row] * len(cs_vals), color=color, s=60, zorder=2,
                   label=cfg.STRAT_LABELS[strategy])
        for k, v in enumerate(cs_vals):
            ax.annotate(str(k + 1), (v, row), textcoords="offset points",
                        xytext=(0, 6), fontsize=8, ha="center", color=color, fontweight="bold")
    ax.set_yticks(range(len(strategies_shown)))
    ax.set_yticklabels([cfg.STRAT_LABELS[s] for s in strategies_shown])
    ax.set_xlabel("CS (MPa)")
    # Kept exactly as in the reference figure caption, including its
    # unbalanced closing parenthesis.
    ax.set_title("(a) Query order of the selected samples)", fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")

    ax2 = axes[1]
    box_data = [pool_cs]
    box_labels = ["Pool"]
    box_colors = ["lightgray"]
    for strategy in strategies_shown:
        res = case_results[strategy]
        sel = res["selected_indices"][:n_show]
        box_data.append(res["y_pool"][sel])
        box_labels.append(cfg.STRAT_LABELS[strategy])
        box_colors.append(cfg.STRAT_COLORS[strategy])

    positions = np.arange(1, len(box_data) + 1)


    parts = ax2.violinplot(box_data, positions=positions, showmeans=False,
                            showmedians=False, showextrema=False, widths=0.8)
    for pc, color in zip(parts["bodies"], box_colors):
        pc.set_facecolor(color)
        pc.set_alpha(0.55)
        pc.set_edgecolor("black")
        pc.set_linewidth(0.8)

    bp = ax2.boxplot(box_data, positions=positions, widths=0.15, patch_artist=True,
                      showfliers=True, medianprops={"color": "black", "linewidth": 1.5})
    for patch in bp["boxes"]:
        patch.set_facecolor("white")
        patch.set_alpha(0.9)

    for i, data in enumerate(box_data):
        med = np.median(data)
        ax2.text(positions[i], med, f"{med:.1f}", ha="center", va="center", fontsize=8,
                  bbox=dict(boxstyle="round", fc="white", alpha=0.8))

    ax2.set_xticks(positions)
    ax2.set_xticklabels(box_labels)
    ax2.set_ylabel("CS (MPa)")
    ax2.set_title("(b) CS Distribution of the selected samples", fontweight="bold")

    # No figure-level suptitle, matching the reference figure.
    fig.tight_layout()
    _save(fig, "fig10_sample_selection_behavior")


# --------------------------------------------------------------------------
# Fig. 11 / Fig. 12: batch-size comparison
# --------------------------------------------------------------------------
def plot_batch_size_comparison(df_batch, strategy, fname, title=None):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sub_all = df_batch[(df_batch["Strategy"] == strategy) & (df_batch["Split"] == "Validation")]
    cmap = plt.cm.tab10

    for ax, metric, ylabel in zip(axes, ["R2", "RMSE"], [R2_TITLE, "RMSE"]):
        for i, k in enumerate(cfg.BATCH_SIZES):
            sub = sub_all[sub_all["BatchK"] == k]
            if sub.empty:
                continue
            g = sub.groupby("Samples")[metric]
            samples = sorted(g.groups.keys())
            means = np.array([g.get_group(s).mean() for s in samples])
            mins = np.array([g.get_group(s).min() for s in samples])
            maxs = np.array([g.get_group(s).max() for s in samples])
            color = cmap(i)
            ax.plot(samples, means, marker="o", markersize=3, label=f"Batch = {k}", color=color)
            ax.fill_between(samples, mins, maxs, color=color, alpha=0.15)
        ax.set_xlabel("Number of samples")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel, fontweight="bold")
        ax.legend(fontsize=8, ncol=2)
        ax.grid(alpha=0.3)

    fig.tight_layout()
    _save(fig, fname)
