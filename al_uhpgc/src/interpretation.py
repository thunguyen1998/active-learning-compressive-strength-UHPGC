"""
Model interpretation for Sec. 2.5 / 3.3: SHAP, PDP+ICE, clustered SHAP by
binder system, and local waterfall explanations (Fig. 13-16).

The interpreted model is the Uncertainty-strategy AL model (batch k=1) at
the 5th query iteration, as stated in Sec. 3.3: "The Uncertainty-based
model with a query batch size of 1 at the 5th query iteration was selected
for post hoc analysis."
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import shap
from sklearn.inspection import PartialDependenceDisplay

from . import config as cfg


def make_shap_explainer(model, X_background, n_bg=50, seed=0):
    bg = shap.sample(X_background, min(n_bg, len(X_background)), random_state=seed)
    return shap.Explainer(model.predict, bg, feature_names=cfg.FEATURE_COLS)


def _save(fig_or_none, name):
    path = os.path.join(cfg.FIG_DIR, f"{name}.png")
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[SAVED FIGURE] {path}")


def plot_fig13_shap_summary(model, X_background, X_summary, seed, scaler=None):
    """Fig. 13: SHAP summary (beeswarm) plot. If `scaler` is given, the
    feature-value color-coding is shown in original physical units."""
    explainer = make_shap_explainer(model, X_background, seed=seed)
    shap_values = explainer(X_summary)
    X_display = X_summary if scaler is None else X_summary * scaler.scale_ + scaler.mean_
    plt.figure(figsize=(8, 6))
    shap.summary_plot(shap_values.values, X_display, feature_names=cfg.FEATURE_COLS, show=False)
    plt.tight_layout()
    _save(None, "fig13_shap_summary")
    return explainer, shap_values


def plot_fig14_pdp_ice(model, X_data, scaler=None):
    """
    Fig. 14: PDP + ICE for all 13 features. If `scaler` (the StandardScaler
    fit on the secondary training subset) is provided, the x-axis of each
    panel is relabeled in original physical units for interpretability,
    since the model itself operates on standardized features.
    """
    n_features = len(cfg.FEATURE_COLS)
    n_cols = 4
    n_rows = int(np.ceil(n_features / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3.2 * n_rows))
    axes = np.array(axes).reshape(-1)

    PartialDependenceDisplay.from_estimator(
        model, X_data, features=list(range(n_features)),
        feature_names=cfg.FEATURE_COLS, kind="both",
        ice_lines_kw={"alpha": 0.15, "color": "steelblue", "linewidth": 0.6},
        pd_line_kw={"color": "blue", "linewidth": 2, "linestyle": "--"},
        ax=axes[:n_features],
    )

    # Bold feature-name title above each panel, matching the reference figure.
    for i, feat in enumerate(cfg.FEATURE_COLS):
        axes[i].set_title(feat, fontweight="bold")

    if scaler is not None:
        mean_, scale_ = scaler.mean_, scaler.scale_
        for i in range(n_features):
            ax = axes[i]
            ticks = ax.get_xticks()
            orig = ticks * scale_[i] + mean_[i]
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{v:.0f}" for v in orig])

    for ax in axes[n_features:]:
        ax.axis("off")
    plt.tight_layout()
    _save(fig, "fig14_pdp_ice_all_features")


def plot_fig15_clustered_shap(explainer, X_data, binder_labels, scaler=None):
    """
    Clustered SHAP dependence plots, grouping samples by dominant binder
    system (GGBS-only, FA-GGBS hybrid, FA-only), per Sec. 3.3. If `scaler`
    is given, the x-axis of each panel is shown in original physical units.

    Saves ONE standalone PDF per feature under outputs/figures/fig15/,
    named per config.FIG15_FILENAMES (e.g. "SHAP-Agg.pdf", "shap_vs_age.pdf").
    """
    shap_values = explainer(X_data).values
    groups = sorted(set(binder_labels))
    colors = {"GGBS": "#4c72b0", "FA-GGBS": "#55a868", "FA": "#dd8452"}

    X_plot = X_data
    if scaler is not None:
        X_plot = X_data * scaler.scale_ + scaler.mean_

    os.makedirs(cfg.SHAP_LOCAL_DIR, exist_ok=True)

    for i, feat in enumerate(cfg.FEATURE_COLS):
        fig, ax = plt.subplots(figsize=(5, 4))
        for g in groups:
            mask = np.array(binder_labels) == g
            ax.scatter(X_plot[mask, i], shap_values[mask, i], s=22, alpha=0.7,
                       color=colors.get(g, "gray"), label=g)
        ax.set_xlabel(feat)
        ax.set_ylabel("SHAP value (MPa)")
        ax.axhline(0, color="k", linewidth=0.5)
        ax.legend(fontsize=8, title="Binder system")
        ax.set_title(f"SHAP dependence \u2014 {feat}", fontsize=11)
        fig.tight_layout()

        fname = cfg.FIG15_FILENAMES.get(feat, f"SHAP-{feat}")
        path = os.path.join(cfg.SHAP_LOCAL_DIR, f"{fname}.pdf")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[SAVED FIGURE] {path}")


def plot_fig16_waterfall(explainer, X_samples, y_true, sample_labels, scaler=None):
    """
    Fig. 16: local SHAP waterfall plots for the two representative samples,
    combined into ONE figure with side-by-side "(a)"/"(b)" panels (matching
    the reference figure). If `scaler` is given, the feature values
    annotated on each bar are shown in original physical units (the SHAP
    values themselves are unaffected by this relabeling).
    """
    shap_vals = explainer(X_samples)
    n = len(X_samples)
    panel_letters = [chr(ord("a") + i) for i in range(n)]

    fig = plt.figure(figsize=(7 * n, 6))
    for i in range(n):
        y_pred_i = float(shap_vals.values[i].sum() + shap_vals.base_values[i])
        sv = shap_vals[i]
        if scaler is not None:
            sv.data = np.asarray(sv.data) * scaler.scale_ + scaler.mean_

        plt.subplot(1, n, i + 1)
        shap.plots.waterfall(sv, show=False)
        plt.title(f"({panel_letters[i]}) {sample_labels[i]}\n"
                  f"$\\hat{{y}}$={y_pred_i:.1f} MPa | $y_{{true}}$={y_true[i]:.1f} MPa", fontsize=10)

    plt.tight_layout()
    _save(fig, "fig16_waterfall")


def classify_binder_system(X_raw, feature_names, fa_thresh=50, ggbs_thresh=50):
    """Classify each mixture as GGBS-only, FA-GGBS hybrid, or FA-only based on
    the relative FA/GGBS content (Sec. 3.3, Fig. 15)."""
    fa_idx = feature_names.index("FA")
    ggbs_idx = feature_names.index("GGBS")
    fa = X_raw[:, fa_idx]
    ggbs = X_raw[:, ggbs_idx]
    labels = []
    for f, g in zip(fa, ggbs):
        if f < fa_thresh:
            labels.append("GGBS")
        elif g < ggbs_thresh:
            labels.append("FA")
        else:
            labels.append("FA-GGBS")
    return labels
