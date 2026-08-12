#!/usr/bin/env python3
"""
run_all.py
==========
Reproduces every data-driven Figure and Table of:

  Nguyen, H.A.T. et al., "An Active Learning Framework for Modeling
  Compressive Strength of Concrete: A case study on Ultra-high Performance
  Geopolymer", Construction and Building Materials (2026).

Usage
-----
    python run_all.py                 # full reproduction (20 seeds, manuscript settings)
    python run_all.py --quick         # fast smoke-test (3 seeds, 1 optimizer restart)
    python run_all.py --seeds 10      # custom seed count

Outputs:
  - ./outputs/figures/*.png        all figures (Fig. 4-14, 16), PNG only
  - ./outputs/figures/fig15/*.pdf  one per-feature clustered-SHAP plot (Fig. 15)
  - ./outputs/tables/*.xlsx        Table 1, 2, 4, 5 only

NOTE on scope:
  - Figures 1-3, 17-19 in the manuscript are conceptual diagrams / software
    screenshots (research workflow, AL principle, GUI mock-ups) and are not
    derived from data, so they are not regenerated here.
  - Table 3 (performance at initialization) and Table 6 (time/carbon/waste)
    are not exported as separate tables: Table 3's values are the t=0 point
    already visible in Figure 6/7, and Table 6 is a simple derived summary
    not part of the core reproducible pipeline. Only Tables 1, 2, 4, and 5
    are exported.
"""
import argparse
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from src import config as cfg
from src.data_utils import load_secondary, load_experimental, get_seeded_splits, get_feature_names
from src.al_engine import run_al_experiment
from src import plotting as plot
from src import stats_utils
from src import interpretation as interp


def parse_args():
    p = argparse.ArgumentParser(description="Reproduce the UHPG AL framework manuscript results.")
    p.add_argument("--seeds", type=int, default=None, help="Number of random seeds (default: manuscript's 20)")
    p.add_argument("--restarts", type=int, default=None, help="GPR optimizer restarts (default: manuscript's 5)")
    p.add_argument("--quick", action="store_true", help="Fast smoke test: 3 seeds, 1 restart")
    return p.parse_args()


def section(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def main():
    args = parse_args()
    if args.quick:
        cfg.N_SEEDS = 3
        cfg.N_RESTARTS_OPTIMIZER = 1
    if args.seeds:
        cfg.N_SEEDS = args.seeds
    if args.restarts:
        cfg.N_RESTARTS_OPTIMIZER = args.restarts

    t0 = time.time()
    feature_names = get_feature_names()

    # ======================================================================
    # 1. DATA COLLECTION AND PREPARATION  (Sec. 3.1, Table 1-2, Fig. 4)
    # ======================================================================
    section("1. Data description (Table 1, Table 2, Figure 4)")
    X_sec, y_sec = load_secondary()
    X_org, y_org = load_experimental()

    t1 = plot.descriptive_stats_table(X_sec, y_sec, feature_names)
    t1.to_excel(f"{cfg.TAB_DIR}/table1_secondary_dataset_stats.xlsx", index=False)
    print(f"[SAVED TABLE] table1_secondary_dataset_stats.xlsx")

    t2 = plot.descriptive_stats_table(X_org, y_org, feature_names)
    t2.to_excel(f"{cfg.TAB_DIR}/table2_experimental_dataset_stats.xlsx", index=False)
    print(f"[SAVED TABLE] table2_experimental_dataset_stats.xlsx")

    plot.plot_fig4_distributions(X_sec, y_sec, X_org, y_org, feature_names)

    # Pre-compute per-seed data splits once; reused across all experiments below.
    seed_splits = {s: get_seeded_splits(s) for s in range(cfg.N_SEEDS)}

    # ======================================================================
    # 2. MODEL DEVELOPMENT
    # ======================================================================
    # --- 2a. Baseline WITHOUT secondary data (Fig. 5) -----------------------
    section("2a. Baseline without secondary dataset (Figure 5)")
    records_nosec = []
    for strategy in cfg.STRATEGIES:
        for s in range(cfg.N_SEEDS):
            res = run_al_experiment(s, strategy, mode="no_secondary",
                                     splits=seed_splits[s], record_selection=False)
            records_nosec.extend(res["iteration_metrics"])
        print(f"  [done] no_secondary / {strategy}")
    df_nosec = pd.DataFrame(records_nosec)
    plot.plot_learning_curve(df_nosec, "Validation", "no_secondary",
                              "fig05_learning_curve_no_secondary",
                              "Learning curve on validation set of models WITHOUT secondary dataset")

    # --- 2b. WITH secondary data: Fig. 6/7/8/9/10, Table 4 -----------------
    section("2b. Query strategies with secondary dataset (Figures 6-10, Table 4)")
    records_sec = []
    case_results = {}  # for Fig. 9/10 and interpretation
    for strategy in cfg.STRATEGIES:
        for s in range(cfg.N_SEEDS):
            res = run_al_experiment(s, strategy, mode="with_secondary",
                                     splits=seed_splits[s], record_selection=True)
            records_sec.extend(res["iteration_metrics"])
            if s == cfg.CASE_SEED_IDX:
                case_results[strategy] = res
        print(f"  [done] with_secondary / {strategy}")
    df_sec = pd.DataFrame(records_sec)

    plot.plot_learning_curve(df_sec, "Validation", "with_secondary",
                              "fig06_learning_curve_with_secondary",
                              "Learning curve on validation set of models WITH secondary dataset")
    plot.plot_fig7_bar_comparison(df_sec)

    table4 = stats_utils.build_table4_effect_sizes(df_sec, n_query=5)
    table4.to_excel(f"{cfg.TAB_DIR}/table4_wilcoxon_effect_sizes.xlsx", index=False)
    print("[SAVED TABLE] table4_wilcoxon_effect_sizes.xlsx")
    plot.plot_fig8_effect_sizes(table4)

    plot.plot_fig9_pca_tsne(case_results, n_show=5)
    plot.plot_fig10_selection_behavior(case_results, n_show=5)

    # --- 2c. Reliability of the uncertainty acquisition (Table 5) ---------
    section("2c. Reliability of uncertainty-guided acquisition (Table 5)")
    table5 = stats_utils.build_table5_reliability(seed_splits, n_iters=5)
    table5.to_excel(f"{cfg.TAB_DIR}/table5_uncertainty_reliability.xlsx", index=False)
    print("[SAVED TABLE] table5_uncertainty_reliability.xlsx")
    print(table5)

    # --- 2d. Query batch size effects (Fig. 11-12) -------------------------
    section("2d. Query batch size effects (Figures 11-12)")
    records_batch = []
    for strategy in cfg.BATCH_SENSITIVE_STRATEGIES:
        for k in cfg.BATCH_SIZES:
            for s in range(cfg.N_SEEDS):
                res = run_al_experiment(s, strategy, mode="with_secondary", batch_k=k,
                                         splits=seed_splits[s], record_selection=False)
                records_batch.extend(res["iteration_metrics"])
            print(f"  [done] batch / {strategy} / k={k}")
    df_batch = pd.DataFrame(records_batch)

    plot.plot_batch_size_comparison(df_batch, "uncertainty", "fig11_batch_size_uncertainty",
                                     "Batch size comparison of Uncertainty strategy")
    plot.plot_batch_size_comparison(df_batch, "greedy_y", "fig12_batch_size_greedy_y",
                                     "Batch size comparison of Greedy Y strategy")

    # ======================================================================
    # 3. MODEL INTERPRETATION  (Fig. 13-16)
    # ======================================================================
    section("3. Model interpretation: SHAP / PDP+ICE (Figures 13-16)")
    case = case_results[cfg.CASE_STRATEGY]
    model = case["final_model"]
    X_bg = case["X_sec_train"]
    X_val = case["X_val"]
    scaler = seed_splits[cfg.CASE_SEED_IDX]["scaler"]

    explainer, _ = interp.plot_fig13_shap_summary(model, X_bg, X_val, seed=cfg.CASE_SEED_IDX, scaler=scaler)

    X_pdp_data = np.vstack([case["X_sec_train"], case["X_pool"][case["selected_indices"]]])
    interp.plot_fig14_pdp_ice(model, X_pdp_data, scaler=scaler)

    # Fig. 15: clustered SHAP by binder system (thresholds computed on the
    # relative, scaled ordering of FA/GGBS content -- unaffected by scaling).
    # Saved as one PDF per feature under outputs/figures/fig15/.
    binder_labels = interp.classify_binder_system(X_pdp_data, feature_names,
                                                     fa_thresh=np.percentile(X_pdp_data[:, feature_names.index("FA")], 40),
                                                     ggbs_thresh=np.percentile(X_pdp_data[:, feature_names.index("GGBS")], 40))
    interp.plot_fig15_clustered_shap(explainer, X_pdp_data, binder_labels, scaler=scaler)

    # Fig. 16: waterfall for two representative validation samples (high vs low CS)
    y_val_case = case["y_val"]
    order = np.argsort(y_val_case)
    low_idx, high_idx = order[0], order[-1]
    sel = [high_idx, low_idx]
    interp.plot_fig16_waterfall(explainer, X_val[sel], y_val_case[sel],
                                  sample_labels=["Sample 1 (high CS)", "Sample 2 (low CS)"], scaler=scaler)

    elapsed = time.time() - t0
    section(f"DONE in {elapsed/60:.1f} min. All figures/tables saved under ./outputs/")


if __name__ == "__main__":
    main()
