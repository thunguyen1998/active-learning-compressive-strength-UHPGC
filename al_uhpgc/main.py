"""
Active Learning Benchmark — entry point.

Reproduces all results and figures from:
    "An Active Learning Framework for Modeling Compressive Strength of
     Concrete: A case study on Ultra-high Performance Geopolymer"

Run
---
    python main.py

Pipeline phases
---------------
0   EDA: descriptive statistics + data distribution figure
0b  Kernel selection: 5-fold CV across 5 GPR kernels
1   Main experiment: 20 seeds × 4 strategies × batch=1
2   Wilcoxon signed-rank tests at iter=5 (after 5 queried samples)
3   Batch-size sweep: batch ∈ {1,2,3,5,10} for Uncertainty & Greedy Y
4   Figures: learning curves (Image 1), batch comparison (Image 2),
            PCA/t-SNE, SHAP ×4, PDP+ICE
"""

import logging
import os
import time

import numpy as np
import pandas as pd

# ── Check Origin data exists before doing anything ────────────────────────────
from config import (
    OUT_DIR, N_SEEDS, BASE_SEED, BATCH_SIZE, BATCH_SIZES,
    STRATEGIES, FEATURES, check_origin_data,
)
check_origin_data()

from src.data_loader import load_and_validate, describe_datasets, make_splits
from src.model import build_gpr, compare_kernels, save_model
from src.al_loop import run_experiment, run_al_loop
from src.aggregation import summarise, wilcoxon_tests
from src.plotting import (
    plot_learning_curves, plot_batch_comparison,
    plot_pca_tsne, plot_shap, plot_pdp,
)


# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(OUT_DIR, "run.log"), mode="w"),
    ],
)
logger = logging.getLogger(__name__)


def main() -> None:
    t0 = time.time()
    _header("Active Learning Benchmark — UHPGC Compressive Strength")

    # ── 0. EDA ────────────────────────────────────────────────────────────────
    sec_df, org_df = load_and_validate()

    print("\n[Phase 0] Exploratory Data Analysis")
    describe_datasets(sec_df, org_df)   # → eda_statistics.xlsx + eda_distribution.pdf

    # ── 0b. Kernel selection ──────────────────────────────────────────────────
    print("\n[Phase 0b] Kernel selection via 5-fold CV")
    X_tr0, y_tr0, *_ = make_splits(sec_df, org_df, seed=BASE_SEED)
    compare_kernels(X_tr0, y_tr0, seed=BASE_SEED)   # → kernel_comparison.xlsx

    # ── 1. Main experiment (batch=1, 20 seeds × 4 strategies) ────────────────
    print(
        f"\n[Phase 1] Main experiment "
        f"({N_SEEDS} seeds × {len(STRATEGIES)} strategies × batch=1)"
    )
    df_main = run_experiment(sec_df, org_df, batch_size=BATCH_SIZE)
    df_main.to_excel(os.path.join(OUT_DIR, "results_main.xlsx"), index=False)

    summary_main = summarise(df_main)
    summary_main.to_excel(os.path.join(OUT_DIR, "summary_main.xlsx"), index=False)

    # ── 2. Wilcoxon at iter=5 ────────────────────────────────────────────────
    print("\n[Phase 2] Wilcoxon signed-rank tests (at iter=5, Validation set)")
    wdf = wilcoxon_tests(
        df_main, split="Validation", batch_size=BATCH_SIZE, at_iter=5
    )
    wdf.to_excel(os.path.join(OUT_DIR, "wilcoxon_at_iter5.xlsx"), index=False)
    print("\n" + wdf.to_string(index=False))

    # ── 3. Batch-size sweep (Uncertainty + Greedy Y) ─────────────────────────
    print(f"\n[Phase 3] Batch-size sweep  {BATCH_SIZES}")
    frames = [df_main]
    for bs in BATCH_SIZES:
        if bs == BATCH_SIZE:
            continue
        print(f"  batch_size = {bs}")
        df_bs = run_experiment(sec_df, org_df, batch_size=bs)
        frames.append(df_bs)

    df_all      = pd.concat(frames, ignore_index=True)
    summary_all = summarise(df_all)
    df_all.to_excel(os.path.join(OUT_DIR, "results_all_batches.xlsx"), index=False)

    # ── 4. Figures ────────────────────────────────────────────────────────────
    print("\n[Phase 4] Plotting")

    # 4a. Learning curves — Validation set (Image 1)
    plot_learning_curves(summary_main, batch_size=BATCH_SIZE, split="Validation")
    # Also save Test set version
    plot_learning_curves(summary_main, batch_size=BATCH_SIZE, split="Test")

    # 4b. Batch comparison — Uncertainty & Greedy Y, 2×2 grid (Image 2)
    plot_batch_comparison(summary_all, split="Validation")

    # 4c. PCA & t-SNE
    queried_indices = _collect_queried_indices(sec_df, org_df, seed_idx=0)
    (_, _, _, _, X_pool_sc, _, _, _, scaler0) = make_splits(
        sec_df, org_df, seed=BASE_SEED
    )
    X_pool_orig = scaler0.inverse_transform(X_pool_sc)
    plot_pca_tsne(X_pool_orig, queried_indices)

    # 4d. Final model (Uncertainty, seed 0, train+pool)
    (X_train, y_train, _, _,
     X_pool, y_pool, _, _, scaler) = make_splits(sec_df, org_df, seed=BASE_SEED)
    final_model = _train_final_model(X_train, y_train, X_pool, y_pool)
    save_model(final_model, os.path.join(OUT_DIR, "gpr_uncertainty_final_model.pkl"))

    # 4e. SHAP
    plot_shap(final_model, X_train, scaler=scaler, feature_names=FEATURES)

    # 4f. PDP + ICE
    plot_pdp(final_model, X_train, scaler=scaler, feature_names=FEATURES)

    # ── Done ──────────────────────────────────────────────────────────────────
    elapsed = (time.time() - t0) / 60
    _header(f"All outputs saved to: {OUT_DIR}/   [{elapsed:.1f} min]")


# ── helpers ────────────────────────────────────────────────────────────────────

def _header(msg: str) -> None:
    bar = "=" * 65
    logger.info(bar)
    logger.info(" " + msg)
    logger.info(bar)
    print(f"\n{bar}\n {msg}\n{bar}")


def _collect_queried_indices(sec_df, org_df, seed_idx: int = 0) -> dict:
    """Re-run seed 0 and record query order for PCA/t-SNE (first 5 iters)."""
    from src.strategies import STRATEGY_FNS

    seed = BASE_SEED + seed_idx
    (X_train, y_train, _, _,
     X_pool, y_pool, _, _, _) = make_splits(sec_df, org_df, seed)

    result = {}
    for strategy in STRATEGIES:
        rng   = np.random.default_rng(seed)
        fn    = STRATEGY_FNS[strategy]
        X_lab = X_train.copy()
        y_lab = y_train.copy()
        used  = np.zeros(len(X_pool), dtype=bool)
        order = []

        for it in range(1, 6):
            avail = np.where(~used)[0]
            if not len(avail):
                break
            m = build_gpr(seed + it)
            m.fit(X_lab, y_lab)
            local = fn(m, X_pool[avail], X_lab, y_lab, None, 1, rng)
            g     = avail[local[0]]
            order.append(int(g))
            used[g] = True
            X_lab = np.vstack([X_lab, X_pool[g:g+1]])
            y_lab = np.concatenate([y_lab, y_pool[g:g+1]])

        result[strategy] = order
    return result


def _train_final_model(X_train, y_train, X_pool, y_pool):
    """Train Uncertainty model on full labeled set (train + all pool)."""
    X_all = np.vstack([X_train, X_pool])
    y_all = np.concatenate([y_train, y_pool])
    m = build_gpr(BASE_SEED)
    m.fit(X_all, y_all)
    return m


if __name__ == "__main__":
    main()
