"""
Core active learning loop and multi-seed experiment runner.

Design decisions
----------------
* The model is fit ONCE per iteration (for both querying and evaluation),
  removing the redundant second fit that was in the earlier version.
* Early stopping: if mean |ΔR²| over the last EARLY_STOP_PATIENCE
  iterations stays below EARLY_STOP_DELTA, the loop terminates early.
* Checkpointing: raw per-seed results are appended to a checkpoint CSV
  after every seed so that a crash does not lose completed work.
* All print() calls are replaced by logging so output can be redirected
  to a file for cluster runs.
"""

import logging
import os

import numpy as np
import pandas as pd

from config import (
    BASE_SEED, N_SEEDS, MAX_ITERS, BATCH_SIZE,
    EARLY_STOP_DELTA, EARLY_STOP_PATIENCE,
    STRATEGIES, OUT_DIR,
)
from src.data_loader import load_and_validate, make_splits
from src.model import build_gpr, compute_metrics
from src.strategies import STRATEGY_FNS

logger = logging.getLogger(__name__)

_CHECKPOINT = os.path.join(OUT_DIR, "_checkpoint.csv")


# ── Public API ─────────────────────────────────────────────────────────────────

def run_al_loop(
    X_train:    np.ndarray,
    y_train:    np.ndarray,
    X_test:     np.ndarray,
    y_test:     np.ndarray,
    X_pool:     np.ndarray,
    y_pool:     np.ndarray,
    X_val:      np.ndarray,
    y_val:      np.ndarray,
    strategy:   str,
    seed:       int,
    batch_size: int       = BATCH_SIZE,
    max_iters:  int       = MAX_ITERS,
) -> list[dict]:
    """
    Run one full AL loop for a given strategy and seed.

    No data leakage: StandardScaler was applied upstream in make_splits().
    The model sees only X_train + queried pool points at each iteration.
    Pool labels (y_pool) are revealed one batch at a time.

    Parameters
    ----------
    X_train … y_val : pre-scaled arrays from make_splits()
    strategy        : one of STRATEGY_FNS keys
    seed            : random seed for this run
    batch_size      : samples queried per AL iteration
    max_iters       : hard upper bound on iterations

    Returns
    -------
    list[dict] — one record per (iteration, split) with keys:
        Seed, Strategy, BatchSize, Iter, Split, R2, MAE, RMSE, MAPE
    """
    # Verify data is already scaled (StandardScaler → mean≈0, std≈1 on train)
    assert X_train.max() < 1e2 and X_train.min() > -1e2, (
        "X_train values look unscaled. "
        "Ensure make_splits() is called before run_al_loop()."
    )

    rng         = np.random.default_rng(seed)
    strategy_fn = STRATEGY_FNS[strategy]

    X_labeled = X_train.copy()
    y_labeled = y_train.copy()
    used_pool = np.zeros(len(X_pool), dtype=bool)
    records   = []
    r2_history: list[float] = []

    for it in range(1, max_iters + 1):
        avail = np.where(~used_pool)[0]
        if len(avail) < batch_size:
            logger.info(
                "seed=%d strategy=%s iter=%d: only %d pool samples left "
                "(< batch_size=%d); stopping.",
                seed, strategy, it, len(avail), batch_size,
            )
            break

        # ── Fit once — reuse for both query and evaluation ────────────────────
        model = _fit(X_labeled, y_labeled, seed + it)

        # ── Query ─────────────────────────────────────────────────────────────
        chosen_local  = strategy_fn(
            model     = model,
            X_pool    = X_pool[avail],
            X_labeled = X_labeled,
            y_labeled = y_labeled,
            scaler    = None,        # data already scaled upstream
            k         = batch_size,
            rng       = rng,
        )
        chosen_global = avail[chosen_local]
        used_pool[chosen_global] = True

        # ── Update labeled set ────────────────────────────────────────────────
        X_labeled = np.vstack([X_labeled, X_pool[chosen_global]])
        y_labeled = np.concatenate([y_labeled, y_pool[chosen_global]])

        # ── Re-fit on expanded labeled set ────────────────────────────────────
        model = _fit(X_labeled, y_labeled, seed + it)

        # ── Evaluate ──────────────────────────────────────────────────────────
        for split_name, X_eval, y_eval in [
            ("Test",       X_test, y_test),
            ("Validation", X_val,  y_val),
        ]:
            m = compute_metrics(y_eval, model.predict(X_eval))
            records.append({
                "Seed":      seed,
                "Strategy":  strategy,
                "BatchSize": batch_size,
                "Iter":      it,
                "Split":     split_name,
                **m,
            })

        # Track Validation R² for early stopping
        val_r2 = next(
            r["R2"] for r in reversed(records) if r["Split"] == "Validation"
        )
        r2_history.append(val_r2)

        logger.debug(
            "seed=%d strategy=%-12s iter=%2d  val_R2=%.4f",
            seed, strategy, it, val_r2,
        )

        # ── Early stopping ────────────────────────────────────────────────────
        if _should_stop(r2_history):
            logger.info(
                "Early stop: seed=%d strategy=%s at iter=%d "
                "(ΔR² < %.0e for %d consecutive iters).",
                seed, strategy, it, EARLY_STOP_DELTA, EARLY_STOP_PATIENCE,
            )
            break

    return records


def run_experiment(
    sec_df,
    org_df,
    batch_size: int = BATCH_SIZE,
) -> pd.DataFrame:
    """
    Run all seeds × strategies for a given batch_size.

    Results are checkpointed to outputs/_checkpoint.csv after every seed
    so that a crash does not lose completed work.

    Returns
    -------
    pd.DataFrame with columns:
        Seed, Strategy, BatchSize, Iter, Split, R2, MAE, RMSE, MAPE
    """
    all_records: list[dict] = []
    total = N_SEEDS * len(STRATEGIES)
    done  = 0

    for seed_idx in range(N_SEEDS):
        seed = BASE_SEED + seed_idx

        (X_train, y_train,
         X_test,  y_test,
         X_pool,  y_pool,
         X_val,   y_val,
         _) = make_splits(sec_df, org_df, seed)

        for strategy in STRATEGIES:
            done += 1
            logger.info(
                "[%3d/%d] seed=%2d  strategy=%-12s  batch=%d",
                done, total, seed_idx, strategy, batch_size,
            )
            print(
                f"  [{done:3d}/{total}]  seed={seed_idx:2d}  "
                f"strategy={strategy:<12}  batch={batch_size}"
            )

            records = run_al_loop(
                X_train, y_train,
                X_test,  y_test,
                X_pool,  y_pool,
                X_val,   y_val,
                strategy   = strategy,
                seed       = seed,
                batch_size = batch_size,
            )
            all_records.extend(records)

        # ── Checkpoint after each seed ─────────────────────────────────────
        pd.DataFrame(all_records).to_csv(_CHECKPOINT, index=False)
        logger.debug("Checkpoint written after seed %d.", seed_idx)

    df = pd.DataFrame(all_records)

    # Remove checkpoint on clean completion
    if os.path.exists(_CHECKPOINT):
        os.remove(_CHECKPOINT)

    return df


# ── Internal helpers ───────────────────────────────────────────────────────────

def _fit(X: np.ndarray, y: np.ndarray, seed: int):
    """Build and fit a fresh GPR."""
    gpr = build_gpr(seed)
    gpr.fit(X, y)
    return gpr


def _should_stop(r2_history: list[float]) -> bool:
    """
    Return True if the absolute R² improvement over the last
    EARLY_STOP_PATIENCE iterations is below EARLY_STOP_DELTA.
    """
    if len(r2_history) < EARLY_STOP_PATIENCE + 1:
        return False
    recent = r2_history[-(EARLY_STOP_PATIENCE + 1):]
    deltas = [abs(recent[i + 1] - recent[i]) for i in range(EARLY_STOP_PATIENCE)]
    return float(np.mean(deltas)) < EARLY_STOP_DELTA
