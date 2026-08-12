"""
Core active-learning engine.

Implements the two experimental configurations described in the manuscript:

  * "with_secondary" (Fig. 6/7/9/10/11/12, Table 3):
        Model initialized on the secondary training subset (70% of the
        secondary dataset) only. The full 30-sample experimental candidate
        pool is queried iteratively, 0 -> 30 samples.

  * "no_secondary" (Fig. 5):
        Baseline: no secondary data used. The model is initialized with
        5 randomly drawn experimental samples (seed labels), and the AL
        loop queries the remaining 25 pool samples, 5 -> 30 samples.

Both configurations share the same query strategies, GPR model, and
evaluation protocol (metrics computed on the secondary test set = "Test"
and the experimental validation set = "Validation").
"""
import numpy as np
from sklearn.metrics import (mean_squared_error, r2_score,
                              mean_absolute_error, mean_absolute_percentage_error)

from . import config as cfg
from .gpr_model import new_gpr
from .query_strategies import query_uncertainty, query_greedy_x, query_greedy_y, query_random
from .data_utils import get_seeded_splits


def compute_metrics(y_true, y_pred):
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE": float(mean_absolute_percentage_error(y_true, y_pred) * 100),
    }


def _select_query(strategy, model, X_train, y_train, X_avail, rng, batch_k):
    """Dispatch to the appropriate query strategy; returns local indices into X_avail."""
    if strategy == "uncertainty":
        return query_uncertainty(model, X_avail, batch_k)
    elif strategy == "greedy_x":
        return query_greedy_x(X_train, X_avail, batch_k)
    elif strategy == "greedy_y":
        y_pred_avail = model.predict(X_avail)
        return query_greedy_y(y_train, y_pred_avail, batch_k)
    elif strategy == "random":
        return query_random(rng, len(X_avail), batch_k)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def run_al_experiment(seed_idx, strategy, mode="with_secondary", batch_k=None,
                       n_iters=None, splits=None, record_selection=True):
    """
    Run one AL experiment for a given seed and strategy.

    Parameters
    ----------
    seed_idx : int             - index into BASE_SEED + seed_idx
    strategy : str             - one of config.STRATEGIES
    mode     : str             - "with_secondary" or "no_secondary"
    batch_k  : int             - query batch size (default: config.DEFAULT_BATCH_K)
    n_iters  : int              - number of AL iterations (default: full pool)
    splits   : dict or None    - precomputed splits from get_seeded_splits (reused
                                  across strategies/batches for the same seed)
    record_selection : bool    - whether to keep the full sequence of selected
                                  pool indices / models (needed for interpretation)

    Returns
    -------
    dict with 'iteration_metrics' (list of records), 'selected_indices',
    'final_model', and the data splits used.
    """
    batch_k = batch_k or cfg.DEFAULT_BATCH_K
    seed = cfg.BASE_SEED + seed_idx
    rng = np.random.default_rng(seed)

    if splits is None:
        splits = get_seeded_splits(seed_idx)

    X_sec_train = splits["X_sec_train"]
    y_sec_train = splits["y_sec_train"]
    X_sec_test = splits["X_sec_test"]
    y_sec_test = splits["y_sec_test"]
    X_pool_full = splits["X_pool"]
    y_pool_full = splits["y_pool"]
    X_val = splits["X_val"]
    y_val = splits["y_val"]

    pool_size = len(X_pool_full)

    if mode == "with_secondary":
        # Initialize on secondary training subset only; full experimental
        # pool remains available for querying.
        X_train = X_sec_train.copy()
        y_train = y_sec_train.copy()
        avail_mask = np.ones(pool_size, dtype=bool)
        default_iters = pool_size
    elif mode == "no_secondary":
        # Seed with 5 random experimental samples; remaining 25 form the pool.
        init_size = 5
        idx_all = np.arange(pool_size)
        idx_init = rng.choice(idx_all, size=init_size, replace=False)
        avail_mask = np.ones(pool_size, dtype=bool)
        avail_mask[idx_init] = False
        X_train = X_pool_full[idx_init].copy()
        y_train = y_pool_full[idx_init].copy()
        default_iters = pool_size - init_size
    else:
        raise ValueError(f"Unknown mode: {mode}")

    n_iters = n_iters if n_iters is not None else default_iters
    n_iters = min(n_iters, int(np.ceil(avail_mask.sum() / batch_k)))

    model = new_gpr(seed)
    model.fit(X_train, y_train)

    iteration_metrics = []
    selected_indices = []  # flat sequence of pool indices selected (batch-flattened)

    def _log(n_samples):
        preds_test = model.predict(X_sec_test)
        preds_val = model.predict(X_val)
        m_test = compute_metrics(y_sec_test, preds_test)
        m_val = compute_metrics(y_val, preds_val)
        iteration_metrics.append({"Mode": mode, "Strategy": strategy, "BatchK": batch_k,
                                   "Seed": seed_idx, "Samples": n_samples, "Split": "Test", **m_test})
        iteration_metrics.append({"Mode": mode, "Strategy": strategy, "BatchK": batch_k,
                                   "Seed": seed_idx, "Samples": n_samples, "Split": "Validation", **m_val})

    n_samples_used = len(X_train) if mode == "no_secondary" else 0
    _log(n_samples_used)

    for it in range(n_iters):
        avail_idx = np.where(avail_mask)[0]
        if avail_idx.size == 0:
            break
        X_avail = X_pool_full[avail_idx]

        local_idx = _select_query(strategy, model, X_train, y_train, X_avail, rng, batch_k)
        global_idx = avail_idx[local_idx]

        if record_selection:
            selected_indices.extend(global_idx.tolist())

        X_new, y_new = X_pool_full[global_idx], y_pool_full[global_idx]
        X_train = np.vstack([X_train, X_new])
        y_train = np.concatenate([y_train, y_new])
        avail_mask[global_idx] = False

        # Retrain from scratch on the full updated training set (Sec. 2.3:
        # "the GPR model was retrained using the entire updated dataset").
        model = new_gpr(seed)
        model.fit(X_train, y_train)

        n_samples_used = len(X_train) if mode == "no_secondary" else (n_samples_used + len(global_idx))
        _log(n_samples_used)

    return {
        "mode": mode,
        "strategy": strategy,
        "batch_k": batch_k,
        "seed_idx": seed_idx,
        "iteration_metrics": iteration_metrics,
        "selected_indices": selected_indices,
        "final_model": model,
        "X_train": X_train,
        "y_train": y_train,
        "X_pool": X_pool_full,
        "y_pool": y_pool_full,
        "X_val": X_val,
        "y_val": y_val,
        "X_sec_train": X_sec_train,
        "y_sec_train": y_sec_train,
        "X_sec_test": X_sec_test,
        "y_sec_test": y_sec_test,
    }
