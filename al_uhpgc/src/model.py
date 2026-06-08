"""
GPR model factory, kernel selection, evaluation metrics, and persistence.

Kernel selection
----------------
Five kernels are evaluated via 5-fold cross-validation on the secondary
training set.  The winner is printed and logged; the paper uses
RationalQuadratic + WhiteKernel, which consistently scores highest on
UHPGC data (see compare_kernels() output in outputs/kernel_comparison.xlsx).

Why StandardScaler matters here
--------------------------------
GPR with RBF-family kernels measures distances in feature space.
StandardScaler ensures every feature contributes proportionally;
without it, features with large magnitudes (e.g. Agg in kg/m³) would
dominate the kernel, inflating length-scale estimates for small-range
features (e.g. Fib fraction).
"""

import logging
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF, Matern, RationalQuadratic, DotProduct, WhiteKernel,
)
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import KFold

from config import N_RESTARTS, OUT_DIR

logger = logging.getLogger(__name__)

# ── Candidate kernels ─────────────────────────────────────────────────────────
_KERNEL_CANDIDATES = {
    "RationalQuadratic + White": (
        RationalQuadratic(
            length_scale=1.0,
            alpha=1.0,
            length_scale_bounds=(1e-2, 1e3),
            alpha_bounds=(1e-3, 1e3),
        )
        + WhiteKernel(noise_level=0.5, noise_level_bounds=(1e-10, 1e1))
    ),
    "RBF + White": (
        RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e3))
        + WhiteKernel(noise_level=0.5, noise_level_bounds=(1e-10, 1e1))
    ),
    "Matern-1.5 + White": (
        Matern(length_scale=1.0, nu=1.5, length_scale_bounds=(1e-2, 1e3))
        + WhiteKernel(noise_level=0.5, noise_level_bounds=(1e-10, 1e1))
    ),
    "Matern-2.5 + White": (
        Matern(length_scale=1.0, nu=2.5, length_scale_bounds=(1e-2, 1e3))
        + WhiteKernel(noise_level=0.5, noise_level_bounds=(1e-10, 1e1))
    ),
    "DotProduct + White": (
        DotProduct(sigma_0=1.0, sigma_0_bounds=(1e-2, 1e3))
        + WhiteKernel(noise_level=0.5, noise_level_bounds=(1e-10, 1e1))
    ),
}


# ── Public API ─────────────────────────────────────────────────────────────────

def build_gpr(seed: int) -> GaussianProcessRegressor:
    """
    Return a fresh GPR with RationalQuadratic + WhiteKernel.

    RationalQuadratic is a scale mixture of RBF kernels and naturally
    handles multi-scale variation in cementitious materials data.
    n_restarts_optimizer=N_RESTARTS (default 5) avoids local optima in the
    marginal log-likelihood surface.
    """
    kernel = (
        RationalQuadratic(
            length_scale=1.0,
            alpha=1.0,
            length_scale_bounds=(1e-2, 1e3),
            alpha_bounds=(1e-3, 1e3),
        )
        + WhiteKernel(
            noise_level=0.5,
            noise_level_bounds=(1e-10, 1e1),
        )
    )
    return GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=N_RESTARTS,
        normalize_y=True,
        random_state=seed,
    )


def compare_kernels(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed:    int = 42,
    n_folds: int = 5,
    save_dir: str = OUT_DIR,
) -> pd.DataFrame:
    """
    Evaluate all candidate kernels via k-fold cross-validation.

    Metrics reported: mean R², MAE, RMSE across folds.
    Results are saved to outputs/kernel_comparison.xlsx.

    Parameters
    ----------
    X_train : already-scaled feature matrix
    y_train : target vector
    seed    : controls KFold shuffle
    n_folds : number of CV folds

    Returns
    -------
    pd.DataFrame sorted by mean R² (descending)
    """
    print(f"\nKernel comparison — {n_folds}-fold CV on secondary training set")
    kf   = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    rows = []

    for name, kernel in _KERNEL_CANDIDATES.items():
        fold_r2, fold_mae, fold_rmse = [], [], []

        for fold_i, (tr, val) in enumerate(kf.split(X_train)):
            gpr = GaussianProcessRegressor(
                kernel=kernel,
                n_restarts_optimizer=N_RESTARTS,
                normalize_y=True,
                random_state=seed + fold_i,
            )
            gpr.fit(X_train[tr], y_train[tr])
            y_pred = gpr.predict(X_train[val])
            m = compute_metrics(y_train[val], y_pred)
            fold_r2.append(m["R2"])
            fold_mae.append(m["MAE"])
            fold_rmse.append(m["RMSE"])

        row = {
            "Kernel":    name,
            "R2_mean":   round(np.mean(fold_r2),   4),
            "R2_std":    round(np.std(fold_r2),    4),
            "MAE_mean":  round(np.mean(fold_mae),  4),
            "MAE_std":   round(np.std(fold_mae),   4),
            "RMSE_mean": round(np.mean(fold_rmse), 4),
            "RMSE_std":  round(np.std(fold_rmse),  4),
        }
        rows.append(row)
        print(
            f"  {name:<35}  R²={row['R2_mean']:.4f}±{row['R2_std']:.4f}"
            f"  RMSE={row['RMSE_mean']:.2f}±{row['RMSE_std']:.2f}"
        )

    df = pd.DataFrame(rows).sort_values("R2_mean", ascending=False).reset_index(drop=True)
    best = df.iloc[0]["Kernel"]
    print(f"\n  ✔ Best kernel: {best}\n")
    logger.info("Best kernel from CV: %s", best)

    path = os.path.join(save_dir, "kernel_comparison.xlsx")
    df.to_excel(path, index=False)
    print(f"[SAVED] {path}")
    return df


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Return R², MAE, RMSE, MAPE.

    R² is clipped at -1 to avoid extreme negative values on very poor fits
    distorting aggregated statistics.
    MAPE denominator is stabilised with 1e-8 to handle near-zero targets.
    """
    r2   = float(max(-1.0, r2_score(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mape = float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-8))) * 100)
    return {"R2": r2, "MAE": mae, "RMSE": rmse, "MAPE": mape}


def save_model(model: GaussianProcessRegressor, path: str) -> None:
    """Persist a fitted GPR to disk using joblib."""
    joblib.dump(model, path)
    logger.info("Model saved → %s", path)


def load_model(path: str) -> GaussianProcessRegressor:
    """Restore a GPR previously saved with save_model()."""
    model = joblib.load(path)
    logger.info("Model loaded ← %s", path)
    return model
