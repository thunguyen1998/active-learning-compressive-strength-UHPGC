"""
Four active learning query strategies.

Each strategy follows the same signature so that al_loop.py can call them
interchangeably:

    fn(model, X_pool, X_labeled, y_labeled, scaler, k, rng) -> list[int]

where the returned integers are *local indices* into X_pool (i.e. positions
0 … len(X_pool)-1, NOT the global pool index).

Why not use modAL?
------------------
modAL wraps scikit-learn estimators but adds overhead for batch query and
custom strategy definitions that are easier to express directly.
The strategies below are self-contained, unit-testable, and mirror the
mathematical formulations in the paper exactly.

Strategy overview
-----------------
| Strategy    | Selection criterion                        | Complexity (per iter) |
|-------------|--------------------------------------------|-----------------------|
| Uncertainty | Highest GPR posterior std (exploration)    | O(n_pool)             |
| Greedy X    | Max-min distance in feature space          | O(k · n_pool · n_lab) |
| Greedy Y    | Largest deviation from labeled output mean | O(k · n_pool)         |
| Random      | Uniform random                             | O(k)                  |
"""

import numpy as np


# ── Internal helpers ───────────────────────────────────────────────────────────

def _pairwise_sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Efficient squared Euclidean distances for all (a, b) pairs.

    Parameters
    ----------
    A : (m, d)
    B : (n, d)

    Returns
    -------
    D : (m, n)  where D[i, j] = ||A[i] - B[j]||²
    """
    AA = np.sum(A * A, axis=1)[:, None]   # (m, 1)
    BB = np.sum(B * B, axis=1)[None, :]   # (1, n)
    AB = A @ B.T                           # (m, n)
    return np.maximum(AA + BB - 2.0 * AB, 0.0)


# ── Strategies ─────────────────────────────────────────────────────────────────

def query_random(
    model,
    X_pool:    np.ndarray,
    X_labeled: np.ndarray,
    y_labeled: np.ndarray,
    scaler,
    k:         int,
    rng:       np.random.Generator,
) -> list[int]:
    """
    Uniform random selection — baseline strategy.

    Does not use the model; serves as a lower-bound reference.
    Complexity: O(k).
    """
    n = len(X_pool)
    if k >= n:
        return list(range(n))
    return list(rng.choice(n, size=k, replace=False))


def query_uncertainty(
    model,
    X_pool:    np.ndarray,
    X_labeled: np.ndarray,
    y_labeled: np.ndarray,
    scaler,
    k:         int,
    rng:       np.random.Generator,
) -> list[int]:
    """
    Select k points with the highest GPR posterior standard deviation.

    Rationale: high σ(x) indicates regions where the model is uncertain;
    labelling these points maximises information gain under the GPR prior.

    Complexity: O(n_pool)  (dominated by GPR posterior evaluation).
    """
    _, std = model.predict(X_pool, return_std=True)
    return list(np.argsort(std)[::-1][:k])


def query_greedy_x(
    model,
    X_pool:    np.ndarray,
    X_labeled: np.ndarray,
    y_labeled: np.ndarray,
    scaler,
    k:         int,
    rng:       np.random.Generator,
) -> list[int]:
    """
    Greedy max-min distance in feature space (diversity sampling).

    At each of k steps, pick the pool point farthest from the
    *current* labeled set (including previously selected points in
    this batch).  This encourages spatial coverage and reduces
    redundancy between queried points.

    Complexity: O(k · n_pool · n_labeled)  — quadratic in labeled set size;
    acceptable for small batch sizes (k ≤ 10) and pool sizes ≤ a few hundred.
    """
    selected  = []
    remaining = list(range(len(X_pool)))
    current   = X_labeled.copy()

    for _ in range(k):
        if not remaining:
            break
        d2     = _pairwise_sq_dists(X_pool[remaining], current)
        min_d2 = d2.min(axis=1)
        best_i = int(np.argmax(min_d2))
        best   = remaining[best_i]

        selected.append(best)
        remaining.pop(best_i)
        current = np.vstack([current, X_pool[best]])

    return selected


def query_greedy_y(
    model,
    X_pool:    np.ndarray,
    X_labeled: np.ndarray,
    y_labeled: np.ndarray,
    scaler,
    k:         int,
    rng:       np.random.Generator,
) -> list[int]:
    """
    Select k points whose predicted output deviates most from the labeled mean.

    Encourages exploration of under-represented compressive-strength regions.
    The running mean μ is updated after each pick so that successive
    selections target different output regions (avoid duplicating extreme
    values already chosen in this batch).

    Complexity: O(k · n_pool)  (prediction is O(n_pool); inner loop is O(n_pool)).
    """
    y_pred   = model.predict(X_pool)
    selected = []
    used     = np.zeros(len(X_pool), dtype=bool)

    # Initialise μ from labeled set; fall back to pool predictions if empty.
    mu = (
        float(np.mean(y_labeled))
        if len(y_labeled) > 0
        else float(np.mean(y_pred))
    )

    for step in range(k):
        dist       = np.abs(y_pred - mu)
        dist[used] = -np.inf
        j          = int(np.argmax(dist))
        selected.append(j)
        used[j] = True
        # Update running mean to include the just-selected prediction
        n_so_far = len(y_labeled) + step + 1
        mu = (mu * (n_so_far - 1) + y_pred[j]) / n_so_far

    return selected


# ── Registry ───────────────────────────────────────────────────────────────────

STRATEGY_FNS: dict = {
    "uncertainty": query_uncertainty,
    "greedy_x":    query_greedy_x,
    "greedy_y":    query_greedy_y,
    "random":      query_random,
}
