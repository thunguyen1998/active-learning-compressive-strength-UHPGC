"""
Unit tests for src/strategies.py

Run with:  python -m pytest tests/test_strategies.py -v

What is tested and WHY
----------------------
TestStrategyContract  (4 strategies × 5 assertions = 20 parametrised tests)
    Every strategy must satisfy the same interface contract:
    - Returns a Python list (not ndarray) of integers — al_loop.py indexes
      numpy arrays with these values; wrong type causes silent misindexing.
    - Returns exactly k indices — requesting batch_size=3 and getting 2
      would silently under-query the pool each iteration.
    - All indices are in [0, n_pool) — an out-of-range index crashes the loop
      with an unhelpful IndexError buried inside numpy.
    - No duplicate indices — querying the same sample twice in one batch
      wastes an AL iteration and inflates the apparent sample efficiency.
    - When k ≥ n_pool, all pool indices are returned (edge case that occurs
      in the last iteration when few samples remain).

TestUncertainty::test_selects_highest_std
    The Uncertainty strategy must select the point with maximum posterior
    standard deviation.  Without this test, a sort-direction bug
    (argsort ascending instead of descending) would make the strategy
    identical to a "low-uncertainty" strategy — the opposite of intended.

TestGreedyX::test_selects_far_point
    Greedy X must pick the point farthest from the labeled set.
    This test places one obvious outlier at distance >> all others and
    verifies it is selected.  A sign error in the distance computation
    (argmin instead of argmax) would fail this test immediately.

TestGreedyY::test_selects_extreme_prediction
    Greedy Y must pick the point whose predicted value deviates most
    from the labeled mean.  The test sets one prediction to 150 MPa
    while the labeled mean is 70 MPa and confirms that point is chosen.

TestRandom
    Two different seeds must produce different results (otherwise the
    strategy is not truly random).  The same seed must produce the same
    result (reproducibility requirement for the 20-seed experiment).
"""

import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.strategies import (
    query_random, query_uncertainty, query_greedy_x, query_greedy_y,
    STRATEGY_FNS,
)


# ── Mock GPR ──────────────────────────────────────────────────────────────────

class _MockGPR:
    """Minimal GPR-like object for testing strategies without scikit-learn."""

    def __init__(self, std_values=None, seed=0):
        self._std = std_values
        self._rng = np.random.default_rng(seed)

    def predict(self, X, return_std=False):
        n   = len(X)
        y   = self._rng.uniform(50, 100, size=n)
        if return_std:
            std = (
                self._std[:n] if self._std is not None
                else self._rng.uniform(0, 5, size=n)
            )
            return y, std
        return y


# ── Fixtures ──────────────────────────────────────────────────────────────────

N_POOL = 30
N_LAB  = 10
N_FEAT = 5
K      = 3


@pytest.fixture
def pool():
    return np.random.default_rng(0).uniform(0, 1, size=(N_POOL, N_FEAT))

@pytest.fixture
def labeled():
    return np.random.default_rng(1).uniform(0, 1, size=(N_LAB, N_FEAT))

@pytest.fixture
def y_labeled():
    return np.random.default_rng(2).uniform(50, 100, size=N_LAB)

@pytest.fixture
def rng():
    return np.random.default_rng(42)


# ── Shared contract tests (4 strategies × 5 assertions = 20 tests) ────────────

@pytest.mark.parametrize("fn_name", list(STRATEGY_FNS.keys()))
class TestStrategyContract:

    def test_returns_list_of_ints(self, fn_name, pool, labeled, y_labeled, rng):
        result = STRATEGY_FNS[fn_name](_MockGPR(), pool, labeled, y_labeled, None, K, rng)
        assert isinstance(result, list)
        assert all(isinstance(i, (int, np.integer)) for i in result)

    def test_returns_k_indices(self, fn_name, pool, labeled, y_labeled, rng):
        result = STRATEGY_FNS[fn_name](_MockGPR(), pool, labeled, y_labeled, None, K, rng)
        assert len(result) == K, f"{fn_name}: expected {K} indices, got {len(result)}"

    def test_indices_in_range(self, fn_name, pool, labeled, y_labeled, rng):
        result = STRATEGY_FNS[fn_name](_MockGPR(), pool, labeled, y_labeled, None, K, rng)
        assert all(0 <= i < N_POOL for i in result), (
            f"{fn_name}: index out of pool range [0, {N_POOL})"
        )

    def test_no_duplicate_indices(self, fn_name, pool, labeled, y_labeled, rng):
        result = STRATEGY_FNS[fn_name](_MockGPR(), pool, labeled, y_labeled, None, K, rng)
        assert len(result) == len(set(result)), (
            f"{fn_name}: duplicate indices returned: {result}"
        )

    def test_k_equals_pool_size(self, fn_name, labeled, y_labeled, rng):
        small_pool = np.random.default_rng(3).uniform(0, 1, size=(K, N_FEAT))
        result = STRATEGY_FNS[fn_name](_MockGPR(), small_pool, labeled, y_labeled, None, K, rng)
        assert len(result) == K


# ── Strategy-specific correctness tests ───────────────────────────────────────

class TestUncertainty:

    def test_selects_highest_std(self, pool, labeled, y_labeled, rng):
        std   = np.linspace(0, 1, N_POOL)   # index 29 → highest std
        model = _MockGPR(std_values=std)
        result = query_uncertainty(model, pool, labeled, y_labeled, None, 1, rng)
        assert result[0] == N_POOL - 1, (
            f"Expected index {N_POOL-1} (max std = {std[-1]:.2f}), got {result[0]}.\n"
            "A wrong sort direction would cause this failure."
        )


class TestGreedyX:

    def test_selects_far_point(self, labeled, y_labeled, rng):
        n_feat = labeled.shape[1]
        pool   = np.zeros((5, n_feat))
        pool[3] = 10.0      # obvious outlier — must be selected first
        result  = query_greedy_x(_MockGPR(), pool, labeled, y_labeled, None, 1, rng)
        assert result[0] == 3, (
            f"Expected index 3 (farthest from labeled set at distance ~10√{n_feat}), "
            f"got {result[0]}.\n"
            "An argmin/argmax confusion in _pairwise_sq_dists would cause this."
        )


class TestGreedyY:

    def test_selects_extreme_prediction(self, pool, labeled, rng):
        y_labeled_fixed = np.full(10, 70.0)   # mean = 70 MPa

        class _FakeModel:
            def predict(self, X, return_std=False):
                pred      = np.full(len(X), 70.0)
                pred[0]   = 150.0   # 80 MPa above mean — must be picked
                return pred

        result = query_greedy_y(
            _FakeModel(), pool, labeled, y_labeled_fixed, None, 1, rng
        )
        assert result[0] == 0, (
            f"Expected index 0 (deviation = 80 MPa from mean), got {result[0]}.\n"
            "A running-mean update bug would cause a different point to win."
        )


class TestRandom:

    def test_different_seeds_different_results(self, pool, labeled, y_labeled):
        r1 = query_random(_MockGPR(), pool, labeled, y_labeled, None, K,
                          np.random.default_rng(0))
        r2 = query_random(_MockGPR(), pool, labeled, y_labeled, None, K,
                          np.random.default_rng(99))
        assert r1 != r2, (
            "Seeds 0 and 99 produced the same random selection — "
            "the RNG is not being used correctly."
        )

    def test_same_seed_reproducible(self, pool, labeled, y_labeled):
        r1 = query_random(_MockGPR(), pool, labeled, y_labeled, None, K,
                          np.random.default_rng(7))
        r2 = query_random(_MockGPR(), pool, labeled, y_labeled, None, K,
                          np.random.default_rng(7))
        assert r1 == r2, (
            "The same seed produced different selections — reproducibility broken."
        )
