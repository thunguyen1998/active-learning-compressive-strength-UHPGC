"""
Unit tests for src/al_loop.py

Run with:  python -m pytest tests/test_al_loop.py -v

What is tested and WHY
----------------------
test_returns_records_for_all_strategies
    Every strategy must produce at least one record.  An empty list would
    mean the AL loop terminated immediately (e.g. pool exhausted before
    the first iteration) — a bug that would produce an empty results file.

test_record_keys
    The output DataFrame is created from these dicts; if a key is missing
    (e.g. "MAPE" was accidentally omitted), the downstream Excel export
    and Wilcoxon test would silently skip that metric.

test_splits_covered
    Both "Test" and "Validation" splits must appear in every run.
    The paper reports results on both; a missing split means half the
    results table is missing.

test_iter_increases
    Iteration numbers must form a contiguous sequence starting at 1.
    Gaps would indicate pool exhaustion or early stopping triggered too
    aggressively, making learning curves discontinuous.

test_metrics_are_finite
    NaN or ±inf in any metric would silently corrupt mean/std aggregation
    across 20 seeds.  This test catches the case where GPR fit diverges
    (can happen with very small training sets on synthetic data).

test_batch_size_respected
    With a pool of 15 samples and batch_size=2, the loop can run at most
    ceil(15/2)=8 iterations.  If more were run, the code would be indexing
    beyond the pool — an out-of-bounds error waiting to happen.

test_seed_reproducibility
    The 20-seed experiment's statistical validity depends on each seed
    producing the same sequence of queries.  If two runs with the same
    seed diverge, the variance estimates across seeds are meaningless.

TestShouldStop
    Early stopping is a critical addition requested by reviewers.
    - test_not_enough_history: must not trigger with fewer iterations
      than EARLY_STOP_PATIENCE (avoids stopping before the model can learn).
    - test_converged: must trigger when R² is flat (avoids wasting
      compute on a converged model).
    - test_still_improving: must NOT trigger when R² is still rising
      (avoids cutting off a model that is still learning).
"""

import numpy as np
import pandas as pd
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.al_loop import run_al_loop, _should_stop


# ── Synthetic scaled data ──────────────────────────────────────────────────────
# Data is already StandardScaler-transformed (mean≈0, std≈1 on X_train).

def _make_scaled_data(seed=0):
    rng    = np.random.default_rng(seed)
    n_feat = 5
    return (
        rng.standard_normal((20, n_feat)),  # X_train
        rng.uniform(50, 120, 20),           # y_train
        rng.standard_normal((10, n_feat)),  # X_test
        rng.uniform(50, 120, 10),           # y_test
        rng.standard_normal((15, n_feat)),  # X_pool
        rng.uniform(50, 120, 15),           # y_pool
        rng.standard_normal((5,  n_feat)),  # X_val
        rng.uniform(50, 120, 5),            # y_val
    )


# ── Tests: run_al_loop ────────────────────────────────────────────────────────

class TestRunAlLoop:

    @pytest.mark.parametrize("strategy", ["uncertainty", "greedy_x", "greedy_y", "random"])
    def test_returns_records_for_all_strategies(self, strategy):
        records = run_al_loop(*_make_scaled_data(), strategy=strategy,
                              seed=42, batch_size=1, max_iters=3)
        assert len(records) > 0, f"{strategy}: no records returned"

    def test_record_keys(self):
        records = run_al_loop(*_make_scaled_data(), strategy="random",
                              seed=0, batch_size=1, max_iters=2)
        required = {"Seed", "Strategy", "BatchSize", "Iter", "Split",
                    "R2", "MAE", "RMSE", "MAPE"}
        for r in records:
            missing = required - r.keys()
            assert not missing, f"Missing keys in record: {missing}"

    def test_splits_covered(self):
        records = run_al_loop(*_make_scaled_data(), strategy="random",
                              seed=0, batch_size=1, max_iters=2)
        splits  = {r["Split"] for r in records}
        assert "Test"       in splits, "'Test' split missing from records"
        assert "Validation" in splits, "'Validation' split missing from records"

    def test_iter_increases(self):
        records = run_al_loop(*_make_scaled_data(), strategy="random",
                              seed=0, batch_size=1, max_iters=5)
        iters   = sorted({r["Iter"] for r in records})
        assert iters == list(range(1, len(iters) + 1)), (
            f"Iteration sequence is not contiguous: {iters}"
        )

    def test_metrics_are_finite(self):
        records = run_al_loop(*_make_scaled_data(), strategy="uncertainty",
                              seed=0, batch_size=1, max_iters=3)
        for r in records:
            for m in ("R2", "MAE", "RMSE", "MAPE"):
                assert np.isfinite(r[m]), (
                    f"Non-finite value for {m}={r[m]} at "
                    f"iter={r['Iter']}, split={r['Split']}"
                )

    def test_batch_size_respected(self):
        """Pool has 15 samples; batch=2 → max 8 iters = ceil(15/2)."""
        records  = run_al_loop(*_make_scaled_data(), strategy="random",
                               seed=0, batch_size=2, max_iters=30)
        max_iter = max(r["Iter"] for r in records)
        assert max_iter <= 8, (
            f"Loop ran {max_iter} iterations with 15-sample pool and batch_size=2; "
            "max should be ceil(15/2)=8."
        )

    def test_seed_reproducibility(self):
        r1 = run_al_loop(*_make_scaled_data(), strategy="random",
                         seed=7, batch_size=1, max_iters=3)
        r2 = run_al_loop(*_make_scaled_data(), strategy="random",
                         seed=7, batch_size=1, max_iters=3)
        assert r1 == r2, (
            "The same seed produced different records — reproducibility broken."
        )


# ── Tests: _should_stop ───────────────────────────────────────────────────────

class TestShouldStop:

    def test_not_enough_history(self):
        """Must not stop with fewer datapoints than EARLY_STOP_PATIENCE."""
        assert _should_stop([0.5, 0.6]) is False, (
            "Early stopping triggered after only 2 iterations — "
            "EARLY_STOP_PATIENCE not enforced."
        )

    def test_converged(self):
        """Flat R² over 10 iterations must trigger early stopping."""
        history = [0.80] * 10
        assert _should_stop(history) is True, (
            "Early stopping did not trigger on a perfectly flat R² history."
        )

    def test_still_improving(self):
        """A steadily improving model must NOT be stopped early."""
        history = [0.1, 0.3, 0.5, 0.7, 0.85, 0.88]
        assert _should_stop(history) is False, (
            "Early stopping triggered on a still-improving model."
        )


# ── Tests: aggregation.wilcoxon_tests ────────────────────────────────────────
# (kept here to avoid a separate file for a small addition)

class TestWilcoxonTests:
    """
    wilcoxon_tests() now takes at_iter=5 to compare strategies after
    exactly 5 queried samples — the key comparison point in the paper.
    """

    def _make_results_df(self):
        """Minimal synthetic results DataFrame for 2 strategies × 3 seeds × 5 iters."""
        rows = []
        rng  = np.random.default_rng(0)
        for seed in range(3):
            for strategy, base in [("uncertainty", 0.85), ("random", 0.70)]:
                for it in range(1, 6):
                    for split in ["Validation", "Test"]:
                        rows.append({
                            "Seed": seed, "Strategy": strategy,
                            "BatchSize": 1, "Iter": it, "Split": split,
                            "R2":   base + rng.uniform(-0.05, 0.05),
                            "MAE":  rng.uniform(5, 15),
                            "RMSE": rng.uniform(6, 18),
                            "MAPE": rng.uniform(0.05, 0.3),
                        })
        return pd.DataFrame(rows)

    def test_returns_dataframe(self):
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from src.aggregation import wilcoxon_tests
        df  = self._make_results_df()
        out = wilcoxon_tests(df, split="Validation", batch_size=1, at_iter=5)
        assert isinstance(out, pd.DataFrame)

    def test_required_columns(self):
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from src.aggregation import wilcoxon_tests
        df  = self._make_results_df()
        out = wilcoxon_tests(df, split="Validation", batch_size=1, at_iter=5)
        required = {"Strategy A", "Strategy B", "Mean R² A", "Mean R² B",
                    "Statistic", "p-value", "Significant"}
        assert required.issubset(out.columns), (
            f"Missing columns: {required - set(out.columns)}"
        )

    def test_significant_column_values(self):
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from src.aggregation import wilcoxon_tests
        df  = self._make_results_df()
        out = wilcoxon_tests(df, split="Validation", batch_size=1, at_iter=5)
        assert set(out["Significant"].dropna()).issubset({"Yes", "No"})
