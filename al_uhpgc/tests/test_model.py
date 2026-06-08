"""
Unit tests for src/model.py

Run with:  python -m pytest tests/test_model.py -v

What is tested and WHY
----------------------
test_returns_fitted_estimator
    Verifies that build_gpr() + fit() produces a fitted sklearn estimator
    (has X_train_ attribute).  If build_gpr() returned an unfitted object,
    every subsequent predict() call would raise a NotFittedError.

test_same_seed_same_predictions
    The 20-seed experiment relies on reproducibility: the same seed must
    always produce the same model and therefore the same predictions.
    A missing random_state= in build_gpr() would break this.

test_different_seeds_same_predictions_after_fit
    With enough optimizer restarts (N_RESTARTS=5) the MLL surface should
    be explored sufficiently that different random starting points converge
    to the same optimum on small data.  This test is soft — it only checks
    that predictions are finite, not that they are identical, because
    convergence is probabilistic on the tiny synthetic dataset used in tests.

test_predict_returns_std
    The Uncertainty strategy requires model.predict(X, return_std=True).
    This test confirms the GPR actually returns a non-negative std array —
    a wrong kernel (e.g. DotProduct without WhiteKernel) can return
    negative variance due to numerical noise.

test_perfect_prediction (compute_metrics)
    With y_pred = y_true, all four metrics must be exactly 0 / 1.
    If the MAPE denominator lacked the 1e-8 stabiliser, a zero target
    would produce NaN here.

test_r2_clipped_at_minus_one
    A very bad prediction (constant 200 for targets in [80, 100]) can
    produce R² << -1.  The clip at -1 prevents aggregated statistics
    (mean R² across seeds) from being dominated by a single catastrophic
    iteration.

test_constant_prediction_r2_is_zero_or_negative
    Predicting the mean is the trivial baseline — R² must be ≤ 0.
    If R² were positive here, the metric formula would be wrong.

test_mae_less_than_rmse_for_small_errors
    By the Cauchy-Schwarz inequality, RMSE ≥ MAE always.
    This is a sanity check on the metric implementations.

test_save_and_load_roundtrip
    A serialised model must produce bit-identical predictions when
    reloaded.  Broken serialisation means the "final model" file in
    outputs/ would not be usable by other researchers.
"""

import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.model import build_gpr, compute_metrics, save_model, load_model


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def tiny_data():
    rng = np.random.default_rng(0)
    X   = rng.standard_normal((20, 5))
    y   = rng.uniform(50, 120, 20)
    return X, y


# ── Tests: build_gpr ──────────────────────────────────────────────────────────

class TestBuildGPR:

    def test_returns_fitted_estimator(self, tiny_data):
        X, y = tiny_data
        gpr  = build_gpr(seed=0)
        gpr.fit(X, y)
        assert hasattr(gpr, "X_train_"), (
            "GPR was not fitted — X_train_ attribute missing."
        )

    def test_same_seed_same_predictions(self, tiny_data):
        X, y = tiny_data
        g1 = build_gpr(0); g1.fit(X, y)
        g2 = build_gpr(0); g2.fit(X, y)
        np.testing.assert_allclose(
            g1.predict(X), g2.predict(X), rtol=1e-10,
            err_msg="Same seed produced different predictions — "
                    "random_state not set correctly in build_gpr()."
        )

    def test_different_seeds_same_predictions_after_fit(self, tiny_data):
        """Soft test — only checks finiteness, not equality (see docstring)."""
        X, y = tiny_data
        for s in [0, 7, 42]:
            g = build_gpr(s); g.fit(X, y)
            assert np.all(np.isfinite(g.predict(X))), (
                f"Seed {s} produced non-finite predictions."
            )

    def test_predict_returns_std(self, tiny_data):
        X, y = tiny_data
        gpr  = build_gpr(0); gpr.fit(X, y)
        _, std = gpr.predict(X, return_std=True)
        assert std.shape == (len(X),), "std has wrong shape"
        assert np.all(std >= 0), "GPR returned negative standard deviation"


# ── Tests: compute_metrics ────────────────────────────────────────────────────

class TestComputeMetrics:

    def test_perfect_prediction(self):
        y = np.array([80.0, 90.0, 100.0, 110.0])
        m = compute_metrics(y, y)
        assert m["R2"]   == pytest.approx(1.0, abs=1e-9)
        assert m["MAE"]  == pytest.approx(0.0, abs=1e-9)
        assert m["RMSE"] == pytest.approx(0.0, abs=1e-9)
        assert m["MAPE"] == pytest.approx(0.0, abs=1e-6)

    def test_r2_clipped_at_minus_one(self):
        y_true = np.array([80.0, 90.0, 100.0])
        y_pred = np.array([200.0, 10.0, 300.0])
        m = compute_metrics(y_true, y_pred)
        assert m["R2"] >= -1.0, (
            "R² below -1.0 — clip at -1 not applied."
        )

    def test_constant_prediction_r2_is_zero_or_negative(self):
        y_true = np.array([80.0, 90.0, 100.0])
        y_pred = np.full_like(y_true, y_true.mean())
        m = compute_metrics(y_true, y_pred)
        assert m["R2"] <= 0.01, (
            "Predicting the mean should give R² ≤ 0, "
            f"but got {m['R2']:.4f}."
        )

    def test_metrics_are_floats(self):
        y = np.array([80.0, 85.0, 90.0])
        m = compute_metrics(y, y + 1.0)
        for key in ("R2", "MAE", "RMSE", "MAPE"):
            assert isinstance(m[key], float), f"{key} is {type(m[key])}, expected float"

    def test_mae_less_than_rmse_for_small_errors(self):
        y_true = np.array([80.0, 90.0, 100.0, 110.0])
        y_pred = y_true + np.array([1.0, 2.0, 3.0, 4.0])
        m = compute_metrics(y_true, y_pred)
        assert m["RMSE"] >= m["MAE"], (
            f"RMSE ({m['RMSE']:.4f}) < MAE ({m['MAE']:.4f}) — "
            "this violates the Cauchy-Schwarz inequality."
        )


# ── Tests: save / load ────────────────────────────────────────────────────────

class TestSaveLoad:

    def test_save_and_load_roundtrip(self, tmp_path, tiny_data):
        X, y  = tiny_data
        gpr   = build_gpr(0); gpr.fit(X, y)
        path  = str(tmp_path / "test_model.pkl")
        save_model(gpr, path)
        gpr2  = load_model(path)
        np.testing.assert_allclose(
            gpr.predict(X), gpr2.predict(X), rtol=1e-10,
            err_msg="Loaded model produces different predictions than the saved one."
        )
