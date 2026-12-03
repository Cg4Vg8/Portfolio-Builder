"""Tests for optimizer.py: sample estimators, closed forms, constraints, frontier."""
import numpy as np
import pandas as pd
import pytest

import optimizer as op


@pytest.fixture
def inputs():
    rng = np.random.default_rng(1)
    T, n = 1500, 5
    A = rng.normal(size=(n, n)) * 0.01
    R = pd.DataFrame(rng.normal(0.0004, 0.01, size=(T, n)) @ (np.eye(n) + A),
                     columns=[f"S{i}" for i in range(n)])
    R["S1"] += 0.0006                              # one clearly better asset
    mu, sigma = op.sample_estimates(R)
    return R, mu, sigma


def test_sample_estimators_match_formulas(inputs):
    R, mu, sigma = inputs
    T = len(R)
    ones = np.ones(T)
    mu_hat = ones @ R.to_numpy() / T                        # (5.49)
    Y = R.to_numpy() - ones[:, None] * mu_hat
    sigma_hat = Y.T @ Y / (T - 1)                           # (5.50)
    assert np.allclose(mu, mu_hat * 252)
    assert np.allclose(sigma, sigma_hat * 252)
    assert np.allclose(sigma, R.cov() * 252)


def test_min_variance_matches_closed_form_with_shorts(inputs):
    _, mu, sigma = inputs
    cons = op.Constraints(lower={t: -5 for t in mu.index}, upper={t: 5 for t in mu.index})
    mv = op.MeanVariance(mu, sigma, cons=cons)
    w = mv.min_volatility()
    assert np.allclose(w, op.min_variance_closed_form(sigma), atol=1e-4)


def test_max_sharpe_matches_tangency_with_shorts(inputs):
    _, mu, sigma = inputs
    rf = 0.02
    cons = op.Constraints(lower={t: -5 for t in mu.index}, upper={t: 5 for t in mu.index})
    mv = op.MeanVariance(mu, sigma, rf=rf, cons=cons)
    w = mv.max_sharpe()
    w_t = op.tangency_closed_form(mu, sigma, rf)
    assert mv.sharpe(w) >= mv.sharpe(w_t.to_numpy()) - 1e-6
    assert np.allclose(w, w_t, atol=2e-3)


def test_long_only_and_weight_caps_respected(inputs):
    _, mu, sigma = inputs
    cons = op.Constraints(upper={t: 0.30 for t in mu.index})
    mv = op.MeanVariance(mu, sigma, rf=0.0, cons=cons)
    for w in (mv.max_sharpe(), mv.min_volatility()):
        assert abs(w.sum() - 1) < 1e-6 and (w >= -1e-8).all() and (w <= 0.30 + 1e-6).all()


def test_volatility_return_beta_and_gross_constraints(inputs):
    R, mu, sigma = inputs
    betas = op.beta_vs(R, R.mean(axis=1))
    cons = op.Constraints(lower={t: -0.3 for t in mu.index}, upper={t: 0.6 for t in mu.index},
                          gross_max=1.4, vol_max=0.15, ret_min=0.12,
                          beta_min=0.8, beta_max=1.1)
    mv = op.MeanVariance(mu, sigma, rf=0.0, cons=cons, betas=betas)
    w = mv.max_sharpe()
    assert np.abs(w).sum() <= 1.4 + 1e-6
    assert mv.vol(w) <= 0.15 + 1e-6 and mv.ret(w) >= 0.12 - 1e-6
    assert 0.8 - 1e-6 <= betas.to_numpy() @ w <= 1.1 + 1e-6


def test_infeasible_constraints_raise(inputs):
    _, mu, sigma = inputs
    with pytest.raises(op.OptimizationError):
        op.MeanVariance(mu, sigma, cons=op.Constraints(upper={t: 0.1 for t in mu.index}))
    mv = op.MeanVariance(mu, sigma, cons=op.Constraints(vol_max=0.001))
    with pytest.raises(op.OptimizationError):
        mv.min_volatility()


def test_frontier_is_efficient_and_contains_optima(inputs):
    _, mu, sigma = inputs
    mv = op.MeanVariance(mu, sigma, rf=0.0)
    f = mv.frontier(15)
    assert len(f) >= 10
    assert (np.diff(f["Return"].to_numpy()) >= -1e-6).all()          # higher risk, higher return
    w_mv, w_ms = mv.min_volatility(), mv.max_sharpe()
    assert abs(f["Volatility"].min() - mv.vol(w_mv)) < 1e-4
    sr = (f["Return"] / f["Volatility"]).max()
    assert mv.sharpe(w_ms) >= sr - 1e-4                                # nothing beats max Sharpe


def test_max_sharpe_undefined_when_nothing_beats_rf(inputs):
    _, mu, sigma = inputs
    mv = op.MeanVariance(mu, sigma, rf=5.0)
    with pytest.raises(op.OptimizationError):
        mv.max_sharpe()


# --- Phase 4: LP max return, convex Max Sharpe ----------------------------------------------
def test_max_return_lp_matches_the_greedy_solution():
    mu = pd.Series([0.08, 0.15, 0.12, 0.03], index=list("ABCD"))
    sigma = pd.DataFrame(np.diag([0.04, 0.09, 0.06, 0.01]), index=mu.index, columns=mu.index)
    mv = op.MeanVariance(mu, sigma, cons=op.Constraints(upper={t: 0.4 for t in mu.index}))
    w = mv.max_return()
    assert np.allclose(w, [0.2, 0.4, 0.4, 0.0], atol=1e-12)          # fill the best first
    s = mv.last_status
    assert s.method == "linear programme (HiGHS)" and s.optimality == "global"
    assert s.max_violation <= op.FEAS_TOL and "global optimum" in s.describe()


def test_max_return_lp_with_shorts_and_gross_cap():
    mu = pd.Series([0.10, 0.05, -0.02], index=list("ABC"))
    sigma = pd.DataFrame(np.diag([0.04, 0.02, 0.03]), index=mu.index, columns=mu.index)
    cons = op.Constraints(lower={t: -0.5 for t in mu.index}, upper={t: 1.5 for t in mu.index},
                          gross_max=2.0)
    mv = op.MeanVariance(mu, sigma, cons=cons)
    w = mv.max_return()
    assert np.allclose(w, [1.5, 0.0, -0.5], atol=1e-9)              # 0.15 + 0.01
    assert mv.ret(w) == pytest.approx(0.16) and np.abs(w).sum() <= 2.0 + 1e-9


def test_linear_infeasibility_is_proven_by_the_lp():
    mu = pd.Series([0.08, 0.15, 0.12], index=list("ABC"))
    sigma = pd.DataFrame(np.diag([0.04, 0.09, 0.06]), index=mu.index, columns=mu.index)
    cons = op.Constraints(groups={"G1": (["A", "B"], 0.3), "G2": (["C"], 0.5)})
    mv = op.MeanVariance(mu, sigma, cons=cons)
    with pytest.raises(op.InfeasibleError, match="linear programme proven infeasible"):
        mv.max_return()
    with pytest.raises(op.InfeasibleError, match="linear programme proven infeasible"):
        mv.min_volatility()


def test_convex_max_sharpe_matches_the_tangency_closed_form(inputs):
    _, mu, sigma = inputs
    cons = op.Constraints(lower={t: -5 for t in mu.index}, upper={t: 5 for t in mu.index})
    rf = 0.02
    mv = op.MeanVariance(mu, sigma, rf=rf, cons=cons)
    w = mv.max_sharpe()
    S_inv_ex = np.linalg.solve(sigma.to_numpy(), mu.to_numpy() - rf)
    w_star = S_inv_ex / S_inv_ex.sum()
    assert np.abs(w - w_star).max() < 1e-6                          # residual in weights
    assert mv.sharpe(w) == pytest.approx(mv.sharpe(w_star), abs=1e-10)
    s = mv.last_status
    assert s.method.startswith("convex form") and s.optimality == "global" and s.unique


def test_convex_max_sharpe_with_every_constraint_beats_the_ratio_solver(inputs):
    _, mu, sigma = inputs
    rng = np.random.default_rng(3)
    betas = pd.Series(rng.uniform(0.5, 1.5, len(mu)), index=mu.index)
    cons = op.Constraints(lower={t: 0.0 for t in mu.index}, upper={t: 0.45 for t in mu.index},
                          groups={"G": (["S1", "S2"], 0.55)}, vol_max=0.16, ret_min=0.05,
                          beta_min=0.8, beta_max=1.1)
    mv = op.MeanVariance(mu, sigma, rf=0.01, cons=cons, betas=betas)
    w = mv.max_sharpe()
    assert mv.last_status.optimality == "global"
    assert max(mv.violations(w).values(), default=0.0) <= op.FEAS_TOL   # user units
    mv2 = op.MeanVariance(mu, sigma, rf=0.01, cons=cons, betas=betas)
    w2 = mv2._sharpe_ratio_slsqp()
    assert mv.sharpe(w) >= mv2.sharpe(w2) - 1e-9


def test_convex_max_sharpe_fallback_is_explicit(inputs, monkeypatch):
    _, mu, sigma = inputs
    cons = op.Constraints(upper={t: 0.4 for t in mu.index})

    def fail(self, w_hi=None):
        raise op.SolverError("forced")
    monkeypatch.setattr(op.MeanVariance, "max_sharpe_convex", fail)
    mv = op.MeanVariance(mu, sigma, rf=0.01, cons=cons)
    w = mv.max_sharpe()
    s = mv.last_status
    assert s.method == "SLSQP on the ratio (fallback)" and s.optimality == "local"
    assert "convex form did not converge (forced)" in s.message
    assert max(mv.violations(w).values(), default=0.0) <= op.FEAS_TOL
