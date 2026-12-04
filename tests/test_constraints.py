"""
Weight limits and short selling (constraints.py): the defaults leave the
long-only engine untouched; limits are always met; short selling respects the
gross exposure; infeasible limits are refused before any solver runs.
"""
import numpy as np
import pandas as pd
import pytest

import constraints as cn
import frontier as fr


def problem(n=6, seed=1):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, n))
    S = A @ A.T / 20 + np.eye(n) * 0.01
    mu = pd.Series(rng.uniform(0.02, 0.15, n), index=[f"T{i}" for i in range(n)])
    return mu, pd.DataFrame(S, index=mu.index, columns=mu.index)


def test_defaults_use_the_original_engine_exactly():
    mu, sigma = problem()
    a = fr.compute_frontier(mu, sigma, rf=0.02)
    b = fr.compute_frontier(mu, sigma, rf=0.02, limits=cn.make(len(mu)))
    assert cn.make(len(mu)).is_default
    assert [p.ret for p in a.points] == [p.ret for p in b.points]
    assert (a.tangency.weights == b.tangency.weights).all() and b.tangency.certified


def test_limits_path_matches_long_only_when_limits_are_not_binding():
    mu, sigma = problem()
    a = fr.compute_frontier(mu, sigma, rf=0.02)
    lim = cn.Limits(tuple([0.0] * 6), tuple([1.0] * 6), None, 0.0)
    b = cn.compute(mu, sigma, lim, fr.N_POINTS, 0.02)
    assert b.gmv.vol == pytest.approx(a.gmv.vol, abs=1e-8)
    assert b.tangency.weights.to_numpy() == pytest.approx(a.tangency.weights.to_numpy(),
                                                          abs=1e-6)
    assert len(b.points) == len(a.points)


def test_min_and_max_weights_are_met_everywhere():
    mu, sigma = problem()
    lim = cn.make(6, 0.05, 0.30, {"T0": (0.10, 0.20)}, list(mu.index))
    f = fr.compute_frontier(mu, sigma, rf=0.02, limits=lim)
    pts = f.ok_points
    assert len(pts) >= fr.N_POINTS - 1 and f.tangency is not None
    for p in pts:
        w = p.weights
        assert w.sum() == pytest.approx(1.0, abs=1e-9)
        assert (w >= 0.05 - 1e-7).all() and (w <= 0.30 + 1e-7).all()
        assert 0.10 - 1e-7 <= w["T0"] <= 0.20 + 1e-7
    rets = [p.ret for p in pts]
    assert rets == sorted(rets)
    assert f.tangency.sharpe(0.02) >= max(p.sharpe(0.02) for p in pts) - 1e-6


def test_short_selling_respects_gross_exposure_and_beats_long_only():
    mu, sigma = problem()
    lim = cn.make(6, -0.20, 1.0, gross=1.5)
    f = fr.compute_frontier(mu, sigma, rf=0.02, limits=lim)
    w = f.tangency.weights
    e = cn.exposures(w)
    assert e["net"] == pytest.approx(1.0, abs=1e-9) and e["gross"] <= 1.5 + 1e-7
    assert w.min() >= -0.20 - 1e-7
    long_only = fr.compute_frontier(mu, sigma, rf=0.02).tangency.sharpe(0.02)
    assert f.tangency.sharpe(0.02) >= long_only - 1e-9
    rng = np.random.default_rng(0)                      # no feasible random portfolio is better
    S, m = sigma.to_numpy(), mu.to_numpy()
    for _ in range(5000):
        x = rng.uniform(-0.2, 1, 6)
        x = x / x.sum()
        if x.min() < -0.2 or x.max() > 1 or np.abs(x).sum() > 1.5:
            continue
        assert (m @ x - 0.02) / np.sqrt(x @ S @ x) <= f.tangency.sharpe(0.02) + 1e-6


def test_borrow_cost_lowers_the_return_of_shorts():
    mu, sigma = problem()
    free = fr.compute_frontier(mu, sigma, rf=0.02, limits=cn.make(6, -0.2, 1.0, gross=1.5))
    paid = fr.compute_frontier(mu, sigma, rf=0.02,
                               limits=cn.make(6, -0.2, 1.0, gross=1.5, borrow_cost=0.05))
    assert paid.tangency.sharpe(0.02) <= free.tangency.sharpe(0.02) + 1e-9


@pytest.mark.parametrize("lim, text", [
    (cn.make(3, 0.4, 1.0), "minimum weights add up"),
    (cn.make(3, 0.0, 0.3), "maximum weights add up"),
    (cn.make(3, 0.5, 0.2), "above maximum"),
    (cn.make(3, -0.2, 1.0, gross=0.9), "below 100%"),
])
def test_infeasible_limits_are_refused(lim, text):
    mu, sigma = problem(3)
    assert any(text in r for r in cn.feasibility(lim, list(mu.index)))
    with pytest.raises(fr.FrontierError):
        fr.compute_frontier(mu, sigma, rf=0.02, limits=lim)


def test_exposures():
    e = cn.exposures(pd.Series({"A": 1.2, "B": -0.2}))
    assert e == pytest.approx({"long": 1.2, "short": -0.2, "net": 1.0, "gross": 1.4})
