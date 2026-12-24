"""
Weight limits and short selling (constraints.py): the defaults leave the
long-only engine untouched; limits are always met; short selling respects the
gross exposure; infeasible limits are refused before any solver runs.
"""
import numpy as np
import pandas as pd
import pytest

from engine import constraints as cn
from engine import frontier as fr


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
    lim = cn.make(6, -0.20, 1.0, gross=1.5, allow_short=True)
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
    free = fr.compute_frontier(mu, sigma, rf=0.02, limits=cn.make(6, -0.2, 1.0, gross=1.5, allow_short=True))
    paid = fr.compute_frontier(mu, sigma, rf=0.02,
                               limits=cn.make(6, -0.2, 1.0, gross=1.5, borrow_cost=0.05, allow_short=True))
    assert paid.tangency.sharpe(0.02) <= free.tangency.sharpe(0.02) + 1e-9


@pytest.mark.parametrize("lim, text", [
    (cn.make(3, 0.4, 1.0), "minimum weights add up"),
    (cn.make(3, 0.0, 0.3), "maximum weights add up"),
    (cn.make(3, 0.5, 0.2), "above maximum"),
    (cn.make(3, -0.2, 1.0, gross=0.9, allow_short=True), "force a gross exposure"),
])
def test_infeasible_limits_are_refused(lim, text):
    mu, sigma = problem(3)
    assert any(text in r for r in cn.feasibility(lim, list(mu.index)))
    with pytest.raises(fr.FrontierError):
        fr.compute_frontier(mu, sigma, rf=0.02, limits=lim)


def test_exposures():
    e = cn.exposures(pd.Series({"A": 1.2, "B": -0.2}))
    assert e == pytest.approx({"long": 1.2, "short": -0.2, "net": 1.0, "gross": 1.4})


# --- regressions of the independent audit ---------------------------------------------------------
def test_feasible_long_short_pair_is_accepted():
    lim = cn.Limits((1.2, -0.2), (1.2, -0.2), 1.5, 0.0)          # [+1.2, −0.2]: gross 1.4
    assert cn.feasibility(lim) == [] and cn.min_gross(lim) == pytest.approx(1.4)
    assert cn.feasibility(cn.Limits((1.2, -0.2), (1.2, -0.2), 1.3, 0.0))


def test_no_negative_weights_without_short_selling():
    lim = cn.make(3, -0.2, 1.0, {"T0": (-0.5, None)}, ["T0", "T1", "T2"], gross=1.5,
                  borrow_cost=0.1)
    assert min(lim.lo) == 0.0 and lim.gross is None and lim.borrow_cost == 0.0


def test_every_point_is_kkt_certified():
    mu, sigma = problem(8, seed=3)
    for lim in (cn.make(8, 0.02, 0.25), cn.make(8, -0.2, 0.6, gross=1.5, allow_short=True),
                cn.make(8, -0.2, 0.6, gross=1.5, borrow_cost=0.03, allow_short=True)):
        f = fr.compute_frontier(mu, sigma, rf=0.02, limits=lim)
        assert f.ok_points and all(p.certified for p in f.ok_points)
        assert all(p.checks["stationarity"] <= cn.KKT_TOL for p in f.ok_points)


def test_borrow_cost_is_charged_on_real_shorts_only():
    mu, sigma = problem()
    lim = cn.make(6, -0.2, 1.0, gross=1.5, borrow_cost=0.05, allow_short=True)
    f = fr.compute_frontier(mu, sigma, rf=0.02, limits=lim)
    for p in f.ok_points:
        w = p.weights.to_numpy()
        net = mu.to_numpy() @ w - 0.05 * np.maximum(-w, 0).sum()
        assert p.ret == pytest.approx(net, abs=1e-9)                # from w, not from u, v


def test_limits_survive_on_the_frontier_and_its_points():
    mu, sigma = problem()
    lim = cn.make(6, 0.05, 0.30)
    f = fr.compute_frontier(mu, sigma, rf=0.02, limits=lim)
    assert f.limits is lim
    mid = 0.5 * (f.gmv.ret + f.ok_points[-1].ret) + 1e-4
    for p in (fr.frontier_point(f, mid), fr.frontier_point_for_vol(f, f.gmv.vol * 1.1)):
        assert p.ok and p.weights.max() <= 0.30 + 1e-7 and p.weights.min() >= 0.05 - 1e-7


def test_cml_matches_the_net_tangency_and_respects_gross_limit():
    mu, sigma = problem()
    lim = cn.make(6, -0.2, 1.0, gross=1.5, borrow_cost=0.04, allow_short=True)
    f = fr.compute_frontier(mu, sigma, rf=0.02, limits=lim)
    t = f.tangency
    one = fr.cml_point(f, 1.0)
    assert (one.ret, one.vol) == (t.ret, t.vol)
    assert (one.weights == t.weights).all() and one.sharpe(0.02) == t.sharpe(0.02)
    half = fr.cml_point(f, 0.5)
    assert half.sharpe(0.02) == pytest.approx(t.sharpe(0.02), rel=1e-12)
    assert fr.cml_bounds(f)[0] == 1.0                             # no borrowing with gross limit
    assert fr.cml_bounds(fr.compute_frontier(mu, sigma, rf=0.02))[0] >= 1.0


def test_long_only_engine_unchanged_by_the_limits_code():
    mu, sigma = problem()
    f = fr.compute_frontier(mu, sigma, rf=0.02)
    assert f.limits is None and f.path is not None and f.tangency.method == fr.CLA_METHOD
