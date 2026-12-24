"""Quantitative regression review (stability release): edge cases of the
engine checked against closed forms or invariants. The engine itself is not
changed by this release (frontier / constraints numbers are identical before
and after on a 6-asset benchmark); these tests pin that behaviour."""
import itertools

import numpy as np
import pandas as pd
import pytest

import risk
from engine import constraints as cn
from engine import frontier as fr


def _ms(mu, S):
    idx = [f"A{i}" for i in range(len(mu))]
    return pd.Series(mu, index=idx, dtype=float), pd.DataFrame(S, index=idx, columns=idx)


S1, S2, RHO = 0.2, 0.3, 0.25
TWO = [[S1 * S1, RHO * S1 * S2], [RHO * S1 * S2, S2 * S2]]


def test_single_asset_is_refused_clearly():
    with pytest.raises(fr.FrontierError, match="two assets"):
        fr.compute_frontier(*_ms([0.1], [[0.04]]), rf=0.02)


def test_two_assets_match_the_closed_form():
    mu, S = _ms([0.08, 0.12], TWO)
    f = fr.compute_frontier(mu, S, rf=0.02)
    w1 = (S2 ** 2 - RHO * S1 * S2) / (S1 ** 2 + S2 ** 2 - 2 * RHO * S1 * S2)
    assert f.gmv.weights.iloc[0] == pytest.approx(w1, abs=1e-8)
    # tangency: w ∝ Σ⁻¹(μ - rf)
    z = np.linalg.solve(np.array(TWO), mu.to_numpy() - 0.02)
    assert f.tangency.weights.to_numpy() == pytest.approx(z / z.sum(), abs=1e-7)
    for p in f.ok_points:
        assert p.weights.sum() == pytest.approx(1.0, abs=1e-9)
        assert p.vol == pytest.approx(float(np.sqrt(p.weights @ S @ p.weights)), rel=1e-9)


def test_negative_risk_free_rate():
    mu, S = _ms([0.08, 0.12], TWO)
    f = fr.compute_frontier(mu, S, rf=-0.01)
    z = np.linalg.solve(np.array(TWO), mu.to_numpy() + 0.01)
    assert f.tangency.weights.to_numpy() == pytest.approx(z / z.sum(), abs=1e-7)
    sharpe = (f.tangency.ret + 0.01) / f.tangency.vol
    assert all((p.ret + 0.01) / p.vol <= sharpe + 1e-9 for p in f.ok_points)


def test_every_title_below_the_risk_free_rate_has_no_tangency():
    f = fr.compute_frontier(*_ms([0.01, 0.015], TWO), rf=0.05)
    assert f.tangency is None and f.gmv.ok


def test_identical_assets_keep_sigma_and_warn():
    f = fr.compute_frontier(*_ms([0.1, 0.1], [[0.04, 0.04], [0.04, 0.04]]), rf=0.02)
    assert f.gmv.vol == pytest.approx(0.2) and f.gmv.weights.sum() == pytest.approx(1.0)
    assert any("singular" in n for n in f.notes)


def test_zero_volatility_asset():
    f = fr.compute_frontier(*_ms([0.1, 0.03], [[0.04, 0.0], [0.0, 0.0]]), rf=0.02)
    assert f.gmv.vol == pytest.approx(0.0, abs=1e-9) and f.gmv.weights.iloc[1] == \
        pytest.approx(1.0)
    assert any("Zero estimated variance" in n for n in f.notes)


def test_infeasible_limits_are_explained():
    with pytest.raises(fr.FrontierError, match="cannot all be met"):
        fr.compute_frontier(*_ms([0.08, 0.12, 0.1], np.eye(3) * 0.04), rf=0.02,
                            limits=cn.make(3, lo=0.0, hi=0.2))


@pytest.mark.parametrize("mu,S,rf", [
    ([0.08, np.nan], TWO, 0.02), ([0.08, 0.1], [[0.04, np.inf], [np.inf, 0.09]], 0.02),
    ([0.08, 0.1], [[0.04, 0.01], [0.02, 0.09]], 0.02), ([0.08, 0.1], [[-0.04, 0], [0, 0.09]], 0.02),
    ([0.08, 0.1], TWO, float("nan"))])
def test_invalid_inputs_raise_a_clear_error(mu, S, rf):
    with pytest.raises(fr.FrontierError):
        fr.compute_frontier(*_ms(mu, S), rf=rf)


def test_short_selling_respects_bounds_and_gross():
    mu, S = _ms([0.06, 0.12, 0.09, 0.03], np.diag([0.04, 0.09, 0.0625, 0.01]) + 0.005)
    lim = cn.make(4, lo=-0.3, hi=1.0, gross=1.6, allow_short=True)
    f = fr.compute_frontier(mu, S, rf=0.02, limits=lim)
    for p in f.ok_points:
        w = p.weights.to_numpy()
        assert w.sum() == pytest.approx(1.0, abs=1e-7)
        assert (w >= -0.3 - 1e-7).all() and (w <= 1.0 + 1e-7).all()
        assert np.abs(w).sum() <= 1.6 + 1e-6


def test_frontier_is_monotone_and_starts_at_gmv():
    rng = np.random.default_rng(11)
    A = rng.normal(size=(5, 5))
    mu, S = _ms(rng.uniform(0.02, 0.15, 5), A @ A.T / 25 + np.eye(5) * 0.01)
    f = fr.compute_frontier(mu, S, rf=0.01)
    pts = sorted(f.ok_points, key=lambda p: p.ret)
    assert pts[0].vol == pytest.approx(f.gmv.vol, rel=1e-6)
    assert all(b.vol >= a.vol - 1e-9 for a, b in itertools.pairwise(pts))


def test_annualisation_is_252():
    R = pd.DataFrame(np.random.default_rng(2).normal(0.001, 0.01, (500, 2)),
                     columns=["A", "B"], index=pd.bdate_range("2020-01-01", periods=500))
    mu, S = fr.estimate(R)
    assert mu.to_numpy() == pytest.approx(R.mean().to_numpy() * 252)
    assert S.to_numpy() == pytest.approx(R.cov().to_numpy() * 252)


def test_alignment_diagnostics_regular_and_irregular():
    idx = pd.bdate_range("2023-01-02", periods=300)
    p = pd.DataFrame({"X": np.linspace(10, 12, 300), "Y": np.linspace(20, 21, 300)}, index=idx)
    d = fr.alignment_diagnostics(p, p)
    assert d["frequency"] == "daily" and d["intervals"]["1"] == 299 and not d["warnings"]
    assert 240 <= d["per_year"] <= 265
    q = p.copy()
    q.loc[q.index[::3], "Y"] = np.nan                                    # a third missing
    common = q.dropna()
    d2 = fr.alignment_diagnostics(common, q)
    assert d2["intervals"]["2"] == 99 and d2["missing_sessions"] == 99    # rows 3, 6 ... 297
    assert any("per year" in w for w in d2["warnings"])
    assert d2["coverage_lost"]["X"] == pytest.approx(1 - len(common) / 300)


def test_prepare_returns_exposes_the_diagnostics():
    idx = pd.bdate_range("2023-01-02", periods=300)
    p = pd.DataFrame({"X": np.exp(np.linspace(0, 0.2, 300)) * 10,
                      "Y": np.exp(np.linspace(0, 0.1, 300)) * 20}, index=idx)
    p.loc[p.index[::17], "Y"] = np.nan
    panel = fr.prepare_returns(p, {"X": "EUR", "Y": "EUR"}, "EUR", lambda s: None)
    assert panel.diagnostics["returns"] == panel.T
    assert panel.diagnostics["intervals"]["2"] > 0


@pytest.mark.parametrize("h", [1, 5, 10, 21])
def test_var_is_monotone_in_confidence(h):
    r = pd.Series(np.random.default_rng(4).standard_t(4, 2000) * 0.01,
                  index=pd.bdate_range("2015-01-01", periods=2000))
    v = [risk.var_report(r, c, h).var for c in (0.9, 0.95, 0.99)]
    assert v[0] <= v[1] <= v[2]
