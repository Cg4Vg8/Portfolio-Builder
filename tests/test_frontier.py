"""frontier.py: return panel, estimates and the long-only frontier (no Streamlit).
Synthetic data only."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data import cache_store as cs
from engine import frontier as fr

ROOT = Path(__file__).resolve().parents[1]


def two_titles():
    mu = pd.Series([0.05, 0.10], index=["A", "B"])
    sigma = pd.DataFrame(np.diag([0.01, 0.04]), index=mu.index, columns=mu.index)
    return mu, sigma


def assert_verified(p, mu, target=None):
    w = p.weights.to_numpy()
    assert p.ok and np.isfinite(w).all()
    assert abs(w.sum() - 1) <= fr.SUM_TOL and w.min() >= 0
    if target is not None:
        assert abs(w @ mu.to_numpy() - target) <= fr.TARGET_TOL


# --- acceptance example (parameters already annualised) ---------------------------------------
def test_acceptance_two_titles_gmv_and_targets():
    mu, sigma = two_titles()
    gmv = fr.min_variance(mu, sigma)
    assert_verified(gmv, mu)
    assert gmv.weights["A"] == pytest.approx(0.8, abs=1e-12)
    assert gmv.weights["B"] == pytest.approx(0.2, abs=1e-12)
    assert gmv.ret == pytest.approx(0.06, abs=1e-12)
    assert gmv.vol == pytest.approx(np.sqrt(0.008), abs=1e-12)          # 8.94%
    p8 = fr.min_variance(mu, sigma, target=0.08)                         # solved directly
    assert_verified(p8, mu, 0.08)
    assert p8.weights.to_numpy() == pytest.approx([0.4, 0.6], abs=1e-12)
    assert p8.vol == pytest.approx(np.sqrt(0.016), abs=1e-12)           # 12.65%
    p10 = fr.min_variance(mu, sigma, target=0.10)
    assert p10.weights.to_numpy() == pytest.approx([0.0, 1.0], abs=1e-12)
    assert p10.vol == pytest.approx(0.20, abs=1e-12)
    assert gmv.certified and p8.certified and gmv.unique


def test_acceptance_frontier_starts_at_gmv_and_ends_at_max_return():
    mu, sigma = two_titles()
    f = fr.compute_frontier(mu, sigma)
    assert len(f.points) == fr.N_POINTS and not f.failed
    first, last = f.points[0], f.points[-1]
    assert first.weights.to_numpy() == pytest.approx([0.8, 0.2], abs=1e-12)
    assert last.weights.to_numpy() == pytest.approx([0.0, 1.0], abs=1e-12)
    assert last.ret == pytest.approx(0.10) and last.vol == pytest.approx(0.20)
    t = f.table()
    assert (np.diff(t["Return"]) > 0).all() and (np.diff(t["Volatility"]) >= -1e-15).all()
    for p in f.points:
        assert_verified(p, mu, p.target)
        a = p.weights["A"]                      # closed form on this two-title branch
        assert p.vol == pytest.approx(np.sqrt(a * a * 0.01 + (1 - a) ** 2 * 0.04), abs=1e-12)


def test_chart_frames_of_the_acceptance_example():
    from app import tab_markowitz as ot
    mu, sigma = two_titles()
    f = fr.compute_frontier(mu, sigma)
    titles, line, marks, cml = ot.chart_frames(f, 0, {"A": "Asset A", "B": "Asset B"})
    a = titles.set_index("Asset").loc["A"]
    assert a["Volatility"] == pytest.approx(0.10) and a["Return"] == pytest.approx(0.05)
    assert line.iloc[0]["Volatility"] == pytest.approx(np.sqrt(0.008))   # starts at 80/20
    assert line.iloc[0]["Return"] == pytest.approx(0.06)
    assert list(marks["Label"]) == ["Global minimum variance (selected)"]  # one marker
    k = next(i for i, p in enumerate(f.ok_points) if abs(p.target - 0.08) < 1e-9)
    _, _, marks, _ = ot.chart_frames(f, k, {})
    assert list(marks["Label"]) == ["Global minimum variance", "Selected portfolio"]
    assert marks.iloc[1]["Volatility"] == pytest.approx(np.sqrt(0.016))
    assert marks.iloc[0]["Volatility"] == pytest.approx(np.sqrt(0.008))  # GMV still shown


# --- returns panel ------------------------------------------------------------------------------
def test_common_dates_with_a_missing_price_checked_by_hand():
    idx = pd.bdate_range("2024-01-01", periods=6)
    px = pd.DataFrame({"A": [100.0, 101.0, 103.0, 102.0, 104.0, 105.0],
                       "B": [50.0, 51.0, np.nan, 49.0, 50.0, 52.0]}, index=idx)
    p = fr.prepare_returns(px, {"A": "EUR", "B": "EUR"}, "EUR", lambda s: None,
                           min_returns=2)
    assert list(p.prices.index) == [idx[0], idx[1], idx[3], idx[4], idx[5]]
    assert p.T == 4 and list(p.R.columns) == ["A", "B"]
    d = idx[3]                                         # spans the missing day for BOTH titles
    assert p.R.loc[d, "A"] == pytest.approx(102.0 / 101.0 - 1)
    assert p.R.loc[d, "B"] == pytest.approx(49.0 / 51.0 - 1)
    assert any("1 date(s)" in n and "B: 1" in n for n in p.notes)


def test_currency_conversion_and_missing_rate_are_explicit():
    idx = pd.bdate_range("2024-01-01", periods=40)
    px = pd.DataFrame({"US": np.linspace(100, 120, 40), "EU": np.linspace(50, 55, 40)},
                      index=idx)
    rate = pd.Series(np.linspace(0.90, 0.95, 40), index=idx)
    p = fr.prepare_returns(px, {"US": "USD", "EU": "EUR"}, "EUR",
                           {"USDEUR=X": rate}.get)
    assert p.prices["US"].iloc[5] == pytest.approx(px["US"].iloc[5] * rate.iloc[5])
    assert p.fx.loc["US", "FX rate"] == "USDEUR=X" and p.fx.loc["EU", "FX rate"] == ""
    with pytest.raises(fr.DataError) as e:
        fr.prepare_returns(px, {"US": "USD", "EU": "EUR"}, "EUR", lambda s: None)
    assert list(e.value.problems) == ["US"] and "USDEUR=X" in e.value.problems["US"]
    with pytest.raises(fr.DataError) as e:
        fr.prepare_returns(px, {"US": None, "EU": "EUR"}, "EUR", lambda s: None)
    assert "currency unknown" in e.value.problems["US"]


def test_not_enough_common_data_names_the_limiting_title():
    idx = pd.bdate_range("2024-01-01", periods=60)
    px = pd.DataFrame({"A": np.linspace(10, 11, 60), "B": np.linspace(20, 21, 60)}, index=idx)
    px.loc[: idx[49], "B"] = np.nan                    # B listed late: 10 common prices
    with pytest.raises(fr.DataError, match=r"Only 9 daily returns.*B \(first price"):
        fr.prepare_returns(px, {"A": "EUR", "B": "EUR"}, "EUR", lambda s: None)
    with pytest.raises(fr.DataError) as e:
        fr.prepare_returns(px, {"A": "EUR", "B": "EUR"}, "EUR", lambda s: None,
                           start="2025-01-01")
    assert set(e.value.problems) == {"A", "B"}


def test_missing_adjusted_close_is_never_replaced_by_close(yahoo):
    cs.get_data("AAPL", extras=True)
    df = yahoo.data["MSFT"].drop(columns=["Adj Close", "Stock Splits"]).tail(400)
    df.index.name = "Date"
    df.to_parquet(cs.CACHE_DIR / "NOADJ.parquet")
    (cs.CACHE_DIR / "NOADJ.json").write_text(json.dumps({"schema": 3, "imported": True}))
    with pytest.raises(fr.DataError) as e:
        fr.build_panel(["AAPL", "NOADJ"], "2024-01-01", "2025-06-30", "USD")
    assert list(e.value.problems) == ["NOADJ"]
    assert "no Adjusted Close" in e.value.problems["NOADJ"]


# --- estimates ------------------------------------------------------------------------------------
def test_estimates_are_annualised_once():
    rng = np.random.default_rng(0)
    R = pd.DataFrame(rng.normal(0.0004, 0.01, (300, 3)), columns=list("XYZ"))
    mu, sigma = fr.estimate(R)
    assert np.allclose(mu, 252 * R.to_numpy().mean(axis=0))
    assert np.allclose(sigma, 252 * np.cov(R.to_numpy(), rowvar=False, ddof=1))
    assert list(mu.index) == list(sigma.index) == list(sigma.columns) == ["X", "Y", "Z"]


# --- frontier: special cases ---------------------------------------------------------------------
def test_equal_expected_returns_give_a_single_point():
    mu = pd.Series(0.07, index=list("ABC"))
    sigma = pd.DataFrame(np.diag([0.04, 0.01, 0.09]), index=mu.index, columns=mu.index)
    f = fr.compute_frontier(mu, sigma)
    assert len(f.points) == 1 and f.points[0].ok
    w = f.points[0].weights
    inv = 1 / np.array([0.04, 0.01, 0.09])
    assert w.to_numpy() == pytest.approx(inv / inv.sum(), abs=1e-12)
    assert "same estimated annual return" in f.single_note


def test_titles_sharing_the_highest_return_end_at_their_minimum_variance_mix():
    mu = pd.Series([0.05, 0.10, 0.10], index=list("ABC"))
    sigma = pd.DataFrame(np.diag([0.01, 0.04, 0.09]), index=mu.index, columns=mu.index)
    last = fr.compute_frontier(mu, sigma).points[-1]
    inv = np.array([1 / 0.04, 1 / 0.09])
    assert last.weights.to_numpy() == pytest.approx([0, *inv / inv.sum()], abs=1e-12)
    assert last.ret == pytest.approx(0.10)


def test_identical_series_keep_sigma_and_flag_non_unique_weights():
    rng = np.random.default_rng(2)
    X = rng.normal(0.0004, 0.01, (400, 2))
    R = pd.DataFrame({"A": X[:, 0], "A2": X[:, 0], "B": X[:, 1] + 0.0003})
    mu, sigma = fr.estimate(R)
    raw = 252 * np.cov(R.to_numpy(), rowvar=False, ddof=1)
    f = fr.compute_frontier(mu, sigma)
    assert np.array_equal(f.sigma.to_numpy(), sigma.to_numpy())
    assert np.allclose(f.sigma.to_numpy(), raw)                    # not modified
    assert any("A / A2" in n for n in f.notes) and any("singular" in n for n in f.notes)
    assert f.gmv.ok and f.gmv.unique is False
    for p in f.ok_points:
        assert_verified(p, mu, p.target)


def test_random_frontier_matches_independent_solves():
    rng = np.random.default_rng(7)
    A = rng.normal(size=(6, 6)) * 0.1
    R = pd.DataFrame(rng.normal(0.0005, 0.01, (800, 6)) @ (np.eye(6) + A),
                     columns=[f"T{i}" for i in range(6)])
    mu, sigma = fr.estimate(R)
    f = fr.compute_frontier(mu, sigma)
    assert not f.failed and all(p.certified for p in f.points)
    for p in f.points[1:-1:7]:
        q = fr.min_variance(mu, sigma, target=p.target)           # cold start, SLSQP
        assert q.ok and abs(q.vol - p.vol) < 1e-10
        assert (q.weights - p.weights).abs().max() < 1e-8
    held = [set(p.weights[p.weights > 0].index) for p in f.points]
    assert len({frozenset(h) for h in held}) > 1                  # the titles held change


def test_a_failed_point_is_reported_and_breaks_the_line(monkeypatch):
    from app import tab_markowitz as ot
    mu, sigma = two_titles()
    real = fr.min_variance
    bad = np.linspace(0.06, 0.10, fr.N_POINTS)[20]

    def flaky(mu_, sigma_, target=None, **kw):
        if target is not None and abs(target - bad) < 1e-12:
            return fr.Point(target=target, weights=None, ret=np.nan, vol=np.nan, ok=False,
                            message="forced failure")
        return real(mu_, sigma_, target=target, **kw)
    monkeypatch.setattr(fr, "min_variance", flaky)
    monkeypatch.setattr(fr, "_cla_frontier", lambda *a, **k: None)   # point-by-point engine
    f = fr.compute_frontier(mu, sigma)
    assert len(f.failed) == 1 and f.failed[0].message == "forced failure"
    assert len(f.ok_points) == fr.N_POINTS - 1
    _, line, _, _ = ot.chart_frames(f, 0, {})
    assert line["Segment"].nunique() == 2
    assert not np.isclose(line["Target"], bad).any()


def test_the_tab_does_not_load_the_old_engine():
    code = ("import sys, risk; from app import tab_markowitz; from engine import frontier; "
            "print(sorted(m for m in ('pipeline', 'backtest', 'replay', 'optimizer', "
            "'estimators', 'portfolio', 'scipy.stats') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True,
                         text=True, check=True)
    assert out.stdout.strip() == "[]"


# --- risk-free rate and the optimal (max-Sharpe) portfolio -------------------------------------
def test_acceptance_max_sharpe_two_titles():
    from app import tab_markowitz as ot
    mu, sigma = two_titles()
    t = fr.max_sharpe(mu, sigma, 0.02)          # Σ⁻¹(μ − r_f) = [3, 2] -> 60 / 40
    assert t.ok and t.certified
    assert t.weights.to_numpy() == pytest.approx([0.6, 0.4], abs=1e-12)
    assert t.ret == pytest.approx(0.07, abs=1e-12) and t.vol == pytest.approx(0.10, abs=1e-12)
    assert t.sharpe(0.02) == pytest.approx(0.5, abs=1e-12)
    f = fr.compute_frontier(mu, sigma, rf=0.02)
    ti = f.tangency_index
    assert f.ok_points[ti] is f.tangency and f.rf == 0.02
    rets = [p.ret for p in f.ok_points]
    assert rets == sorted(rets)                                   # inserted in order
    assert all(p.sharpe(0.02) <= t.sharpe(0.02) + 1e-12 for p in f.ok_points)
    _, _, marks, cml = ot.chart_frames(f, ti, {})
    assert list(marks["Label"]) == ["Risk-free rate", "Global minimum variance",
                                    "Max Sharpe (optimal) (selected)"]
    assert marks.iloc[0][["Volatility", "Return"]].tolist() == [0.0, 0.02]
    assert cml.iloc[0][["Volatility", "Return"]].tolist() == [0.0, 0.02]  # from r_f ...
    assert cml.iloc[1]["Volatility"] == pytest.approx(0.10)            # ... through the
    assert cml.iloc[1]["Return"] == pytest.approx(0.07)                # optimal portfolio
    slope = (cml["Return"].iloc[-1] - 0.02) / cml["Volatility"].iloc[-1]
    assert slope == pytest.approx(0.5)


def test_long_only_max_sharpe_when_the_closed_form_would_short():
    mu = pd.Series([0.10, 0.09, 0.03], index=list("ABC"))
    sigma = pd.DataFrame([[0.04, 0.036, 0.0], [0.036, 0.04, 0.0], [0.0, 0.0, 0.01]],
                         index=mu.index, columns=mu.index)
    rf = 0.02
    closed = np.linalg.solve(sigma.to_numpy(), mu.to_numpy() - rf)
    assert closed.min() < 0                                       # B would be shorted
    t = fr.max_sharpe(mu, sigma, rf)
    assert t.ok and t.certified and t.weights["B"] == 0.0
    assert_verified(t, mu)
    rng = np.random.default_rng(1)
    W = rng.dirichlet(np.ones(3), 20_000)                          # long-only, Σw = 1
    sr = (W @ mu.to_numpy() - rf) / np.sqrt(np.einsum("ij,jk,ik->i", W, sigma.to_numpy(), W))
    assert t.sharpe(rf) >= sr.max() - 1e-12


def test_no_title_above_the_risk_free_rate_means_no_optimal_portfolio():
    mu, sigma = two_titles()
    f = fr.compute_frontier(mu, sigma, rf=0.12)
    assert f.tangency is None and f.tangency_index is None
    assert "no asset has an estimated annual return above the risk-free rate" in f.tangency_note
    assert len(f.ok_points) == fr.N_POINTS                         # the frontier is still there


def test_risk_free_rate_from_the_cache_or_custom(yahoo):
    from engine import rates
    cs.get_data("ESTR")                                              # ESTR in the cache
    end = yahoo.estr.index[-10]
    r, txt = fr.risk_free_of("ESTR", "EUR", end, 0.02)
    available = rates.publication_dates("ESTR", yahoo.estr.index)
    last_observation = yahoo.estr.index[available <= end][-1]
    expect = rates.effective_to_arithmetic(rates.to_effective(yahoo.estr.loc[last_observation],
                                                              "overnight_act360"))
    assert r.source == "ESTR" and r.rate == pytest.approx(expect) and r.asof == last_observation
    assert last_observation < end
    assert "latest value up to the end date" in txt
    r, txt = fr.risk_free_of("^IRX", "USD", end, 0.03)            # not in the cache: no fallback
    assert r is None and "Choose another rate" in txt
    r, _ = fr.risk_free_of(fr.CUSTOM_RF, "EUR", end, 0.04)
    assert r.source == "manual" and r.effective == pytest.approx(0.04)
    r, txt = fr.risk_free_of("ESTR", "USD", end, 0.02)            # other currency: flagged
    assert any("not riskless" in n for n in r.notes)


def test_rf_choices_are_local_causal_and_default_by_currency(yahoo):
    assert fr.rf_choices("EUR", yahoo.estr.index[-1]) == []         # nothing cached yet
    cs.get_data("ESTR")
    yahoo.calls.clear()
    end = yahoo.estr.index[-20]
    c = fr.rf_choices("EUR", end)
    assert [x["key"] for x in c] == ["ESTR"] and c[0]["default"] and c[0]["asof"] < end
    assert not fr.rf_choices("USD", end)[0]["default"]
    assert not yahoo.calls                                          # local data only


def test_no_long_only_portfolio_lies_left_of_the_frontier():
    rng = np.random.default_rng(11)
    A = rng.normal(size=(8, 8)) * 0.15
    R = pd.DataFrame(rng.normal(0.0004, 0.01, (900, 8)) @ (np.eye(8) + A),
                     columns=[f"T{i}" for i in range(8)])
    mu, sigma = fr.estimate(R)
    f = fr.compute_frontier(mu, sigma)
    W = rng.dirichlet(np.full(8, 0.3), 100_000)
    ret = W @ mu.to_numpy()
    vol = np.sqrt(np.einsum("ij,jk,ik->i", W, sigma.to_numpy(), W))
    keep = ret >= f.gmv.ret
    edge = np.interp(ret[keep], [p.ret for p in f.points], [p.vol for p in f.points])
    # the frontier is convex in (σ, μ): the straight segments between grid points lie to the
    # right of it, so no portfolio can be left of them
    assert (vol[keep] >= edge - 1e-12).all()
    assert vol.min() >= f.gmv.vol - 1e-12


def test_capital_market_line_portfolios_two_titles():
    mu, sigma = two_titles()
    f = fr.compute_frontier(mu, sigma, rf=0.02)            # tangency 60/40: 7%, 10%, SR 0.5
    c = [fr.cml_point(f, a) for a in (0.0, 0.5, 1.0, 1.6)]
    assert (c[0].alpha, c[0].ret, c[0].vol, c[0].cash) == (0.0, 0.02, 0.0, 1.0)
    one = next(p for p in c if p.alpha == 1.0)
    assert one.weights.to_numpy() == pytest.approx([0.6, 0.4], abs=1e-12) and one.cash == 0
    half = c[1]
    assert half.alpha == pytest.approx(0.5)
    assert half.weights.to_numpy() == pytest.approx([0.3, 0.2], abs=1e-12)
    assert (half.ret, half.vol, half.cash) == pytest.approx((0.045, 0.05, 0.5), abs=1e-12)
    last = c[-1]                                           # up to max μ = 10%: borrow 60%
    assert last.alpha == pytest.approx(1.6) and last.cash == pytest.approx(-0.6)
    assert (last.ret, last.vol) == pytest.approx((0.10, 0.16), abs=1e-12)
    for p in c:
        assert p.ret == pytest.approx(0.02 + 0.5 * p.vol, abs=1e-12)   # on μ = r_f + SR σ
        assert p.weights.sum() + p.cash == pytest.approx(1.0, abs=1e-12)
    assert fr.compute_frontier(mu, sigma, rf=0.12).tangency is None      # no tangency


def test_exact_targets_on_the_cml_and_on_the_frontier():
    mu, sigma = two_titles()
    f = fr.compute_frontier(mu, sigma, rf=0.02)              # tangency 7% / 10%, SR 0.5
    assert fr.cml_bounds(f) == pytest.approx((1.6, 0.10, 0.07))
    c = fr.cml_point(f, 0.37)
    assert (c.ret, c.vol, c.cash) == pytest.approx((0.02 + 0.37 * 0.05, 0.037, 0.63), abs=1e-12)
    g = fr.compute_frontier(mu, sigma)                       # two titles: closed form
    p = fr.frontier_point(g, 0.0812345)
    a = (0.10 - 0.0812345) / 0.05
    assert p.ret == pytest.approx(0.0812345, abs=1e-12)
    assert p.weights.to_numpy() == pytest.approx([a, 1 - a], abs=1e-9)
    q = fr.frontier_point_for_vol(g, 0.15)
    assert q.vol == pytest.approx(0.15, abs=1e-10)
    # a = weight of A: 0.01 a² + 0.04 (1 − a)² = 0.0225, efficient root
    a = (0.08 - np.sqrt(0.08 ** 2 - 4 * 0.05 * (0.04 - 0.0225))) / (2 * 0.05)
    assert q.weights["A"] == pytest.approx(a, abs=1e-8)
