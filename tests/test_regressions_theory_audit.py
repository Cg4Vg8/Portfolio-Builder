"""Regressions of the theory/speed audit: weekly covariance for
asynchronous markets, CAPM excess returns and premium, the critical line algorithm,
Clarabel duals and the out-of-sample check. Offline, synthetic data only."""
import numpy as np
import pandas as pd
import pytest

from engine import capm, critical_line
from engine import constraints as cn
from engine import covariance as cv
from engine import frontier as fr


def factor_returns(n=12, T=750, seed=0):
    rng = np.random.default_rng(seed)
    beta = rng.uniform(0.5, 1.5, n)
    m = rng.normal(0.0003, 0.01, T)
    X = np.outer(m, beta) + rng.normal(0, 0.012, (T, n)) + rng.normal(0.0002, 0.0002, n)
    return pd.DataFrame(X, columns=[f"T{i}" for i in range(n)],
                        index=pd.bdate_range("2020-01-01", periods=T))


# --- weekly covariance ---------------------------------------------------------------------------
@pytest.mark.parametrize("ticker,region", [("AAPL", "Americas"), ("SXR8.DE", "Europe"),
                                           ("ENI.MI", "Europe"), ("AZN.L", "Europe"),
                                           ("7203.T", "Asia-Pacific"), ("SHOP.TO", "Americas"),
                                           ("X.ZZ", ".ZZ")])
def test_closing_region(ticker, region):
    assert fr.closing_region(ticker) == region


def _panel(titles, T=800, seed=1):
    R = factor_returns(len(titles), T, seed)
    R.columns = titles
    prices = 100 * (1 + R).cumprod()
    prices = pd.concat([pd.DataFrame(100.0, index=[R.index[0] - pd.offsets.BDay()],
                                     columns=titles), prices])
    return fr.Panel(prices=prices, R=prices.pct_change().dropna(), base="EUR",
                    requested=(prices.index[0], prices.index[-1]),
                    fx=pd.DataFrame({"Currency": "EUR", "FX rate": ""}, index=titles))


def test_automatic_frequency_weekly_only_across_closing_times():
    mixed = fr.estimate_panel(_panel(["AAPL", "MSFT", "ENI.MI"]))
    assert mixed.frequency == "Weekly" and "close at different times" in mixed.reason
    W = fr.period_returns(_panel(["AAPL", "MSFT", "ENI.MI"]).prices)
    np.testing.assert_allclose(mixed.sigma.to_numpy(), W.cov().to_numpy() * 52, rtol=1e-12)
    p = _panel(["AAPL", "MSFT", "ENI.MI"])
    np.testing.assert_allclose(mixed.mu, p.R.mean() * 252)          # μ always daily
    same = fr.estimate_panel(_panel(["SAP.DE", "ENI.MI", "AZN.L"]))
    assert same.frequency == "Daily"
    assert fr.estimate_panel(_panel(["AAPL", "ENI.MI"]), "Daily").frequency == "Daily"
    assert fr.estimate_panel(_panel(["AAPL", "MSFT"]), "Weekly").frequency == "Weekly"
    short = fr.estimate_panel(_panel(["AAPL", "ENI.MI"], T=150))     # < a year of weeks
    assert short.frequency == "Daily" and short.notes


def test_weekly_returns_skip_weeks_without_prices():
    idx = pd.bdate_range("2024-01-01", periods=60)
    p = pd.DataFrame({"A": np.linspace(100, 160, 60)}, index=idx)
    p = p[(p.index < "2024-02-05") | (p.index > "2024-02-09")]       # one whole week missing
    W = fr.period_returns(p)
    weeks = W.index.to_period("W-FRI")
    assert pd.Period("2024-02-16", "W-FRI") not in set(weeks)        # no 2-week return


def test_incomplete_week_is_excluded_at_the_cutoff():
    dates = pd.to_datetime(["2024-01-05", "2024-01-12", "2024-01-19", "2024-01-25"])
    prices = pd.DataFrame({"A": [100., 110., 121., 200.]}, index=dates)
    assert list(fr.period_returns(prices).index) == list(dates[1:3])
    complete = fr.period_returns(prices, end="2024-01-26")
    assert list(complete.index) == list(dates[1:])
    assert complete.iloc[-1, 0] == pytest.approx(200 / 121 - 1)


_last_full_day = fr.last_full_day


def _clock(monkeypatch, now):
    monkeypatch.setattr(fr, "last_full_day", lambda: _last_full_day(now))


@pytest.mark.parametrize("now,last_price,counted", [
    ("2024-01-26 12:30", "2024-01-25", False),       # Friday, session still open
    ("2024-01-26 21:30", "2024-01-26", True),        # Friday's close is stored
    ("2024-01-27 08:00", "2024-01-25", True),        # Friday is over without a price: a holiday
])
def test_week_in_progress_is_not_complete_today(monkeypatch, now, last_price, counted):
    _clock(monkeypatch, now)
    dates = pd.to_datetime(["2024-01-05", "2024-01-12", "2024-01-19", last_price])
    prices = pd.DataFrame({"A": [100., 110., 121., 200.]}, index=dates)
    today = pd.Timestamp(now).normalize()
    assert list(fr.period_returns(prices, end=today).index) == list(dates[1:4 if counted else 3])
    # a price after the end date never extends the sample
    assert list(fr.period_returns(prices, end="2024-01-20").index) == list(dates[1:3])


def test_month_in_progress_is_not_in_the_monthly_beta(monkeypatch):
    dates = pd.to_datetime(["2024-01-31", "2024-02-29", "2024-03-28", "2024-04-29"])
    prices = pd.DataFrame({"A": [100., 110., 121., 200.]}, index=dates)
    _clock(monkeypatch, "2024-04-30 12:30")                          # the last day of April
    assert len(capm._returns_with_starts(prices, "Monthly", "2024-04-30")[0]) == 2
    _clock(monkeypatch, "2024-05-01 08:00")
    assert len(capm._returns_with_starts(prices, "Monthly", "2024-05-01")[0]) == 3


def test_estimates_do_not_change_while_a_friday_session_is_open(monkeypatch):
    p = _panel(["AAPL", "MSFT", "ENI.MI"])
    thursday = p.prices.index[p.prices.index.weekday == 3][-1]
    p.prices, p.R = p.prices.loc[:thursday], p.R.loc[:thursday]
    friday = thursday + pd.Timedelta(days=1)
    p.requested = (p.prices.index[0], thursday)
    before = fr.estimate_panel(p)
    p.requested = (p.prices.index[0], friday)
    _clock(monkeypatch, friday + pd.Timedelta(hours=12))
    assert before.frequency == "Weekly"
    pd.testing.assert_frame_equal(fr.estimate_panel(p).sigma, before.sigma)
    _clock(monkeypatch, friday + pd.Timedelta(hours=36))             # Saturday: the week is over
    assert fr.estimate_panel(p).observations == before.observations + 1


def test_incomplete_month_is_excluded_from_capm_beta():
    dates = pd.to_datetime(["2024-01-31", "2024-02-29", "2024-03-28", "2024-04-15"])
    prices = pd.DataFrame({"A": [100., 110., 121., 200.]}, index=dates)
    returns, starts = capm._returns_with_starts(prices, "Monthly")
    assert list(returns.index) == list(dates[1:3])
    assert list(starts) == list(dates[:2])


def test_weekly_estimators_and_shrinkage_annualise_by_52():
    est = fr.estimate_panel(_panel(["AAPL", "ENI.MI", "MSFT"]), "Weekly", cv.LEDOIT_WOLF)
    W = fr.period_returns(_panel(["AAPL", "ENI.MI", "MSFT"]).prices)
    exp, d = cv.ledoit_wolf(W, 52)
    np.testing.assert_allclose(est.sigma, exp)
    assert est.intensity == pytest.approx(d)


# --- CAPM premium over the same dates ------------------------------------------------------------
def _capm_prices():
    rng = np.random.default_rng(42)
    idx = pd.bdate_range("2019-01-01", periods=1305)
    m = rng.normal(.0004, .012, len(idx) - 1)
    return pd.DataFrame({"M": 100 * np.r_[1, np.cumprod(1 + m)],
                         "A": 100 * np.r_[1, np.cumprod(1 + .0002 + 1.5 * m)]}, index=idx)


def test_historical_premium_uses_the_rate_of_the_same_dates():
    p = _capm_prices()
    hist = pd.Series(np.linspace(0.00, 0.04, len(p)), index=p.index)   # rising rate
    rf_now = float(hist.iloc[-1])
    r = capm.pair_estimate(p, "A", "M", "Daily", rf_now, None, rf_history=hist)
    rm = p["M"].pct_change().dropna()
    rf_t = hist.shift(1).reindex(rm.index) / 252
    assert r["premium"] == pytest.approx(float((rm - rf_t).mean() * 252), rel=1e-12)
    old = float(rm.mean() * 252 - rf_now)                           # today's rate: too low
    assert r["premium"] - old == pytest.approx(rf_now - float(hist.shift(1).reindex(rm.index).mean()),
                                               rel=1e-9)
    assert r["expected_return"] == pytest.approx(rf_now + r["beta"] * r["premium"])
    ex_a = p["A"].pct_change().dropna() - rf_t
    assert r["beta"] == pytest.approx(ex_a.cov(rm - rf_t) / (rm - rf_t).var(), rel=1e-12)


def test_constant_rate_history_changes_nothing():
    p = _capm_prices()
    flat = pd.Series(0.03, index=p.index)
    a = capm.pair_estimate(p, "A", "M", "Weekly", .03, None, rf_history=flat)
    b = capm.pair_estimate(p, "A", "M", "Weekly", .03, None)
    assert a["beta"] == pytest.approx(b["beta"]) and a["premium"] == pytest.approx(b["premium"])


def test_returns_before_the_rate_history_are_not_used():
    p = _capm_prices()
    hist = pd.Series(0.02, index=p.index[400:])
    r = capm.pair_estimate(p, "A", "M", "Daily", .02, None, rf_history=hist)
    assert pd.Timestamp(r["start"]) >= p.index[400]
    assert r["observations"] == len(p) - 401


# --- critical line algorithm ---------------------------------------------------------------------
def _problem(n=25, seed=0):
    R = factor_returns(n, 800, seed)
    return fr.estimate(R)


def _reference(mu, S, lim, target):
    w, info = cn.solve(S.to_numpy(), mu.to_numpy(), lim, target=target)
    assert w is not None, info
    return w


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_cla_frontier_equals_the_point_by_point_engines(seed, monkeypatch):
    mu, S = _problem(seed=seed)
    f = fr.compute_frontier(mu, S, rf=0.02)
    assert f.path is not None and all(p.certified for p in f.points)
    monkeypatch.setattr(fr, "_cla_frontier", lambda *a, **k: None)
    g = fr.compute_frontier(mu, S, rf=0.02)
    assert g.path is None
    for a, b in zip(f.points, g.points):
        if b is g.tangency or a is f.tangency:
            continue
        assert a.vol == pytest.approx(b.vol, rel=1e-9, abs=1e-12)
    assert f.tangency.sharpe(0.02) == pytest.approx(g.tangency.sharpe(0.02), rel=1e-9)
    np.testing.assert_allclose(f.tangency.weights, g.tangency.weights, atol=1e-6)


def test_cla_box_limits_with_short_positions_match_clarabel():
    mu, S = _problem(12, seed=4)
    lim = cn.make(12, -0.15, 0.30, allow_short=True)
    f = fr.compute_frontier(mu, S, rf=0.02, limits=lim)
    assert f.path is not None and f.limits == lim
    for p in f.ok_points[1::7]:
        if p is f.tangency:
            continue
        w = _reference(mu, S, lim, p.target)
        assert p.vol ** 2 == pytest.approx(float(w @ S.to_numpy() @ w), rel=1e-8)
        assert (p.weights >= -0.15 - 1e-12).all() and (p.weights <= 0.30 + 1e-12).all()
    t = cn.point(mu, S, lim, rf=0.02)
    assert f.tangency.sharpe(0.02) == pytest.approx(t.sharpe(0.02), rel=1e-7)


def test_cla_exact_targets_and_ties_at_the_top():
    mu, S = _problem(8, seed=5)
    mu = mu.copy()
    top = mu.idxmax()
    other = mu.drop(top).idxmax()
    mu[other] = mu[top]                                # two titles share the highest return
    f = fr.compute_frontier(mu, S)
    assert f.path is not None
    end = f.points[-1]
    ref = fr.min_variance(mu, S, allowed=(mu >= mu.max() - 1e-12).to_numpy())
    assert end.vol == pytest.approx(ref.vol, rel=1e-9)
    m = 0.5 * (f.gmv.ret + mu.max())
    p = fr.frontier_point(f, m)
    assert p.ret == pytest.approx(m, abs=1e-12) and p.certified
    q = fr.min_variance(mu, S, target=m)
    assert p.vol == pytest.approx(q.vol, rel=1e-9)
    v = 0.5 * (f.gmv.vol + end.vol)
    pv = fr.frontier_point_for_vol(f, v)
    assert pv.vol == pytest.approx(v, rel=1e-12)


def test_cla_falls_back_when_sigma_is_singular():
    mu, S = _problem(6, seed=6)
    S = S.copy()
    S.iloc[:, 1] = S.iloc[:, 0]
    S.iloc[1, :] = S.iloc[0, :]
    mu = mu.copy()
    mu.iloc[1] = mu.iloc[0]                            # two identical titles
    f = fr.compute_frontier(mu, S, rf=0.0)
    assert f.ok_points and f.gmv.ok                   # computed, by whichever engine


def test_cla_start_is_settled_exactly_from_any_guess():
    mu, S = _problem(6, seed=7)
    m, s = mu.to_numpy(), S.to_numpy()
    exact = critical_line.path(m, s, np.zeros(6), np.ones(6), fr.min_variance(mu, S).weights.to_numpy())
    rough = critical_line.path(m, s, np.zeros(6), np.ones(6), np.full(6, 1 / 6))
    np.testing.assert_allclose(rough.W, exact.W, atol=1e-12)
    for w in rough.W:
        stat, signs = critical_line.kkt_residual(w, m, s, np.zeros(6), np.ones(6))
        assert signs and stat < 1e-10


def test_gross_limit_uses_clarabel_duals():
    mu, S = _problem(10, seed=8)
    lim = cn.make(10, -0.2, 0.4, allow_short=True, gross=1.5, borrow_cost=0.01)
    f = fr.compute_frontier(mu, S, rf=0.02, limits=lim)
    assert f.path is None and not f.failed
    assert {p.checks.get("multipliers") for p in f.ok_points[1:]} == {"solver duals"}


# --- out-of-sample check ---------------------------------------------------------------------------
def test_split_panel_has_no_overlap_and_same_rule_weights():
    panel = _panel(["AAPL", "MSFT", "IBM", "KO"], T=600)
    train, test = fr.split_panel(panel)
    assert train.prices.index[-1] < test.index[0]
    assert len(train.prices) == int(len(panel.prices) * fr.OOS_TRAIN_SHARE)
    est = fr.estimate_panel(train)
    tf = fr.compute_frontier(est.mu, est.sigma, rf=0.0)
    assert fr.same_rule_weights(tf, "gmv")[0] is tf.gmv
    if tf.tangency is not None:
        assert fr.same_rule_weights(tf, "ms")[0] is tf.tangency
        half, _ = fr.same_rule_weights(tf, "cml", alpha=0.5)
        assert half.alpha == 0.5
    p, _ = fr.same_rule_weights(tf, "other", target=tf.points[10].ret)
    assert p.ret == pytest.approx(tf.points[10].ret, abs=1e-10)
    with pytest.raises(fr.DataError):
        fr.split_panel(_panel(["AAPL", "MSFT"], T=80))
