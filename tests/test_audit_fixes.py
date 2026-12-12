"""Regressions of the theory/speed audit: shrinkage targets, weekly covariance for
asynchronous markets, CAPM excess returns and premium, the critical line algorithm,
Clarabel duals and the out-of-sample check. Offline, synthetic data only."""
import numpy as np
import pandas as pd
import pytest

import capm
import cla
import constraints as cn
import frontier as fr
import shrinkage as sh


def factor_returns(n=12, T=750, seed=0):
    rng = np.random.default_rng(seed)
    beta = rng.uniform(0.5, 1.5, n)
    m = rng.normal(0.0003, 0.01, T)
    X = np.outer(m, beta) + rng.normal(0, 0.012, (T, n)) + rng.normal(0.0002, 0.0002, n)
    return pd.DataFrame(X, columns=[f"T{i}" for i in range(n)],
                        index=pd.bdate_range("2020-01-01", periods=T))


# --- shrinkage targets ---------------------------------------------------------------------------
def _cov_cor_reference(x):
    """Literal port of Ledoit & Wolf's covCor.m (MATLAB)."""
    t, n = x.shape
    x = x - x.mean(axis=0)
    sample = x.T @ x / t
    var = np.diag(sample)[:, None]
    sqrtvar = np.sqrt(var)
    rbar = (np.sum(sample / (sqrtvar @ sqrtvar.T)) - n) / (n * (n - 1))
    prior = rbar * (sqrtvar @ sqrtvar.T)
    prior[np.eye(n, dtype=bool)] = var[:, 0]
    y = x ** 2
    phi_mat = y.T @ y / t - 2 * (x.T @ x) * sample / t + sample ** 2
    phi = phi_mat.sum()
    term1 = (x ** 3).T @ x / t
    help_ = x.T @ x / t
    term2 = np.diag(help_)[:, None] * sample
    term3 = help_ * var
    term4 = var * sample
    theta = term1 - term2 - term3 + term4
    theta[np.eye(n, dtype=bool)] = 0
    rho = np.trace(phi_mat) + rbar * np.sum(((1 / sqrtvar) @ sqrtvar.T) * theta)
    gamma = np.linalg.norm(sample - prior, "fro") ** 2
    d = max(0, min(1, (phi - rho) / gamma / t))
    return d * prior + (1 - d) * sample, d


def _cov_market_reference(x):
    """Literal port of Ledoit & Wolf's covMarket.m (MATLAB)."""
    t, n = x.shape
    x = x - x.mean(axis=0)
    xmkt = x.mean(axis=1)[:, None]
    sample = np.cov(np.hstack([x, xmkt]), rowvar=False) * (t - 1) / t
    covmkt = sample[:n, n][:, None]
    varmkt = sample[n, n]
    sample = sample[:n, :n]
    prior = covmkt @ covmkt.T / varmkt
    prior[np.eye(n, dtype=bool)] = np.diag(sample)
    c = np.linalg.norm(sample - prior, "fro") ** 2
    y = x ** 2
    p = (y.T @ y).sum() / t - np.sum(sample ** 2)
    rdiag = np.sum(y ** 2) / t - np.sum(np.diag(sample) ** 2)
    z = x * xmkt
    v1 = y.T @ z / t - covmkt * sample
    roff1 = np.sum(v1 * covmkt.T) / varmkt - np.sum(np.diag(v1)[:, None] * covmkt) / varmkt
    v3 = z.T @ z / t - varmkt * sample
    roff3 = (np.sum(v3 * (covmkt @ covmkt.T)) / varmkt ** 2
             - np.sum(np.diag(v3)[:, None] * covmkt ** 2) / varmkt ** 2)
    r = rdiag + 2 * roff1 - roff3
    d = max(0, min(1, (p - r) / c / t))
    return d * prior + (1 - d) * sample, d


@pytest.mark.parametrize("shape", [(60, 10), (250, 5), (40, 30)])
@pytest.mark.parametrize("which", ["cc", "si"])
def test_shrinkage_targets_match_the_authors_code(shape, which):
    rng = np.random.default_rng(7)
    x = rng.normal(size=shape) * np.linspace(.005, .03, shape[1]) + rng.normal(0, .01, (shape[0], 1))
    R = pd.DataFrame(x)
    f, ref = ((sh.ledoit_wolf_constant_correlation, _cov_cor_reference) if which == "cc"
              else (sh.ledoit_wolf_single_index, _cov_market_reference))
    cov, d = f(R, 1)
    exp, d_ref = ref(x)
    assert d == pytest.approx(d_ref, abs=1e-12)
    np.testing.assert_allclose(cov.to_numpy(), exp, rtol=1e-10, atol=1e-16)
    assert np.linalg.eigvalsh(cov.to_numpy()).min() > -1e-15
    cov2, d2 = f(R * 7.0, 1)                         # the intensity is scale invariant
    assert d2 == pytest.approx(d, abs=1e-12)


def test_single_index_shrinkage_reduces_error_on_factor_data():
    rng = np.random.default_rng(3)
    n, T = 30, 120
    beta, se = rng.uniform(.5, 1.5, n), rng.uniform(.01, .02, n)
    true = np.outer(beta, beta) * 1e-4 + np.diag(se ** 2)
    err_s, err_si = [], []
    for _ in range(10):
        X = rng.multivariate_normal(np.zeros(n), true, T)
        err_s.append(np.linalg.norm(np.cov(X.T, bias=True) - true))
        err_si.append(np.linalg.norm(sh.ledoit_wolf_single_index(pd.DataFrame(X), 1)[0].to_numpy()
                                     - true))
    assert np.mean(err_si) < 0.9 * np.mean(err_s)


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


def test_weekly_estimators_and_shrinkage_annualise_by_52():
    est = fr.estimate_panel(_panel(["AAPL", "ENI.MI", "MSFT"]), "Weekly", sh.LW_SINGLE_INDEX)
    W = fr.period_returns(_panel(["AAPL", "ENI.MI", "MSFT"]).prices)
    exp, d = sh.ledoit_wolf_single_index(W, 52)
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
    exact = cla.path(m, s, np.zeros(6), np.ones(6), fr.min_variance(mu, S).weights.to_numpy())
    rough = cla.path(m, s, np.zeros(6), np.ones(6), np.full(6, 1 / 6))
    np.testing.assert_allclose(rough.W, exact.W, atol=1e-12)
    for w in rough.W:
        stat, signs = cla.kkt_residual(w, m, s, np.zeros(6), np.ones(6))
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
