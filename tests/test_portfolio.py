"""Tests for portfolio.py (data preparation, validation, risk, checks) and the
solver status / infeasibility logic of optimizer.py. Synthetic data only."""
import numpy as np
import pandas as pd
import pytest

import optimizer as op
import portfolio as pf


def _prices(n_days=400, cols=("A", "B", "C"), seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n_days)
    r = rng.normal(0.0004, 0.01, size=(n_days, len(cols)))
    return pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=idx, columns=list(cols))


def _rate(prices, level=0.9, seed=7):
    rng = np.random.default_rng(seed)
    return pd.Series(level * np.exp(np.cumsum(rng.normal(0, 0.003, len(prices)))),
                     index=prices.index)


# --- 1. currency conversion: nothing unconverted is mixed with converted assets ------
def test_unknown_currency_and_missing_rate_are_excluded_not_mixed():
    px = _prices(cols=("EU", "US", "JP", "UNK", "BENCH"))
    ccy = {"EU": "EUR", "US": "USD", "JP": "JPY", "UNK": None, "BENCH": "USD"}
    rates = {"USDEUR=X": _rate(px)}                                # no JPY rate at all
    panel = pf.prepare_panel(px, ["EU", "US", "JP", "UNK"], "BENCH", "EUR", ccy, rates.get)
    assert panel.assets == ["EU", "US"]                             # only real EUR series
    assert set(panel.excluded) == {"JP", "UNK"}
    assert "not in EUR" in panel.excluded["JP"] and "unknown" in panel.excluded["UNK"]
    assert panel.bench == "BENCH" and panel.rB is not None          # USD bench converted
    # the USD asset really is converted: its returns include the FX return
    r_local = px["US"].pct_change().dropna()
    assert not np.allclose(panel.R["US"], r_local.reindex(panel.R.index))


def test_unconvertible_benchmark_is_dropped_with_a_note():
    px = _prices(cols=("EU", "EU2", "BENCH"))
    ccy = {"EU": "EUR", "EU2": "EUR", "BENCH": "JPY"}
    panel = pf.prepare_panel(px, ["EU", "EU2"], "BENCH", "EUR", ccy, {}.get)
    assert panel.bench is None and panel.rB is None
    assert any("Benchmark BENCH" in n for n in panel.notes)


def test_no_conversion_mode_keeps_everything_and_flags_mixed_currencies():
    px = _prices(cols=("EU", "US"))
    panel = pf.prepare_panel(px, ["EU", "US"], None, None, {"EU": "EUR", "US": "USD"}, {}.get)
    assert panel.assets == ["EU", "US"] and panel.base is None and not panel.excluded
    assert panel.mixed == {"EU": "EUR", "US": "USD"}
    same = pf.prepare_panel(px, ["EU", "US"], None, None, {"EU": "EUR", "US": "EUR"}, {}.get)
    assert same.mixed == {}


# --- 4. validation: blocking errors vs warnings --------------------------------------
def test_zero_or_negative_prices_are_a_blocking_error():
    px = _prices()
    px.iloc[50, 1] = 0.0                                             # -> infinite return
    with pytest.raises(pf.PanelError, match="B"):
        pf.prepare_panel(px, ["A", "B", "C"], None, None, {}, {}.get)


def test_too_few_assets_or_dates_is_a_blocking_error():
    px = _prices(n_days=2)
    with pytest.raises(pf.PanelError):
        pf.prepare_panel(px, ["A", "B"], None, None, {}, {}.get)


def test_validate_errors_and_warnings():
    R = _prices(n_days=600).pct_change().dropna()
    assert pf.validate_panel(R).ok and not pf.validate_panel(R).warnings
    # T <= n: singular covariance -> error
    assert not pf.validate_panel(R.iloc[:3]).ok
    # constant price -> zero variance -> error
    flat = R.assign(D=0.0)
    d = pf.validate_panel(flat)
    assert any("Zero variance" in e and "D" in e for e in d.errors)
    # exact linear combination -> singular -> error
    combo = R.assign(D=R["A"] * 0.5 + R["B"] * 0.5)
    assert any("singular" in e for e in pf.validate_panel(combo).errors)
    # near duplicate -> warning only
    rng = np.random.default_rng(3)
    dup = R.assign(D=R["A"] + rng.normal(0, 1e-5, len(R)))
    d = pf.validate_panel(dup)
    assert any("Nearly identical" in w for w in d.warnings)
    # short sample -> warning, not error
    d = pf.validate_panel(R.iloc[:100])
    assert d.ok and any("short sample" in w for w in d.warnings)
    # non-finite -> error
    bad = R.copy(); bad.iloc[5, 0] = np.inf
    assert not pf.validate_panel(bad).ok


def test_constant_benchmark_is_dropped_and_beta_refuses_it():
    px = _prices(cols=("A", "B"))
    px["BENCH"] = 100.0
    panel = pf.prepare_panel(px, ["A", "B"], "BENCH", None, {}, {}.get)
    assert panel.bench is None and any("zero variance" in n for n in panel.notes)
    R = px[["A", "B"]].pct_change().dropna()
    with pytest.raises(ValueError):
        op.beta_vs(R, px["BENCH"].pct_change().dropna())


def test_local_estimates_are_on_the_same_dates_as_the_base_ones():
    px = _prices(cols=("EU", "US"))
    rate = _rate(px).iloc[10:]                                      # rate starts later
    panel = pf.prepare_panel(px, ["EU", "US"], None, "EUR", {"EU": "EUR", "US": "USD"},
                             {"USDEUR=X": rate}.get)
    R_loc = px.pct_change().reindex(panel.R.index)
    assert np.allclose(panel.mu_local, R_loc.mean() * 252)
    assert np.isclose(panel.mu_local["EU"], panel.R["EU"].mean() * 252)


# --- 2. solver status, proven vs unproven infeasibility -------------------------------
@pytest.fixture
def est():
    R = _prices(n_days=800, cols=("A", "B", "C", "D")).pct_change().dropna()
    R["B"] += 0.0005
    return op.sample_estimates(R)


def test_converged_solution_reports_status_and_satisfies_constraints(est):
    mu, sigma = est
    mv = op.MeanVariance(mu, sigma, cons=op.Constraints(upper={t: 0.4 for t in mu.index}))
    w = mv.max_sharpe()
    s = mv.last_status
    assert s.converged and s.n_converged >= 1 and s.max_violation <= op.FEAS_TOL
    assert mv.violations(w) == {} or max(mv.violations(w).values()) <= op.FEAS_TOL


def test_feasible_but_not_converged_is_flagged(est, monkeypatch):
    mu, sigma = est
    real = op.minimize

    def no_success(*a, **k):
        res = real(*a, **k)
        res.success = False
        return res
    monkeypatch.setattr(op, "minimize", no_success)
    mv = op.MeanVariance(mu, sigma)
    w = mv.min_volatility()
    assert mv.last_status.status == "feasible" and "did not report convergence" \
        in mv.last_status.message
    assert abs(w.sum() - 1) < 1e-6


def test_numerical_failure_is_not_called_infeasible(est, monkeypatch):
    mu, sigma = est

    class Bad:                       # every start ends far from feasibility
        def __init__(self, x):
            self.x, self.success, self.fun = x, False, 0.0
    monkeypatch.setattr(op, "minimize", lambda f, x0, **k: Bad(np.full_like(x0, 5.0)))
    mv = op.MeanVariance(mu, sigma, cons=op.Constraints(vol_max=0.5))
    with pytest.raises(op.SolverError) as e:
        mv.min_volatility()
    assert not isinstance(e.value, op.InfeasibleError)
    assert "not a proof" in str(e.value)


def test_proven_infeasibility(est):
    mu, sigma = est
    mv = op.MeanVariance(mu, sigma, cons=op.Constraints(vol_max=0.001))
    with pytest.raises(op.InfeasibleError, match="lowest volatility"):
        mv.min_volatility()
    mv = op.MeanVariance(mu, sigma, cons=op.Constraints(ret_min=5.0))
    with pytest.raises(op.InfeasibleError, match="highest expected return"):
        mv.min_volatility()
    with pytest.raises(op.InfeasibleError, match="cannot sum"):
        op.MeanVariance(mu, sigma, cons=op.Constraints(upper={t: 0.1 for t in mu.index}))
    with pytest.raises(op.InfeasibleError, match="Gross exposure"):
        op.MeanVariance(mu, sigma, cons=op.Constraints(
            lower={t: -1 for t in mu.index}, gross_max=0.9))


def test_max_sharpe_undefined_states_the_best_return(est):
    mu, sigma = est
    mv = op.MeanVariance(mu, sigma, rf=10.0)
    with pytest.raises(op.ObjectiveNotApplicable, match="highest attainable") as e:
        mv.max_sharpe()
    assert "still defined" in str(e.value) and "this app does not maximise" in str(e.value)


def test_gross_exposure_uses_long_short_split_correctly(est):
    mu, sigma = est
    cons = op.Constraints(lower={t: -0.5 for t in mu.index}, upper={t: 1.0 for t in mu.index},
                          gross_max=1.3)
    mv = op.MeanVariance(mu, sigma, rf=0.0, cons=cons)
    w = mv.max_sharpe()
    longs, shorts = w[w > 0].sum(), -w[w < 0].sum()
    assert np.abs(w).sum() <= 1.3 + 1e-6
    assert longs <= (1.3 + 1) / 2 + 1e-6 and shorts <= (1.3 - 1) / 2 + 1e-6


def test_misaligned_or_non_finite_inputs_are_rejected(est):
    mu, sigma = est
    with pytest.raises(op.OptimizationError, match="not aligned"):
        op.MeanVariance(mu, sigma.drop(index="A", columns="A"))
    bad = mu.copy(); bad.iloc[0] = np.nan
    with pytest.raises(op.OptimizationError, match="NaN"):
        op.MeanVariance(bad, sigma)


# --- 8. frontier and risk ------------------------------------------------------------
def test_frontier_counts_points_not_computed(est, monkeypatch):
    mu, sigma = est
    mv = op.MeanVariance(mu, sigma)
    real = mv.min_volatility
    calls = {"n": 0}

    def flaky(target_return=None, **kw):
        if target_return is not None:
            calls["n"] += 1
            if calls["n"] % 3 == 0:
                raise op.SolverError("boom")
        return real(target_return, **kw)
    monkeypatch.setattr(mv, "min_volatility", flaky)
    f = mv.frontier(9)
    assert f.attrs["requested"] == 9 and f.attrs["failed"] == 3 and len(f) <= 6


def test_var_cvar_and_horizon_scaling():
    r = pd.Series(np.r_[np.full(80, 0.01), -0.01 * np.arange(1, 21)])   # 20 losses
    var, cvar, q = pf.var_cvar(r, 0.95)
    assert q == pytest.approx(r.quantile(0.05)) and var == -q > 0
    assert cvar == pytest.approx(-r[r <= q].mean()) and cvar >= var
    assert pf.scale_to_horizon(0.02, 4) == pytest.approx(0.04)
    assert pf.var_cvar(pd.Series(dtype=float)) is None


def test_comparison_checks():
    universe = ["A", "B", "C"]
    ok = pd.Series({"A": 0.5, "B": 0.5, "C": 0.0})
    assert pf.comparison_checks(ok, universe) == []
    half = pd.Series({"A": 0.25, "B": 0.25})
    assert any("sum to 50.00%" in m for m in pf.comparison_checks(half, universe))
    saved = {"A": 0.4, "B": 0.3, "X": 0.3}
    msgs = pf.comparison_checks(pd.Series({a: saved.get(a, 0) for a in universe}),
                                universe, saved)
    assert any("not in the current universe" in m and "X (30.00%)" in m for m in msgs)
    assert any("Not in the saved allocation" in m and "C" in m for m in msgs)
    assert any("sum to 70.00%" in m for m in msgs)


def test_changed_params():
    used = {"assets": ("A", "B"), "rf": 0.02, "bench": "X"}
    assert pf.changed_params(used, dict(used)) == []
    assert pf.changed_params(used, {**used, "rf": 0.03}) == ["risk-free rate"]


# === targeted review: tolerances, max Sharpe, alignment, missing prices ==============
class _Res:
    def __init__(self, x, success=True):
        self.x, self.success, self.fun = np.asarray(x, float), success, 0.0


def test_vol_cap_checked_in_volatility_units_not_variance(monkeypatch):
    """Cap 1.000%, solver answer at 1.002%: variance violation 4e-7 (< FEAS_TOL) but
    volatility violation 2e-5 (> FEAS_TOL) -> must not be accepted."""
    assert op.FEAS_TOL == 1e-6
    mu = pd.Series({"A": 0.05, "B": 0.04})
    sigma = pd.DataFrame([[0.01002 ** 2, 0.0], [0.0, 0.5 ** 2]], index=["A", "B"],
                         columns=["A", "B"])
    mv = op.MeanVariance(mu, sigma, cons=op.Constraints(vol_max=0.01))
    w_bad = np.array([1.0, 0.0])
    assert mv.vol(w_bad) == pytest.approx(0.01002)
    assert 0 < mv.vol(w_bad) ** 2 - 0.01 ** 2 <= op.FEAS_TOL          # passes in variance
    x_bad = w_bad                              # long only: the solver works on w directly
    monkeypatch.setattr(op, "minimize", lambda f, x0, **k: _Res(x_bad, True))
    with pytest.raises(op.OptimizationError):
        mv.min_volatility()
    assert mv._check(w_bad, mv._specs()) > op.FEAS_TOL
    assert mv.violations(w_bad)["max volatility"] == pytest.approx(2e-5)


def test_frontier_target_return_is_checked_in_return_units(monkeypatch):
    mu = pd.Series({"A": 0.10, "B": 0.02})
    sigma = pd.DataFrame(np.diag([0.04, 0.01]), index=["A", "B"], columns=["A", "B"])
    mv = op.MeanVariance(mu, sigma)
    w = np.array([0.5, 0.5])                                           # return 6%
    assert mv._check(w, [mv._target_spec(0.06)]) <= op.FEAS_TOL
    assert mv._check(w, [mv._target_spec(0.0601)]) > op.FEAS_TOL      # 1e-4 short
    monkeypatch.setattr(op, "minimize", lambda f, x0, **k: _Res(w, True))
    with pytest.raises(op.OptimizationError):
        mv.min_volatility(target_return=0.0601)
    assert mv.ret(mv.min_volatility(target_return=0.06)) == pytest.approx(0.06)


def test_max_sharpe_with_unconverged_max_return_concludes_nothing(est, monkeypatch):
    mu, sigma = est
    real = op.minimize

    def no_success(*a, **k):
        res = real(*a, **k)
        res.success = False
        return res
    monkeypatch.setattr(op, "minimize", no_success)
    # the max return is a linear programme now: HiGHS proves it even if SLSQP fails
    mv = op.MeanVariance(mu, sigma, rf=10.0)
    with pytest.raises(op.ObjectiveNotApplicable):
        mv.max_sharpe()
    # LP not solved (numerical status) and SLSQP not converged: nothing is concluded
    from types import SimpleNamespace
    monkeypatch.setattr(op.MeanVariance, "_lp", lambda self, *a, **k: SimpleNamespace(
        status=4, x=None, message="numerical difficulties"))
    mv = op.MeanVariance(mu, sigma, rf=10.0)
    with pytest.raises(op.SolverError) as e:
        mv.max_sharpe()
    assert not isinstance(e.value, op.ObjectiveNotApplicable)
    assert "cannot be said" in str(e.value)


def test_excluded_benchmark_does_not_shorten_the_sample():
    px = _prices(cols=("EU1", "EU2", "BENCH"))
    px.loc[px.index[:200], "BENCH"] = np.nan                          # bench starts late
    panel = pf.prepare_panel(px, ["EU1", "EU2"], "BENCH", "EUR",
                             {"EU1": "EUR", "EU2": "EUR", "BENCH": "JPY"}, {}.get)
    assert panel.bench is None and "BENCH" in panel.excluded
    assert panel.R.index[0] == px.index[1]                             # full sample kept
    # the same benchmark, usable -> it limits the sample, and the app says so
    kept = pf.prepare_panel(px, ["EU1", "EU2"], "BENCH", None, {}, {}.get)
    assert kept.bench == "BENCH" and kept.R.index[0] > px.index[200]
    assert any("starts on" in n and "BENCH" in n for n in kept.notes)


def test_fx_rate_with_partial_or_no_coverage():
    px = _prices(cols=("EU", "US", "US2"))
    ccy = {"EU": "EUR", "US": "USD", "US2": "USD"}
    partial = _rate(px).iloc[150:]                                     # starts mid-period
    panel = pf.prepare_panel(px, ["EU", "US", "US2"], None, "EUR", ccy,
                             {"USDEUR=X": partial}.get)
    assert panel.R.index[0] > partial.index[0] - pd.Timedelta(days=1)
    assert any("starts on" in n and "FX rate USDEUR=X" in n for n in panel.notes)
    # a rate ending long before the period: no date in common -> excluded, rest works
    old_idx = pd.bdate_range("2010-01-01", periods=100)
    stale = pd.Series(0.9, index=old_idx)
    panel = pf.prepare_panel(px, ["EU", "US", "US2"], None, "EUR",
                             {"EU": "EUR", "US": "USD", "US2": "EUR"},
                             {"USDEUR=X": stale}.get)
    assert panel.assets == ["EU", "US2"] and "no date in common" in panel.excluded["US"]
    assert len(panel.R) == len(px) - 1                                 # sample not shortened


def test_internal_missing_price_is_not_a_zero_return():
    px = _prices(cols=("A", "B"))
    gap = px.index[50]
    px.loc[gap, "A"] = np.nan
    panel = pf.prepare_panel(px, ["A", "B"], None, None, {}, {}.get)
    assert gap not in panel.R.index                                    # date dropped for all
    nxt = px.index[51]
    expected = px.loc[nxt, "A"] / px.loc[px.index[49], "A"] - 1        # spans the gap
    assert panel.R.loc[nxt, "A"] == pytest.approx(expected) and panel.R.loc[nxt, "A"] != 0
    assert any("1 date(s)" in i and "A: 1" in i for i in panel.info)
    # and returns_panel itself never pads a missing price
    r = op.returns_panel(px[["A"]])
    assert gap not in r.index and px.index[51] not in r.index and not (r["A"] == 0).any()


def test_sqrt_time_documented_as_approximation():
    doc = pf.scale_to_horizon.__doc__
    assert "APPROXIMATION" in doc and "NORMAL" in doc and "Independence alone" in doc


# === objectives, cash, risk decomposition, VaR (new optimizer) ==========================
def test_target_return_and_target_volatility(est):
    mu, sigma = est
    mv = op.MeanVariance(mu, sigma)
    lo, hi = mv.ret(mv.min_volatility()), mv.ret(mv.max_return())
    k = (lo + hi) / 2
    w = mv.target_return(k)
    assert mv.ret(w) == pytest.approx(k, abs=1e-5)
    v = mv.vol(w)
    w2 = mv.target_volatility(v)                      # the same efficient point
    assert mv.vol(w2) <= v + 1e-6 and mv.ret(w2) == pytest.approx(k, abs=1e-4)


def test_risk_parity_equal_and_custom_budgets(est):
    mu, sigma = est
    mv = op.MeanVariance(mu, sigma)
    rc = op.risk_contributions(mv.risk_parity(), sigma)
    assert np.allclose(rc["Share of risk"], 0.25, atol=1e-4)
    assert rc["Risk contribution"].sum() == pytest.approx(mv.vol(rc["Weight"].to_numpy()))
    b = {"A": 4, "B": 2, "C": 1, "D": 1}
    rc = op.risk_contributions(mv.risk_parity(b), sigma)
    assert np.allclose(rc["Share of risk"], [0.5, 0.25, 0.125, 0.125], atol=1e-4)
    # with a cap the budgets cannot be met: the weights still satisfy the cap
    cap = op.MeanVariance(mu, sigma, cons=op.Constraints(upper={"A": 0.1}))
    w = cap.risk_parity(b)
    assert w[0] <= 0.1 + 1e-6
    with pytest.raises(op.ObjectiveNotApplicable):
        op.MeanVariance(mu, sigma, cons=op.Constraints(lower={t: -0.2 for t in mu.index})
                        ).risk_parity()


def test_group_caps(est):
    mu, sigma = est
    cons = op.Constraints(groups={"G1": (["A", "B"], 0.25)})
    mv = op.MeanVariance(mu, sigma, cons=cons)
    w = mv.max_sharpe()
    assert w[:2].sum() <= 0.25 + 1e-6
    assert mv.violations(w).get("max weight G1", 0.0) <= op.FEAS_TOL


def test_cash_translates_combined_limits(est):
    mu, sigma = est
    rf, cash = 0.02, 0.4
    cons = op.Constraints(vol_max=0.06)
    w, status, mv = pf.optimize(mu, sigma, rf, cons, "Max Sharpe ratio", cash=cash)
    m = pf.combined_metrics(w, mu, sigma, rf, cash)
    assert m["Volatility"] <= 0.06 + 1e-6                          # limit on the combination
    assert m["Volatility"] == pytest.approx((1 - cash) * mv.vol(w.to_numpy()))
    mv0 = op.MeanVariance(mu, sigma)
    k_r = (mv0.ret(mv0.min_volatility()) + mv0.ret(mv0.max_return())) / 2   # efficient
    target = (1 - cash) * k_r + cash * rf                                    # combined
    w, _, _ = pf.optimize(mu, sigma, rf, op.Constraints(), "Target return", target=target,
                          cash=cash)
    assert pf.combined_metrics(w, mu, sigma, rf, cash)["Expected return"] == \
        pytest.approx(target, abs=1e-5)
    w, _, _ = pf.optimize(mu, sigma, rf, op.Constraints(), "Target volatility", target=0.05,
                          cash=cash)
    assert pf.combined_metrics(w, mu, sigma, rf, cash)["Volatility"] <= 0.05 + 1e-6


def test_negative_risk_contribution_is_possible():
    sigma = pd.DataFrame([[0.04, -0.03], [-0.03, 0.09]], index=["A", "B"], columns=["A", "B"])
    rc = op.risk_contributions(pd.Series({"A": 0.9, "B": 0.1}), sigma)
    assert rc.loc["B", "Risk contribution"] < 0
    assert rc["Risk contribution"].sum() == pytest.approx(
        np.sqrt(np.array([0.9, 0.1]) @ sigma.to_numpy() @ np.array([0.9, 0.1])))


def test_var_report_methods_and_horizons():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0.0003, 0.01, 2000))
    h = pf.var_report(r, 0.95)
    p = pf.var_report(r, 0.95, method="parametric")
    assert h.cvar >= h.var > 0 and p.cvar >= p.var > 0
    assert p.var == pytest.approx(-(r.mean() - 1.6448536 * r.std()), rel=1e-4)
    o = pf.var_report(r, 0.95, horizon=10, horizon_method="overlapping")
    assert o.n_obs == len(r) - 9 and o.n_independent == 200
    s = pf.var_report(r, 0.95, horizon=10, horizon_method="sqrt")
    assert s.var == pytest.approx(h.var * np.sqrt(10)) and any("approximation" in n for n in s.notes)
    short = pf.var_report(r.iloc[:300], 0.95, horizon=20)
    assert any("non-overlapping" in n for n in short.notes)


def test_validation_depends_on_the_covariance_estimator():
    R = _prices(n_days=6, cols=("A", "B", "C", "D", "E", "F", "G")).pct_change().dropna()
    assert not pf.validate_panel(R, cov_method="sample").ok          # T <= n
    lw, _ = __import__("estimators").ledoit_wolf_cc(R)
    d = pf.validate_panel(R, lw, cov_method="ledoit_wolf")
    assert d.ok and any("shrinkage" in w for w in d.warnings)


def test_window_assets_and_fingerprint():
    px = _prices(n_days=600, cols=("A", "B"))
    px.loc[px.index[:300], "B"] = np.nan
    kept, out = pf.window_assets(px, ["A", "B"], px.index[0], px.index[-1])
    assert kept == ["A"] and "starts" in out["B"]
    R = px[["A"]].pct_change().dropna()
    assert pf.fingerprint(R) == pf.fingerprint(R.copy()) != pf.fingerprint(R * 1.0001)


# --- weekly returns ----------------------------------------------------------------------------
def test_weekly_returns_rule():
    idx = pd.bdate_range("2024-01-01", "2024-02-14")              # ends on a Wednesday
    px = pd.DataFrame({"A": np.arange(len(idx), dtype=float) + 100,
                       "B": np.linspace(50, 60, len(idx))}, index=idx)
    px = px.drop(pd.Timestamp("2024-01-19"))                    # Friday holiday
    px.loc[pd.Timestamp("2024-01-25"), "B"] = np.nan            # not a common date
    W = pf.weekly_returns(px)
    ends = list(W.index)
    assert pd.Timestamp("2024-01-18") in ends                   # Thursday replaces the Friday
    assert ends[-1] == pd.Timestamp("2024-02-09")               # incomplete last week dropped
    assert all(d.weekday() == 4 for d in ends if d != pd.Timestamp("2024-01-18"))
    p = px.dropna()
    assert W.loc["2024-01-18", "A"] == pytest.approx(p.loc["2024-01-18", "A"]
                                                    / p.loc["2024-01-12", "A"] - 1)


def test_weekly_returns_use_no_later_price():
    px = _prices(300)
    D = px.index[200]
    full = pf.weekly_returns(px)
    cut = pf.weekly_returns(px.loc[:D])
    pd.testing.assert_frame_equal(cut, full.loc[cut.index])
    assert cut.index[-1] <= D


def test_fingerprint_does_not_depend_on_the_datetime_resolution():
    R = _prices(50).pct_change().dropna()
    R_ms = R.copy()
    R_ms.index = R_ms.index.as_unit("ms")             # what the parquet cache returns
    assert pf.fingerprint(R) == pf.fingerprint(R_ms)
    R2 = R.copy()
    R2.iloc[3, 0] += 1e-12
    assert pf.fingerprint(R2) != pf.fingerprint(R)
