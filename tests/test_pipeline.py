"""pipeline.py: causal signals of the app backtest (r_f, beta, warm start),
stability with every constraint, and the reloadable snapshot (offline replay).

All data here are SYNTHETIC (generated below or by the fake Yahoo of
conftest.py): these tests check mechanics, not market results."""
import datetime as dt
import json
import shutil

import numpy as np
import pandas as pd
import pytest

import analyses
import backtest as bt
import cache_store as cs
import optimizer as op
import pipeline as pl
import rates
import replay


# --- a synthetic data source ----------------------------------------------------------------
class DictSource:
    def __init__(self, frames, metas, quotes=None, fxs=None):
        self.frames, self.metas = frames, metas
        self.quotes, self.fxs = quotes or {}, fxs or {}

    def frame(self, t):
        return self.frames.get(t)

    def failure(self, t):
        return "not in the test data"

    def fx(self, s):
        return self.fxs.get(s)

    def rate_quotes(self, k):
        q = self.quotes.get(k)
        return (q, "test") if q is not None else (None, "missing")

    def meta(self, t):
        return self.metas[t]


def make_source(seed=0, start="2012-01-02", end="2024-12-31", bench_from=None):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)
    m = rng.normal(0.0003, 0.009, len(idx))                     # market factor
    frames, metas = {}, {}
    for i, (t, beta) in enumerate((("A", 0.6), ("B", 0.9), ("C", 1.2), ("D", 1.5))):
        r = 0.0001 * (i + 1) + beta * m + rng.normal(0, 0.008, len(idx))
        px = pd.Series(50 * np.exp(np.cumsum(r)), index=idx)
        frames[t] = pd.DataFrame({"Close": px, "Adj Close": px})
        metas[t] = {"currency": "EUR", "type": "Stock", "name": t, "sector": None}
    b = pd.Series(100 * np.exp(np.cumsum(m)), index=idx)
    if bench_from is not None:
        b[b.index < pd.Timestamp(bench_from)] = np.nan
    frames["BENCH"] = pd.DataFrame({"Close": b.dropna()})
    metas["BENCH"] = {"currency": "EUR", "type": "Index", "name": "Test index", "sector": None}
    q_idx = pd.bdate_range("2019-10-01", end)                   # starts like the €STR
    quotes = {"ESTR": pd.Series(np.linspace(-0.5, 3.5, len(q_idx)), index=q_idx)}
    return DictSource(frames, metas, quotes)


def params(**kw):
    p = {"assets": ("A", "B", "C", "D"), "bench": "BENCH", "bench_asset": False, "base": "EUR",
         "start": dt.date(2020, 1, 1), "end": dt.date(2024, 12, 31), "price_col": "Adj Close",
         "mean": "historical", "cov": "sample", "cov_freq": "daily", "shrink": None,
         "half_life": None, "rf_src": "Automatic (base currency)", "rf_series": "ESTR",
         "rf_rule": "latest", "rf_years": None, "rf_manual": 0.01}
    p.update(kw)
    return p


def opt(cons=None, objective="Max Sharpe ratio", cash=0.0):
    tick = ["A", "B", "C", "D"]
    cons = cons or op.Constraints(lower={t: 0.0 for t in tick}, upper={t: 1.0 for t in tick})
    return {"objective": objective, "target": None, "budgets": None, "cons": cons,
            "cash": cash, "allow_short": False}


BT = {"start": "2019-01-02", "end": "2024-12-31", "window_years": 3.0, "freq": "quarterly",
      "cost_rate": 0.001}


def run_all(src, p=None, o=None, b=None):
    mk = pl.estimate(p or params(), src, ["A", "B", "C", "D"])
    res = pl.optimize(mk, o or opt())
    return mk, res, pl.backtest(mk, res, {**BT, **(b or {})}, src)


# --- estimation -----------------------------------------------------------------------------
def test_estimate_records_methods_frequency_and_index_type():
    src = make_source()
    mk = pl.estimate(params(mean="bayes_stein", cov_freq="weekly"), src, ["A", "B", "C", "D"])
    e = mk["est"]
    assert e.mean_method == "bayes_stein" and 0 < e.mean_intensity < 1
    assert e.cov_freq == "weekly" and e.n_obs_cov < e.n_obs_mu / 4
    assert "×52" in e.describe() and "minimum-variance" in e.describe()
    assert mk["bench_type"].startswith("unknown")              # an index level
    assert any("miss its dividends" in n for n in mk["notes"])


def test_historical_sharpe_uses_the_rate_of_each_date():
    src = make_source()
    mk = pl.estimate(params(start=dt.date(2018, 1, 1)), src, ["A", "B", "C", "D"])
    rfh = mk["rf_hist"]
    # before the series: manual fallback, reported; after: rate known the day before
    assert "2018-01-03" in mk["rf_hist_note"] and "manual rate" in mk["rf_hist_note"]
    d = pd.Timestamp("2022-06-15")
    q = rates.effective_series("ESTR", src.quotes["ESTR"])
    prev = rfh.index[rfh.index.get_loc(d) - 1]
    days = (d - prev).days
    assert rfh[d] == pytest.approx((1 + q[prev]) ** (days / 365) - 1)
    ex = mk["panel"].R["A"] - rfh.reindex(mk["panel"].R.index)
    assert mk["hist_sharpe"]["A"] == pytest.approx(ex.mean() / ex.std() * np.sqrt(252))


# --- backtest: causality, warm start, beta ---------------------------------------------------
def test_app_backtest_is_causal_in_prices_and_rates():
    D = pd.Timestamp("2022-03-31")
    src = make_source()
    mk, res, r1 = run_all(src)
    # change every price and rate AFTER D
    alt = make_source()
    for t, f in alt.frames.items():
        alt.frames[t] = f.mul(np.where(f.index <= D, 1.0, 1.7), axis=0)
    q = alt.quotes["ESTR"]
    alt.quotes["ESTR"] = q.where(q.index <= D, q + 5.0)
    mk2 = pl.estimate(params(), alt, ["A", "B", "C", "D"])
    r2 = pl.backtest(mk2, res, BT, alt)       # same strategy settings
    pd.testing.assert_frame_equal(r1.values.loc[:D], r2.values.loc[:D])
    w1 = r1.weights.loc[:D]
    pd.testing.assert_frame_equal(w1, r2.weights.loc[:D])
    o1 = r1.trades[pd.to_datetime(r1.trades["Execution date"]) <= D]
    o2 = r2.trades[pd.to_datetime(r2.trades["Execution date"]) <= D]
    pd.testing.assert_frame_equal(o1.reset_index(drop=True), o2.reset_index(drop=True))


def test_first_signal_does_not_depend_on_the_end_of_period_weights():
    src = make_source()
    mk, res, r1 = run_all(src)
    res2 = {**res, "weights": pd.Series([0.97, 0.01, 0.01, 0.01], index=res["weights"].index)}
    r2 = pl.backtest(mk, res2, BT, src)
    pd.testing.assert_frame_equal(r1.weights, r2.weights)
    pd.testing.assert_frame_equal(r1.values, r2.values)


def test_rate_in_signal_uses_quotes_before_the_date_and_the_window():
    q = make_source().quotes["ESTR"]
    d = pd.Timestamp("2023-06-30")
    r_latest, note = rates.rate_at(d, "ESTR", q, "latest", 1.0, None, 0.01)
    expect = rates.effective_to_arithmetic(
        rates.to_effective(q[q.index < d].iloc[-1], "overnight_act360"))
    assert note is None and r_latest == pytest.approx(expect)
    ws = pd.Timestamp("2021-01-04")
    r_period, _ = rates.rate_at(d, "ESTR", q, "period", 1.0, ws, 0.01)
    win = q[(q.index >= ws) & (q.index < d)]
    eff = rates.to_effective(win.to_numpy(), "overnight_act360").mean()
    assert r_period == pytest.approx(rates.effective_to_arithmetic(eff))
    # before the series: manual fallback, explicit note, never the end-of-analysis rate
    r_old, note = rates.rate_at(pd.Timestamp("2018-03-30"), "ESTR", q, "latest", 1.0, None,
                                0.01)
    assert r_old == pytest.approx(rates.effective_to_arithmetic(0.01)) and "2018-03-30" in note


def test_backtest_reports_the_pre_series_gap():
    src = make_source()
    _, _, r = run_all(src)
    text = " ".join(r.notes)
    assert "manual rate" in text and "Cash return" in text and "signal(s)" in text


def test_beta_constraint_is_applied_in_every_signal():
    src = make_source()
    tick = ["A", "B", "C", "D"]
    cons = op.Constraints(lower={t: 0.0 for t in tick}, upper={t: 1.0 for t in tick},
                          beta_min=0.95, beta_max=1.05)
    mk, res, r = run_all(src, o=opt(cons))
    assert r.events.empty or not r.events["Strategy"].eq("Strategy").any()
    assert r.settings["beta_in_signal"]
    conv, bench = pl.base_prices(mk, src)
    s = bt.Settings(pd.Timestamp(BT["start"]), pd.Timestamp(BT["end"]), 3.0)
    for d, w in r.weights.iterrows():          # beta of the target in its own window
        uni, w_start = bt.window_universe(conv, d, s)
        win = conv.loc[(conv.index >= w_start) & (conv.index <= d), uni].dropna()
        bwin = bench[(bench.index >= win.index[0]) & (bench.index <= d)]
        e, betas = pl.window_estimates(win, bwin, mk["params"], True)
        b = float(betas.reindex(w.index).fillna(0) @ w)
        assert 0.95 - 1e-6 <= b <= 1.05 + 1e-6, (d, b)


def test_window_estimates_needs_the_benchmark_for_beta():
    src = make_source()
    px = pd.DataFrame({t: src.frames[t]["Close"] for t in "ABCD"}).loc["2022":"2023"]
    with pytest.raises(ValueError, match="no benchmark price"):
        pl.window_estimates(px, None, params(), True)
    short = src.frames["BENCH"]["Close"].loc["2023-11":"2023"]        # ~43 returns < 60
    with pytest.raises(ValueError, match="beta constraint not evaluable: .* daily returns"):
        pl.window_estimates(px, short, params(), True)
    e, betas = pl.window_estimates(px, None, params(), False)     # beta off: not needed
    assert betas is None and e.n_obs_mu == len(px) - 1


def test_beta_not_evaluable_fails_the_signal_with_the_reason():
    src = make_source(bench_from="2021-06-01")     # no benchmark in the early windows
    tick = ["A", "B", "C", "D"]
    cons = op.Constraints(lower={t: 0.0 for t in tick}, upper={t: 1.0 for t in tick},
                          beta_min=0.9, beta_max=1.1)
    mk = pl.estimate(params(start=dt.date(2021, 7, 1)), src, tick)
    res = pl.optimize(mk, opt(cons))
    r = pl.backtest(mk, res, BT, src)
    ev = r.events[r.events["Strategy"] == "Strategy"]
    assert len(ev) and ev["Event"].str.contains("beta constraint not evaluable").all()
    # equal weight is not affected (no strategy constraints)
    assert not r.events["Strategy"].eq("Equal weight").any()


def test_stability_keeps_the_beta_constraint_or_says_not_computable():
    src = make_source()
    tick = ["A", "B", "C", "D"]
    cons = op.Constraints(lower={t: 0.0 for t in tick}, upper={t: 1.0 for t in tick},
                          beta_min=0.9, beta_max=1.1)
    mk = pl.estimate(params(), src, tick)
    res = pl.optimize(mk, opt(cons))
    s = pl.stability(mk, res, [1, 3], ["sample"], src)
    info = s["info"].set_index("Calculation")
    for name in ("1y · Sample covariance", "3y · Sample covariance"):
        assert info.loc[name, "Status"] in ("converged", "feasible")
        assert "beta included" in info.loc[name, "Constraints"]
        w = s["weights"][name] / 100
        win = mk["prices_raw"].loc[info.loc[name, "Period"].split(" → ")[0]:]
        _, betas = pl.window_estimates(win[tick].dropna(), win["BENCH"], mk["params"], True)
        assert 0.9 - 1e-6 <= float(betas.reindex(w.index).fillna(0) @ w) <= 1.1 + 1e-6
    # benchmark unusable in the windows (flat: zero variance) -> not computable, never dropped
    mk2 = {**mk, "prices_raw": mk["prices_raw"].copy()}
    mk2["prices_raw"].loc["2021-06-01":, "BENCH"] = 100.0
    s2 = pl.stability(mk2, res, [1, 3], ["sample"], src)
    assert s2["info"]["Status"].str.startswith("not computable").all()
    assert list(s2["weights"].columns) == ["Current analysis"]


def test_turnover_options_off_equal_the_plain_engine():
    src = make_source()
    _, _, r1 = run_all(src)
    _, _, r2 = run_all(src, b={"rebalance_threshold": None, "max_turnover": None})
    pd.testing.assert_frame_equal(r1.values, r2.values)
    _, _, r3 = run_all(src, b={"max_turnover": 0.05})
    exe = r3.trades[(r3.trades["Strategy"] == "Strategy")
                    & r3.trades["Status"].str.startswith("executed")]
    assert (exe["Turnover"].iloc[1:] <= 0.05 + 1e-9).all()


# --- snapshot: save, reload offline, replay ---------------------------------------------------
@pytest.fixture
def offline_world(yahoo, tmp_path, monkeypatch):
    """Analysis computed on the fake Yahoo cache, then the cache is removed and
    every network access raises."""
    monkeypatch.setenv("OHLCV_PORTFOLIOS_DIR", str(tmp_path / "portfolios"))
    src = pl.Recorder(pl.CacheSource())
    tick = ["AAPL", "MSFT", "ENI.MI", "UNI.MI"]
    p = params(assets=tuple(sorted(tick)), bench="^892400-USD-STRD",
               start=dt.date(2019, 1, 1), end=dt.date(2024, 6, 28), cov_freq="weekly",
               mean="shrink", shrink=0.4)
    mk = pl.estimate(p, src, tick)
    cons = op.Constraints(lower={t: 0.0 for t in tick}, upper={t: 0.6 for t in tick})
    o = {**opt(cons), "objective": "Min volatility"}     # defined whatever the synthetic μ
    res = pl.optimize(mk, o)
    r = pl.backtest(mk, res, {**BT, "start": "2021-01-04", "end": "2024-06-28"}, src)
    rep = {"weights": {k: float(v) for k, v in res["weights"].items()}, "objective": o["objective"],
           "objective_target": None, "risk_budgets": None, "cash_share": 0.0,
           "inputs": {k: (str(v) if isinstance(v, dt.date) else v) for k, v in p.items()},
           "assets_requested": tick, "constraints_json": pl.cons_to_json(cons),
           "data_fingerprint": __import__("portfolio").fingerprint(mk["panel"].R),
           "backtest": {"metrics": r.metrics.to_dict(), "settings": pl.jsonable(r.settings),
                        "orders": pl.jsonable(r.trades.to_dict(orient="records"))}}
    stem = replay.save("round trip", json.loads(json.dumps(rep, default=str)), src)
    # no cache, no network from here on
    empty = tmp_path / "empty_cache"
    empty.mkdir()
    monkeypatch.setattr(cs, "CACHE_DIR", empty)

    def boom(*a, **k):
        raise AssertionError("network access during an offline replay")
    monkeypatch.setattr(cs.yf, "download", boom)
    monkeypatch.setattr(rates, "ecb_download", boom)
    shutil.rmtree(tmp_path / "cache", ignore_errors=True)
    return stem


def test_snapshot_round_trip_offline(offline_world):
    rep = analyses.load_allocation(offline_world)
    assert rep["snapshot"]["schema"] == replay.SNAPSHOT_SCHEMA
    assert replay.missing_inputs(rep) == []
    src = replay.load_source(rep, offline_world)
    out = replay.replay(rep, src)
    chk = replay.compare(rep, out)
    assert chk["OK"].all(), chk.to_string()
    assert len(chk) == 4


def test_snapshot_detects_a_modified_file(offline_world):
    rep = analyses.load_allocation(offline_world)
    path = analyses.portfolios_dir() / rep["snapshot"]["file"]
    long = pd.read_parquet(path)
    long.loc[long.index[100], "value"] *= 1.01
    long.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="fingerprint"):
        replay.load_source(rep, offline_world)


def test_delete_removes_the_snapshot(offline_world):
    path = analyses.portfolios_dir() / f"{offline_world}.snapshot.parquet"
    assert path.exists()
    analyses.delete_allocation(offline_world)
    assert not path.exists()


def test_old_analysis_lists_missing_inputs(tmp_path, monkeypatch):
    monkeypatch.setenv("OHLCV_PORTFOLIOS_DIR", str(tmp_path))
    old = {"weights": {"ENI.MI": 0.2, "KO": 0.8}, "expected_return": 0.3, "volatility": 0.16,
           "sharpe": 1.7, "objective": "Max Sharpe ratio", "market_neutral": False,
           "risk_free_rate": 0.04, "price_column": "Adj Close", "benchmark": "^892400-USD-STRD",
           "max_weight": 1.0, "constraints": ["Fully invested"], "name": "try_1",
           "saved_at": "2026-11-29 21:43:33"}           # the fields of portfolios/try_1.json
    (tmp_path / "try_1.json").write_text(json.dumps(old))
    rep = analyses.load_allocation("try_1")
    miss = replay.missing_inputs(rep)
    assert any("snapshot" in m for m in miss) and any("estimation inputs" in m for m in miss)
    assert any("constraints" in m for m in miss)
    with pytest.raises(FileNotFoundError):
        replay.load_source(rep, "try_1")
