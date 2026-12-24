"""
Regressions of the final stability audit: capital market line bounds from a
single source, short borrow cost in VaR returns, results invalidated when the
data change, daily schedule including weekends, user instruments in the daily
update, corrections with the same last date, custom and series risk-free rates.
"""
import datetime as dt
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from test_tab_markowitz import app, calculate, ready  # noqa: F401  (fixture and helpers)

from app import tab_markowitz as ot
from data import cache_store as cs
from data import market_update as mu
from engine import constraints as cn
from engine import frontier as fr
from engine import rates


def _sample(n=4, seed=3):
    rng = np.random.default_rng(seed)
    names = [f"T{i}" for i in range(n)]
    R = pd.DataFrame(rng.normal(0.0005, 0.01, (600, n)), columns=names)
    return R, *fr.estimate(R)


@pytest.mark.parametrize("limits", [None, "gross", "caps"])
def test_chart_capital_market_line_uses_cml_bounds(limits):
    _, mu_, S = _sample()
    lim = {None: None,
           "gross": cn.make(4, -0.2, 1.0, gross=1.5, allow_short=True),
           "caps": cn.make(4, 0.0, 0.6)}[limits]
    front = fr.compute_frontier(mu_, S, rf=0.0, limits=lim)
    cml = ot.chart_frames(front, 0, {})[3]
    a_max, t_vol, t_ret = fr.cml_bounds(front)
    end = fr.cml_point(front, a_max)
    assert cml["Volatility"].tolist() == pytest.approx([0.0, t_vol, end.vol])
    assert cml["Return"].tolist() == pytest.approx([front.rf, t_ret, end.ret])
    if limits == "gross":
        assert a_max == 1.0 and cml["Volatility"].iloc[-1] == pytest.approx(t_vol)


def test_var_returns_include_the_short_borrow_cost_once():
    R = pd.DataFrame({"A": [0.01, -0.02, 0.005], "B": [0.0, 0.01, -0.01]})
    p = SimpleNamespace(weights=pd.Series({"A": 1.3, "B": -0.3}), cash=0.0)
    base = ot.portfolio_daily_returns(R, p, 0.02)
    cost = ot.portfolio_daily_returns(R, p, 0.02, borrow_cost=0.05)
    assert (base - cost).to_numpy() == pytest.approx(np.full(3, 0.05 * 0.3 / 252))
    long_only = SimpleNamespace(weights=pd.Series({"A": 0.5, "B": 0.5}), cash=0.0)
    assert ot.portfolio_daily_returns(R, long_only, 0.02, 0.05).equals(
        ot.portfolio_daily_returns(R, long_only, 0.02))            # no short: no cost
    # returns come from Adjusted Close only: same as R @ w, no dividend added
    assert base.to_numpy() == pytest.approx(R.to_numpy() @ np.array([1.3, -0.3]))


def test_result_discarded_when_cached_prices_change(app, yahoo):  # noqa: F811
    calculate(ready(app))
    res = app.session_state["mk_frontier"]
    assert {"AAPL", "MSFT", "ENI.MI", "ESTR"} <= set(res["deps"])
    assert {"USDEUR=X", "EURUSD=X"} & set(res["deps"])
    app.run()
    assert "mk_frontier" in app.session_state                       # nothing changed: kept
    df, meta = cs.load_cache("AAPL")
    df.iloc[5, df.columns.get_loc("Adj Close")] *= 1.01             # a past value corrected,
    cs.save_cache("AAPL", df, meta)                                  # same last date
    app.run()
    assert "mk_frontier" not in app.session_state
    assert any("changed since the calculation" in i.value for i in app.info)


def test_fingerprint_reads_file_metadata_only(yahoo, monkeypatch):
    cs.get_data("AAPL")
    fp = cs.fingerprint(["AAPL", "NOPE"])
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **k: pytest.fail("history read"))
    assert cs.fingerprint(["NOPE", "AAPL"]) == fp
    cs.set_user_info("AAPL", name="Renamed")                         # a label: not relevant
    assert cs.fingerprint(["AAPL", "NOPE"]) == fp
    cs.set_user_info("AAPL", currency="EUR")                         # the currency: relevant
    assert cs.fingerprint(["AAPL", "NOPE"]) != fp


def test_seed_correction_with_the_same_last_date_wins(tmp_path, yahoo, monkeypatch):
    cs.get_data("AAPL", extras=True)
    local = cs.load_cache("AAPL")[0]
    seed = tmp_path / "seed"
    seed.mkdir()
    monkeypatch.setattr(cs, "SEED_DIR", seed)
    monkeypatch.delenv("OHLCV_NO_SEED", raising=False)
    fixed = local.copy()
    fixed.iloc[10, fixed.columns.get_loc("Adj Close")] *= 0.98       # corrected past value
    monkeypatch.setattr(cs, "CACHE_DIR", seed)
    cs.save_cache("AAPL", fixed, {})                                 # the seed, saved later
    monkeypatch.setattr(cs, "CACHE_DIR", tmp_path)
    assert cs._read_paths("AAPL")[0].parent == seed
    got = cs.load_cache("AAPL")[0]
    assert got["Adj Close"].iloc[10] == pytest.approx(fixed["Adj Close"].iloc[10])
    cs.save_cache("AAPL", local, {})                                 # local saved after it
    assert cs._read_paths("AAPL")[0].parent == tmp_path


def test_daily_schedule_includes_weekends_without_requests(yahoo):
    sun = dt.datetime(2026, 12, 6, 18, 20, tzinfo=mu.ROME)
    assert mu.is_due(sun, None)
    assert not mu.is_due(sun, {"started": "2026-12-06T18:16:00+01:00", "status": "ok"})
    failed = {"started": "2026-12-06T18:16:00+01:00", "status": "failed"}
    assert not mu.is_due(sun, failed)                     # a failed run waits an hour
    assert mu.is_due(sun + dt.timedelta(hours=1), failed)
    cs.get_data("AAPL", extras=True)                      # up to the last completed session
    rows = len(cs.load_cache("AAPL")[0])
    yahoo.calls.clear()
    st = mu.update(["AAPL"], pause=0, sleep=lambda s: None)
    assert st["unchanged"] == ["AAPL"] and not yahoo.calls          # closed market: no request
    assert len(cs.load_cache("AAPL")[0]) == rows                    # no artificial observation


def test_user_instruments_are_in_the_daily_update(yahoo, tmp_path):
    cs.get_data("MSFT")                                              # added by the user
    imp = cs.load_cache("MSFT")[0]
    cs.save_cache("MYCSV", imp, {"imported": True})                  # a CSV import
    extra = tmp_path / "extra.txt"
    extra.write_text("# comment\nACWI  # world ETF\n\nMSFT\n")
    lst = mu.tickers_to_update(extra)
    assert "MSFT" in lst and "ACWI" in lst and "MYCSV" not in lst
    assert lst.count("MSFT") == 1 and not any(t.startswith("#") for t in lst)
    ship = cs.SEED_DIR / mu.EXTRA_NAME if cs.SEED_DIR else None
    if ship is not None and ship.exists():                           # shipped file: symbols only
        assert all(line.startswith("#") or not line.strip()
                   for line in ship.read_text().splitlines())


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0, -1.5])
def test_custom_rate_must_be_finite_and_above_minus_100(bad):
    with pytest.raises(ValueError):
        rates.manual(bad)
    r, txt = fr.risk_free_of(fr.CUSTOM_RF, "EUR", "2024-01-01", bad)
    assert r is None and "finite" in txt
    assert fr.risk_free_of(fr.CUSTOM_RF, "EUR", "2024-01-01", -0.5)[0] is not None


def test_series_without_a_valid_value_is_not_available(yahoo, monkeypatch):
    cs.get_data("ESTR")
    first = cs.load_column("ESTR", "Close").dropna().index.min()
    before = first - pd.Timedelta(days=30)
    c = {x["key"]: x for x in fr.rf_choices("EUR", before)}["ESTR"]
    assert c["rate"] is None and not c["default"]                    # not offered as default
    q = pd.Series([np.inf, np.nan], index=pd.to_datetime(["2024-01-02", "2024-01-03"]))
    with pytest.raises(ValueError, match="No valid"):
        rates.from_series("ESTR", q, end="2024-01-05")
