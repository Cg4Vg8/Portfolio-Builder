"""Backtest engine: signal / execution / valuation, costs, metrics, causality."""
import numpy as np
import pandas as pd
import pytest

import backtest as bt


def _equal(win, d):
    return pd.Series(1.0 / win.shape[1], index=win.columns)


@pytest.fixture
def prices():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2016-01-01", "2022-12-30")
    px = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, (len(idx), 3)), 0)),
                      index=idx, columns=["A", "B", "C"])
    px.loc[:"2019-06-30", "C"] = np.nan                               # listed later
    return px


def _flat(n_days=400, cols=("A",), start="2020-01-01"):
    idx = pd.bdate_range(start, periods=n_days)
    return pd.DataFrame(100.0, index=idx, columns=list(cols))


def _settings(px, **kw):
    base = dict(start=px.index[300], end=px.index[-1], window_years=1.0, freq="yearly")
    base.update(kw)
    return bt.Settings(**base)


# --- acceptance: entry cost in the return and the drawdown ---------------------------------
def test_entry_cost_is_part_of_return_and_drawdown():
    px = _flat()
    k = 100 / 9_900                       # all-in from cash: cost = k * 9,900 = 100
    r = bt.run(px, _equal, _settings(px, cost_rate=k), equal_weight=False)
    v = r.values["Strategy"]
    assert v.iloc[0] == pytest.approx(10_000)                     # initial capital first
    assert v.iloc[-1] == pytest.approx(9_900)
    m = r.metrics.loc["Strategy"]
    assert m["Total return"] == pytest.approx(-0.01)
    assert m["Max drawdown"] == pytest.approx(0.01)
    exe = r.trades[r.trades["Status"].str.startswith("executed")].iloc[0]
    assert exe["Cost"] == pytest.approx(100.0)
    assert exe["Cost"] == pytest.approx(k * exe["Traded"])        # % of the value traded
    assert abs(exe["Reconciliation error"]) < 1e-12
    assert not v.index.duplicated().any()


def test_percentage_cost_on_the_value_actually_traded():
    px = _flat(cols=("A", "B"))
    s = _settings(px, cost_rate=0.002, cash_share=0.3)
    r = bt.run(px, _equal, s, equal_weight=False)
    exe = r.trades[r.trades["Status"].str.startswith("executed")].iloc[0]
    # 70% of the post-cost value bought from cash
    assert exe["Traded"] == pytest.approx(0.7 * exe["Value after"])
    assert exe["Cost"] == pytest.approx(0.002 * exe["Traded"])
    assert exe["Value after"] == pytest.approx(exe["Value before"] - exe["Cost"])


# --- signal at d, execution at the next observed close --------------------------------------
def test_execution_at_the_next_observed_close():
    px = _flat()
    s = _settings(px)
    d = bt.signal_dates(px.index, s.start, s.end, s.freq)[0]
    nxt = px.index[px.index > d][0]
    px.loc[nxt:, "A"] = 120.0                    # the price moves after the signal
    r = bt.run(px, _equal, s, equal_weight=False)
    exe = r.trades[r.trades["Status"].str.startswith("executed")].iloc[0]
    assert exe["Signal date"] == d and exe["Execution date"] == nxt
    v = r.values["Strategy"]
    assert v.loc[nxt] == pytest.approx(10_000)   # bought at 120: no gain on entry
    assert v.iloc[-1] == pytest.approx(10_000)


def test_holiday_postpones_the_whole_basket_never_a_filled_price():
    px = _flat(cols=("EU", "US"))
    s = _settings(px)
    d = bt.signal_dates(px.index, s.start, s.end, s.freq)[0]
    day1, day2 = px.index[px.index > d][:2]
    px.loc[day1, "US"] = np.nan                  # US holiday the day after the signal
    px.loc[day2:, "EU"] = 50.0                   # if EU were bought on day1 at 100...
    r = bt.run(px, _equal, s, equal_weight=False)
    exe = r.trades[r.trades["Status"].str.startswith("executed")].iloc[0]
    assert exe["Execution date"] == day2 and "postponed 1 day" in exe["Status"]
    assert r.values["Strategy"].loc[day2] == pytest.approx(10_000)   # ...it lost 50% instead


def test_pending_order_cancelled_by_next_signal_and_at_the_end():
    px = _flat(n_days=700, cols=("A", "B"))
    s = _settings(px, freq="quarterly")
    sig = bt.signal_dates(px.index, s.start, s.end, s.freq)
    px.loc[sig[0] + pd.Timedelta(days=1):sig[1], "B"] = np.nan      # B unquoted for a quarter
    px.loc[sig[-1] + pd.Timedelta(days=1):, "B"] = np.nan          # and after the last one
    r = bt.run(px, _equal, s, equal_weight=False)
    st_ = r.trades["Status"]
    assert st_.str.startswith("cancelled: superseded").any()
    assert st_.iloc[-1].startswith("not executed")
    assert (r.values["Strategy"] == 10_000).all() or st_.str.startswith("executed").any()


def test_sale_of_an_asset_that_left_the_target():
    px = _flat(n_days=700, cols=("A", "B"))
    s = _settings(px, freq="quarterly")
    sig = bt.signal_dates(px.index, s.start, s.end, s.freq)

    def fn(win, d):                              # B dropped after the first signal
        return pd.Series({"A": 0.5, "B": 0.5}) if d == sig[0] else pd.Series({"A": 1.0, "B": 0.0})
    r = bt.run(px, fn, s, equal_weight=False)
    last = r.executed.iloc[-1]
    assert last.get("B", 0.0) == 0.0 and last["A"] == pytest.approx(1.0)


def test_reconciliation_and_cash_with_rates(prices):
    rf = pd.Series(0.0001, index=prices.index)
    s = bt.Settings(pd.Timestamp("2019-01-01"), pd.Timestamp("2022-12-30"), 2, False,
                    "monthly", cost_rate=0.003, cash_share=0.25)
    r = bt.run(prices, _equal, s, rf)
    exe = r.trades[r.trades["Status"].str.startswith("executed")]
    assert len(exe) > 20 and exe["Reconciliation error"].abs().max() < 1e-9
    assert (exe["Value after"] < exe["Value before"]).all()


# --- causality ----------------------------------------------------------------------------------
def test_changing_data_after_D_changes_nothing_before_D(prices):
    rf = pd.Series(0.0001, index=prices.index)
    s = bt.Settings(pd.Timestamp("2019-01-01"), pd.Timestamp("2022-12-30"), 2, False,
                    "monthly", cost_rate=0.001)
    seen = []

    def fn(win, d):
        assert win.index[-1] <= d
        seen.append(d)
        r = win.pct_change(fill_method=None)
        inv = 1 / r.std()
        return inv / inv.sum()
    base = bt.run(prices, fn, s, rf)
    D = pd.Timestamp("2021-03-15")
    p2, rf2 = prices.copy(), rf.copy()
    p2.loc[p2.index > D] *= np.linspace(1.0, 3.0, int((p2.index > D).sum()))[:, None]
    rf2.loc[rf2.index > D] = 0.01
    alt = bt.run(p2, fn, s, rf2)
    pd.testing.assert_frame_equal(base.values[base.values.index <= D],
                                  alt.values[alt.values.index <= D])
    for res in (base, alt):
        res._t = res.trades[res.trades["Execution date"].fillna(pd.Timestamp.max) <= D]
    pd.testing.assert_frame_equal(base._t.reset_index(drop=True), alt._t.reset_index(drop=True))
    pd.testing.assert_frame_equal(base.weights[base.weights.index <= D],
                                  alt.weights[alt.weights.index <= D])


def test_universe_grows_only_with_history(prices):
    seen = []

    def fn(win, d):
        seen.append((d, list(win.columns)))
        return _equal(win, d)
    bt.run(prices, fn, bt.Settings(pd.Timestamp("2019-01-01"), pd.Timestamp("2022-12-30"),
                                   2, False, "quarterly"))
    assert all("C" not in c for d, c in seen if d < pd.Timestamp("2021-06-01"))
    assert all("C" in c for d, c in seen if d > pd.Timestamp("2021-09-01"))


def test_failed_signal_keeps_holdings(prices):
    def fn(win, d):
        if d.year == 2020:
            raise ValueError("no feasible portfolio")
        return _equal(win, d)
    s = bt.Settings(pd.Timestamp("2019-01-01"), pd.Timestamp("2021-12-31"), 2, False, "quarterly")
    r = bt.run(prices, fn, s)
    ev = r.events[r.events["Strategy"] == "Strategy"]
    assert len(ev) >= 4 and ev["Event"].str.contains("holdings kept").all()
    assert r.values["Strategy"].notna().all()
    assert r.metrics.loc["Strategy", "Failed signals"] == len(ev)


# --- turnover options ---------------------------------------------------------------------------
def test_turnover_options(prices):
    s0 = bt.Settings(pd.Timestamp("2019-01-01"), pd.Timestamp("2022-12-30"), 2, False, "monthly",
                     cost_rate=0.001)
    base = bt.run(prices, _equal, s0, equal_weight=False)
    off = bt.run(prices, _equal, bt.Settings(**{**s0.__dict__, "rebalance_threshold": None,
                                                 "max_turnover": None}), equal_weight=False)
    pd.testing.assert_frame_equal(base.values, off.values)          # off = unchanged
    thr = bt.run(prices, _equal, bt.Settings(**{**s0.__dict__, "rebalance_threshold": 0.05}),
                 equal_weight=False)
    assert thr.trades["Status"].str.startswith("skipped").any()
    assert thr.metrics.loc["Strategy", "Costs"] < base.metrics.loc["Strategy", "Costs"]
    cap = bt.run(prices, _equal, bt.Settings(**{**s0.__dict__, "max_turnover": 0.02}),
                 equal_weight=False)
    exe = cap.trades[cap.trades["Status"].str.startswith("executed")]
    assert exe["Turnover"].iloc[1:].max() <= 0.02 + 1e-9             # after the first buy...
    assert exe["Turnover"].iloc[0] <= 0.02 + 1e-9                    # ...the cap applies too


def test_metrics_benchmark_and_equal_weight_share_the_calendar(prices):
    s = bt.Settings(pd.Timestamp("2019-01-01"), pd.Timestamp("2022-12-30"), 2, True, "yearly")
    r = bt.run(prices, _equal, s, bench=prices["A"])
    assert {"Strategy", "Equal weight", "Benchmark"} <= set(r.values.columns)
    assert (r.values.iloc[0] == s.initial).all()
    for c in ("CAGR", "Volatility", "Sharpe", "Sortino", "Max drawdown", "Calmar",
              "Turnover (sum, one-way)", "Rebalances executed"):
        assert c in r.metrics.columns
    assert any("not a point-in-time universe" in n for n in r.notes)
