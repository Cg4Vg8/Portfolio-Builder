"""Capital, end-date prices and share quantities."""
import numpy as np
import pandas as pd
import pytest

import allocation as al

W = pd.Series({"A": 0.5, "B": 0.3, "C": 0.2})
P = pd.Series({"A": 101.3, "B": 55.2, "C": 1530.0})


def test_fractional_spends_exactly_the_budget():
    a = al.allocate(W, P, 10_000, cash_share=0.1, cost_rate=0.001, mode="fractional")
    assert a.invested + a.costs == pytest.approx(9_000)
    assert a.remaining_cash == pytest.approx(1_000)
    assert a.table["Invested"].sum() == pytest.approx(9_000 / 1.001)
    # actual weights on the value after costs, cash included
    assert a.table["Actual weight"].sum() + a.cash_weight == pytest.approx(1.0)


def test_whole_shares_greedy():
    a = al.allocate(W, P, 10_000, cash_share=0.1, cost_rate=0.001, mode="whole")
    sh = a.table["Shares"]
    assert (sh == np.floor(sh)).all()
    assert a.invested + a.costs <= 9_000 + 1e-9                 # the cash share is kept
    assert a.remaining_cash >= 1_000 - 1e-9
    # one more share of any asset would either not be affordable or move it further
    # from its target
    left = 9_000 - a.invested - a.costs
    for t in W.index:
        unit = P[t] * 1.001
        gap = a.table.at[t, "Target amount"] - sh[t] * unit
        assert unit > left + 1e-9 or gap <= unit / 2


def test_short_weights_are_refused():
    with pytest.raises(al.ShortNotSupported):
        al.allocate(pd.Series({"A": 1.2, "B": -0.2}), P[["A", "B"]], 10_000)


def test_end_prices_use_last_close_and_past_fx_only():
    idx = pd.bdate_range("2024-01-01", periods=10)
    close = pd.DataFrame({"US": np.arange(10.0) + 100, "UK": np.arange(10.0) + 500}, index=idx)
    end = idx[6]
    rates = {"USDEUR=X": pd.Series(0.9 + np.arange(10) / 100, index=idx),
             "GBPEUR=X": pd.Series(1.2, index=idx[:3])}                # stops early
    ep = al.end_prices(close, end, {"US": "USD", "UK": "GBp"}, "EUR", rates.get)
    assert ep.table.loc["US", "Close"] == 106 and ep.table.loc["US", "Date"] == end
    assert ep.table.loc["US", "FX rate"] == pytest.approx(0.96)       # rate of that day
    assert "UK" in ep.table.index                                      # rate 6 days old: ok
    stale = al.end_prices(close, idx[9], {"UK": "GBp"}, "EUR", rates.get)
    assert "UK" in stale.missing                                       # 9 days old: refused
    later = al.end_prices(close, idx[2], {"UK": "GBp"}, "EUR", rates.get)
    assert later.table.loc["UK", "Price"] == pytest.approx(502 * 0.01 * 1.2)


def test_concentration():
    c = al.concentration(pd.Series({"A": 0.5, "B": 0.3, "C": 0.1, "D": 0.1}))
    assert c["top"] == pytest.approx(0.9) and c["n_eff"] == pytest.approx(1 / 0.36)
    assert al.concentration(pd.Series({"A": 1.2, "B": -0.2}))["n_eff"] is None
