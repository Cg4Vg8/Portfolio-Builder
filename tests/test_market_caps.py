"""Market capitalizations for Black-Litterman: shares outstanding stored with the
prices (split basis of the stored Close) × Close at the end date. Offline."""
import datetime as dt

import numpy as np
import pandas as pd
import pytest

import cache_store as cs


def test_clean_shares_restates_splits_removes_spikes_and_keeps_changes():
    idx = pd.to_datetime(["2019-01-02", "2019-04-01", "2019-04-01", "2019-07-01", "2019-10-01",
                          "2020-01-02", "2020-10-01", "2021-01-04", "2021-04-01"]).tz_localize(
        "America/New_York")
    raw = pd.Series([4.8e9, 4.7e9, 4.6e9, 4.6e9, 46e9, 4.5e9, 17.1e9, 17.0e9, 17.0e9], index=idx)
    splits = pd.Series([4.0], index=pd.to_datetime(["2020-08-31"]).tz_localize("America/New_York"))
    s = cs.clean_shares(raw, splits)
    assert s.index.tz is None
    assert pd.Timestamp("2019-10-01") not in s.index                # x10 spike dropped
    assert s[pd.Timestamp("2019-04-01")] == pytest.approx(4.6e9 * 4)   # last of the day, x4
    assert s[pd.Timestamp("2020-01-02")] == pytest.approx(18.0e9)       # before the split: x4
    assert s[pd.Timestamp("2020-10-01")] == pytest.approx(17.1e9)       # after: unchanged
    assert pd.Timestamp("2021-04-01") in s.index                     # last point always kept
    assert (s > 0).all() and s.index.is_monotonic_increasing


def test_clean_shares_handles_empty_and_bad_values():
    assert cs.clean_shares(pd.Series(dtype="float64")).empty
    s = cs.clean_shares(pd.Series([np.nan, -1.0, 0.0, 5.0],
                                  index=pd.date_range("2020-01-01", periods=4)))
    assert list(s) == [5.0]


def _store_stock(yahoo, monkeypatch, ticker="AAPL", history=None):
    monkeypatch.setattr(cs, "fetch_info", lambda t: {"currency": "USD", "type": "Stock",
                                                     "name": "Apple Inc."})
    got = {"history": history or [["2015-01-02", 2.0e10], ["2021-01-04", 1.7e10]],
           "checked": dt.date.today().isoformat(), "source": cs.SHARES_SOURCE}
    monkeypatch.setattr(cs, "fetch_shares", lambda t: got)
    cs.get_data(ticker)
    return got


def test_shares_are_stored_with_a_stock_download_and_looked_up_by_date(yahoo, monkeypatch):
    _store_stock(yahoo, monkeypatch)
    meta = cs._read_meta_ro("AAPL")
    assert meta["shares"]["history"][0] == ["2015-01-02", 2.0e10]
    v, at = cs.shares_on("AAPL", "2015-06-30")
    assert v == 2.0e10 and at == pd.Timestamp("2015-01-02")
    v, at = cs.shares_on("AAPL", "2021-06-30")
    assert v == 1.7e10 and at == pd.Timestamp("2021-01-04")
    v, why = cs.shares_on("AAPL", "2014-06-30")
    assert v is None and "after" in why
    v, why = cs.shares_on("AAPL", "2019-06-30")                    # 4.5 years after the report
    assert v is None and "over a year" in why


def test_no_shares_request_for_non_stocks(yahoo, monkeypatch):
    calls = []
    monkeypatch.setattr(cs, "fetch_info", lambda t: {"currency": "USD", "type": "ETF"})
    monkeypatch.setattr(cs, "fetch_shares", lambda t: calls.append(t))
    cs.get_data("ACWI")
    assert calls == [] and "shares" not in cs._read_meta_ro("ACWI")


def test_failed_shares_after_a_split_readjustment_drop_the_old_basis(yahoo, monkeypatch):
    _store_stock(yahoo, monkeypatch)
    monkeypatch.setattr(cs, "fetch_shares", lambda t: None)
    meta = cs._read_meta_ro("AAPL")
    cs._full_download("AAPL", dict(meta), "split/dividend adjustment", True)
    assert "shares" not in cs._read_meta_ro("AAPL")
    got = _store_stock(yahoo, monkeypatch)
    cs._update_meta("AAPL", {"shares": got})
    monkeypatch.setattr(cs, "fetch_shares", lambda t: None)
    cs._full_download("AAPL", dict(cs._read_meta_ro("AAPL")), "history extended", True)
    assert "shares" in cs._read_meta_ro("AAPL")                      # same basis: kept


def test_refresh_shares_only_when_due_or_forced(yahoo, monkeypatch):
    _store_stock(yahoo, monkeypatch)
    calls = []
    monkeypatch.setattr(cs, "fetch_shares", lambda t: calls.append(t) or {
        "history": [["2022-01-03", 1.6e10]], "checked": dt.date.today().isoformat(),
        "source": cs.SHARES_SOURCE})
    assert cs.refresh_shares("AAPL") and calls == []                  # checked today
    assert cs.refresh_shares("AAPL", force=True) and calls == ["AAPL"]
    assert cs.shares_on("AAPL", "2022-06-30")[0] == 1.6e10


def test_capitalization_at_the_end_date_from_cache(yahoo, monkeypatch):
    import tab_black_litterman as tb
    _store_stock(yahoo, monkeypatch)
    end = dt.date(2021, 6, 30)
    row, why = tb._cap_from_cache("AAPL", end)
    close = cs.load_column("AAPL", "Close")
    c = float(close[close.index <= pd.Timestamp(end)].iloc[-1])
    assert why is None and row["Amount"] == pytest.approx(1.7e10 * c)
    assert row["Currency"] == "USD" and row["Issuer"] == "Apple Inc."
    assert row["Source"].startswith("Shares 2021-01-04 × Close 2021-06-30")
    rows = tb._cache_caps(["AAPL", "ACWI"], end, "EUR")
    assert rows[1]["Amount"] is None and rows[1]["Source"].startswith("Manual")


def test_minor_unit_quotes_are_converted_to_the_major_unit(yahoo, monkeypatch):
    import tab_black_litterman as tb
    yahoo.data["AZN.L"] = yahoo.data["AAPL"].copy()
    monkeypatch.setattr(cs, "fetch_info", lambda t: {"currency": "GBp", "type": "Stock",
                                                     "name": "AstraZeneca PLC"})
    monkeypatch.setattr(cs, "fetch_shares", lambda t: {
        "history": [["2021-01-04", 1.5e9]], "checked": dt.date.today().isoformat(),
        "source": cs.SHARES_SOURCE})
    cs.get_data("AZN.L")
    end = dt.date(2021, 6, 30)
    row, why = tb._cap_from_cache("AZN.L", end)
    assert why is None, why
    close = cs.load_column("AZN.L", "Close")
    c = float(close[close.index <= pd.Timestamp(end)].iloc[-1])
    assert row["Currency"] == "GBP" and row["Amount"] == pytest.approx(1.5e9 * c / 100)


def test_historical_end_date_accepts_point_in_time_capitalizations(yahoo, monkeypatch):
    import tab_black_litterman as tb
    from bl_settings import REFS
    _store_stock(yahoo, monkeypatch)
    end = dt.date(2021, 6, 30)
    rows = [dict(tb._cap_from_cache("AAPL", end)[0]),
            {"Ticker": "MSFT", "Amount": 1.5e12, "Currency": "USD", "Issuer": "Microsoft",
             "Source": "Manual"}]
    w = tb._reference(["AAPL", "MSFT"], REFS[0], None, None, 0.0, rows, [], None, "USD", end)
    a = rows[0]["Amount"]
    assert w == pytest.approx(np.array([a, 1.5e12]) / (a + 1.5e12))
    rows[1]["Source"] = tb.CURRENT_SOURCE                           # today's value, old date
    with pytest.raises(ValueError, match="historical valuation date"):
        tb._reference(["AAPL", "MSFT"], REFS[0], None, None, 0.0, rows, [], None, "USD", end)


def test_shares_are_refreshed_monthly_with_an_update_request(yahoo, monkeypatch):
    got = _store_stock(yahoo, monkeypatch)
    old = dict(got, checked=(dt.date.today() - dt.timedelta(days=40)).isoformat())
    cs._update_meta("AAPL", {"shares": old})
    calls = []
    monkeypatch.setattr(cs, "fetch_shares", lambda t: calls.append(t) or dict(
        got, checked=dt.date.today().isoformat()))
    cs.get_data("AAPL")                                     # up to date: no request at all
    assert calls == []
    later = pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=5)   # a new session is due
    cs.get_data("AAPL", now=later)
    assert calls == ["AAPL"]
    assert cs._read_meta_ro("AAPL")["shares"]["checked"] == dt.date.today().isoformat()
