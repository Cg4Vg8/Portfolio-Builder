"""Market capitalizations for Black-Litterman: shares outstanding as reported
(shipped for catalog stocks, fetched on request otherwise) restated with the
splits up to the last stored price × Close at the end date. Offline."""
import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

import cache_store as cs
import shares


def test_clean_keeps_real_changes_and_drops_spikes_and_noise():
    idx = pd.to_datetime(["2019-01-02", "2019-01-03", "2019-01-03", "2019-02-01", "2019-03-01",
                          "2019-04-01", "2019-08-01", "2020-01-02", "2020-01-03"]).tz_localize(
        "America/New_York")
    raw = pd.Series([4.80e9, 4.81e9, 4.79e9, 4.79e9, 48e9, 4.78e9, 4.60e9, 4.60e9, 4.60e9],
                    index=idx)
    s = shares.clean(raw)
    assert s.index.tz is None
    assert pd.Timestamp("2019-03-01") not in s.index                # x10 spike dropped
    assert pd.Timestamp("2019-01-03") not in s.index                # within 2%: not kept
    assert pd.Timestamp("2019-08-01") in s.index                    # -3.8%: kept
    assert pd.Timestamp("2020-01-02") in s.index                    # a quarter later: kept
    assert s.index[-1] == pd.Timestamp("2020-01-03")                # the last always
    assert shares.clean([]).empty
    s = shares.clean(pd.Series([np.nan, -1.0, 0.0, 5.0],
                               index=pd.date_range("2020-01-01", periods=4)))
    assert list(s) == [5.0]


REC = {"history": [["2019-01-02", 4.4e9], ["2021-01-04", 1.7e10]],
       "splits": [["2020-08-31", 4.0]], "checked": "2026-12-01"}


def test_counts_are_restated_with_the_splits_up_to_the_stored_prices(monkeypatch):
    monkeypatch.setattr(shares, "_shipped", lambda: {"AAPL": REC})
    monkeypatch.setattr(cs, "_read_meta_ro", lambda t: {})
    v, at = shares.on("AAPL", "2019-12-31", prices_end="2026-12-11")
    assert v == pytest.approx(4.4e9 * 4) and at == pd.Timestamp("2019-01-02")
    v, _ = shares.on("AAPL", "2019-12-31", prices_end="2020-06-30")   # prices before the split
    assert v == pytest.approx(4.4e9)
    v, at = shares.on("AAPL", "2021-06-30", prices_end="2026-12-11")
    assert v == 1.7e10 and at == pd.Timestamp("2021-01-04")
    v, why = shares.on("AAPL", "2018-06-30", prices_end="2026-12-11")
    assert v is None and "after" in why
    v, why = shares.on("AAPL", "2023-06-30", prices_end="2026-12-11")
    assert v is None and "over a year" in why
    assert shares.on("MSFT", "2021-06-30", "2026-12-11")[0] is None


def test_a_fetched_record_in_the_cache_takes_precedence(yahoo, monkeypatch):
    monkeypatch.setattr(shares, "_shipped", lambda: {"AAPL": REC})
    cs.get_data("AAPL")
    own = {"history": [["2021-01-04", 1.6e10]], "splits": [], "checked": "2026-12-12"}
    monkeypatch.setattr(shares, "fetch", lambda t: own)
    assert shares.refresh("AAPL")
    assert shares.record("AAPL") == own
    monkeypatch.setattr(shares, "fetch", lambda t: None)              # Yahoo fails
    assert not shares.refresh("AAPL") and shares.record("AAPL") == own


def test_a_download_makes_no_shares_or_info_request_for_catalog_stocks(yahoo, monkeypatch):
    import catalog
    calls = []
    monkeypatch.setattr(shares, "fetch", lambda t: calls.append(("shares", t)))
    monkeypatch.setattr(cs, "fetch_info", lambda t: calls.append(("info", t)) or {})
    cs.fetch_many(["AAPL"], info_hints=catalog.bulk_download_info(["AAPL"]))
    assert calls == []
    assert cs.asset_info("AAPL")["type"] == "Stock"


def test_shipped_file_is_valid_and_covers_the_catalog_stocks():
    import catalog
    doc = json.loads(shares.SHIPPED.read_text(encoding="utf-8"))
    rows = catalog.load()
    stocks = set(rows[rows.Type == "Stock"].Ticker)
    assert len(stocks & set(doc["stocks"])) >= 0.95 * len(stocks)
    for t, rec in doc["stocks"].items():
        dates = [d for d, _ in rec["history"]]
        assert dates == sorted(dates) and all(v > 0 for _, v in rec["history"]), t
        assert all(r > 0 for _, r in rec["splits"]), t


def _cached_stock(yahoo, monkeypatch, ticker="AAPL", rec=None, info=None):
    monkeypatch.setattr(cs, "fetch_info", lambda t: info or {"currency": "USD", "type": "Stock",
                                                             "name": "Apple Inc."})
    monkeypatch.setattr(shares, "_shipped", lambda: {ticker: rec or {
        "history": [["2015-01-02", 2.0e10], ["2021-01-04", 1.7e10]], "splits": []}})
    if ticker not in yahoo.data:
        yahoo.data[ticker] = yahoo.data["AAPL"].copy()
    cs.get_data(ticker)


def _close_on(ticker, end):
    close = cs.load_column(ticker, "Close")
    return float(close[close.index <= pd.Timestamp(end)].iloc[-1])


def test_capitalization_at_the_end_date_from_cache(yahoo, monkeypatch):
    import tab_black_litterman as tb
    _cached_stock(yahoo, monkeypatch)
    end = dt.date(2021, 6, 30)
    row, why = tb._cap_from_cache("AAPL", end)
    assert why is None and row["Amount"] == pytest.approx(1.7e10 * _close_on("AAPL", end))
    assert row["Currency"] == "USD" and row["Issuer"] == "Apple Inc."
    assert row["Source"].startswith("Shares 2021-01-04 × Close 2021-06-30")
    rows = tb._cache_caps(["AAPL", "ACWI"], end, "EUR")
    assert rows[1]["Amount"] is None and rows[1]["Source"].startswith("Manual")


def test_minor_unit_quotes_are_converted_to_the_major_unit(yahoo, monkeypatch):
    import tab_black_litterman as tb
    _cached_stock(yahoo, monkeypatch, "AZN.L", {"history": [["2021-01-04", 1.5e9]], "splits": []},
                  {"currency": "GBp", "type": "Stock", "name": "AstraZeneca PLC"})
    end = dt.date(2021, 6, 30)
    row, why = tb._cap_from_cache("AZN.L", end)
    assert why is None, why
    assert row["Currency"] == "GBP"
    assert row["Amount"] == pytest.approx(1.5e9 * _close_on("AZN.L", end) / 100)


def test_historical_end_date_accepts_point_in_time_capitalizations(yahoo, monkeypatch):
    import tab_black_litterman as tb
    from bl_settings import REFS
    _cached_stock(yahoo, monkeypatch)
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


def test_every_save_of_a_stock_stores_its_market_cap_in_the_cache(yahoo, monkeypatch):
    _cached_stock(yahoo, monkeypatch, rec={"history": [["2026-01-02", 1.5e10]], "splits": []})
    meta = cs._read_meta_ro("AAPL")
    cap = meta["market_cap"]
    assert cap["value"] == pytest.approx(1.5e10 * meta["last_close"])
    assert cap["currency"] == "USD" and cap["date"] == meta["to"]
    assert cap["shares_date"] == "2026-01-02"
    row = cs.cache_overview().set_index("Ticker").loc["AAPL"]
    assert row["Market cap (bn)"] == pytest.approx(cap["value"] / 1e9)
    assert row["Market cap currency"] == "USD"
    assert "market_cap" not in cs._read_meta_ro("ACWI") or cs._read_meta_ro("ACWI")[
        "market_cap"] is None                                       # not a stock


def test_a_stock_outside_the_catalog_gets_its_shares_once_with_its_first_download(
        yahoo, monkeypatch):
    yahoo.data["ZZZ"] = yahoo.data["AAPL"].copy()
    monkeypatch.setattr(cs, "fetch_info", lambda t: {"currency": "GBp", "type": "Stock",
                                                     "name": "Zed plc"})
    monkeypatch.setattr(shares, "_shipped", lambda: {})
    calls = []
    rec = {"history": [["2026-01-02", 2.0e9]], "splits": [], "checked": "2026-12-12"}
    monkeypatch.setattr(shares, "fetch", lambda t: calls.append(t) or rec)
    cs.get_data("ZZZ")
    cs.get_data("ZZZ", force=True)
    assert calls == ["ZZZ"]                                         # stored: not asked again
    meta = cs._read_meta_ro("ZZZ")
    assert meta["market_cap"]["currency"] == "GBP"
    assert meta["market_cap"]["value"] == pytest.approx(2.0e9 * meta["last_close"] / 100)
