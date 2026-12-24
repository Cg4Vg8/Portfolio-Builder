"""Market capitalizations for Black-Litterman: shares outstanding as reported
(shipped for catalog stocks, fetched on request otherwise) restated with the
splits up to the last stored price × Close at the end date. Offline."""
import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from data import cache_store as cs
from data import shares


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


def test_counts_are_restated_with_the_splits_up_to_the_stored_prices():
    v, at = shares._count(REC, "2019-12-31", prices_end="2026-12-11")
    assert v == pytest.approx(4.4e9 * 4) and at == pd.Timestamp("2019-01-02")
    v, _ = shares._count(REC, "2019-12-31", prices_end="2020-06-30")  # prices before the split
    assert v == pytest.approx(4.4e9)
    v, at = shares._count(REC, "2021-06-30", prices_end="2026-12-11")
    assert v == 1.7e10 and at == pd.Timestamp("2021-01-04")
    v, why = shares._count(REC, "2018-06-30", prices_end="2026-12-11")
    assert v is None and "after" in why
    v, why = shares._count(REC, "2023-06-30", prices_end="2026-12-11")
    assert v is None and "over a year" in why
    assert shares._count(None, "2021-06-30", "2026-12-11")[0] is None


def test_a_fetched_record_in_the_cache_takes_precedence(yahoo, monkeypatch):
    monkeypatch.setattr(shares, "_shipped", lambda: {"AAPL": REC})
    cs.get_data("AAPL")
    meta = cs._read_meta_ro("AAPL")
    assert shares.record("AAPL", meta) == REC
    assert shares.ensure("AAPL", {**meta, "info": {"type": "Stock"}}) == {}   # has one: no request
    own = {"history": [["2021-01-04", 1.6e10]], "splits": [], "checked": "2026-12-12"}
    monkeypatch.setattr(shares, "fetch", lambda t: own)
    upd = shares.ensure("AAPL", {**meta, "info": {"type": "Stock"}}, force=True)
    assert upd["shares"] == own
    cs._update_meta("AAPL", upd)
    assert shares.record("AAPL") == own


def test_a_download_makes_no_shares_or_info_request_for_catalog_stocks(yahoo, monkeypatch):
    from data import catalog
    calls = []
    monkeypatch.setattr(shares, "fetch", lambda t: calls.append(("shares", t)))
    monkeypatch.setattr(cs, "fetch_info", lambda t: calls.append(("info", t)) or {})
    cs.fetch_many(["AAPL"], info_hints=catalog.bulk_download_info(["AAPL"]))
    assert calls == []
    assert cs.asset_info("AAPL")["type"] == "Stock"


def test_shipped_file_is_valid_and_covers_the_catalog_stocks():
    from data import catalog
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


def _recent_report():
    """A shares report date in use for the last Close whatever today is (a fixed
    one is discarded after shares.MAX_AGE_DAYS, and the test with it)."""
    return str((cs.expected_last_session("AAPL") - pd.Timedelta(days=90)).date())


def _close_on(ticker, end):
    close = cs.load_column(ticker, "Close")
    return float(close[close.index <= pd.Timestamp(end)].iloc[-1])


def test_capitalization_at_the_end_date_from_cache(yahoo, monkeypatch):
    from app import tab_black_litterman as tb
    _cached_stock(yahoo, monkeypatch)
    end = dt.date(2021, 6, 30)
    row, why = tb._cap_from_cache("AAPL", end)
    assert why is None and row["Amount"] == pytest.approx(1.7e10 * _close_on("AAPL", end))
    assert row["Currency"] == "USD" and row["Issuer"] == "Apple Inc."
    assert row["Source"].startswith("Shares 2021-01-04 × Close 2021-06-30")
    rows = tb._cache_caps(["AAPL", "ACWI"], end, "EUR")
    assert rows[1]["Amount"] is None and rows[1]["Source"].startswith("Manual")


def test_minor_unit_quotes_are_converted_to_the_major_unit(yahoo, monkeypatch):
    from app import tab_black_litterman as tb
    _cached_stock(yahoo, monkeypatch, "AZN.L", {"history": [["2021-01-04", 1.5e9]], "splits": []},
                  {"currency": "GBp", "type": "Stock", "name": "AstraZeneca PLC"})
    end = dt.date(2021, 6, 30)
    row, why = tb._cap_from_cache("AZN.L", end)
    assert why is None, why
    assert row["Currency"] == "GBP"
    assert row["Amount"] == pytest.approx(1.5e9 * _close_on("AZN.L", end) / 100)


def test_historical_end_date_accepts_point_in_time_capitalizations(yahoo, monkeypatch):
    from app import tab_black_litterman as tb
    _cached_stock(yahoo, monkeypatch)
    end = dt.date(2021, 6, 30)
    rows = [dict(tb._cap_from_cache("AAPL", end)[0]),
            {"Ticker": "MSFT", "Amount": 1.5e12, "Currency": "USD", "Issuer": "Microsoft",
             "Source": "Manual"}]
    w = tb._market_weights(["AAPL", "MSFT"], rows, "USD", end)
    a = rows[0]["Amount"]
    assert w == pytest.approx(np.array([a, 1.5e12]) / (a + 1.5e12))
    rows[1]["Source"] = tb.CURRENT_SOURCE                           # today's value, old date
    with pytest.raises(ValueError, match="available for today"):
        tb._market_weights(["AAPL", "MSFT"], rows, "USD", end)



def test_current_yahoo_caps_stand_only_for_an_end_date_of_today(monkeypatch):
    """One rule for the Fetch button and the prior, also for a saved analysis
    reopened later with a row of the current source."""
    from app import tab_black_litterman as tb
    today = dt.date.today()
    assert tb.current_caps_allowed(today)
    assert not tb.current_caps_allowed(today - dt.timedelta(days=1))
    rows = [{"Ticker": "A", "Amount": 2.0e9, "Currency": "USD", "Issuer": "A inc",
             "Source": tb.CURRENT_SOURCE},
            {"Ticker": "B", "Amount": 1.0e9, "Currency": "USD", "Issuer": "B inc",
             "Source": "Manual"}]
    w = tb._market_weights(["A", "B"], rows, "USD", today)
    assert w == pytest.approx([2 / 3, 1 / 3])
    for back in (1, 3, 6):          # within the old 7-day tolerance: now refused
        with pytest.raises(ValueError, match="available for today"):
            tb._market_weights(["A", "B"], rows, "USD",
                          today - dt.timedelta(days=back))


def test_every_save_of_a_stock_stores_its_market_cap_in_the_cache(yahoo, monkeypatch):
    at = _recent_report()
    _cached_stock(yahoo, monkeypatch, rec={"history": [[at, 1.5e10]], "splits": []})
    meta = cs._read_meta_ro("AAPL")
    cap = meta["market_cap"]
    assert cap["value"] == pytest.approx(1.5e10 * meta["last_close"])
    assert cap["currency"] == "USD" and cap["date"] == meta["to"]
    assert cap["basis"].startswith(f"Shares {at} × Close")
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
    rec = {"history": [[_recent_report(), 2.0e9]], "splits": [], "checked": "2026-12-12"}
    monkeypatch.setattr(shares, "fetch", lambda t: calls.append(t) or rec)
    cs.get_data("ZZZ")
    cs.get_data("ZZZ", force=True)
    assert calls == ["ZZZ"]                                         # stored: not asked again
    meta = cs._read_meta_ro("ZZZ")
    assert meta["market_cap"]["currency"] == "GBP"
    assert meta["market_cap"]["value"] == pytest.approx(2.0e9 * meta["last_close"] / 100)


def test_etf_capitalization_is_the_fund_size_moved_with_the_price(yahoo, monkeypatch):
    from app import tab_black_litterman as tb
    last = cs.expected_last_session("EXS1.DE")      # relative to today: a size expires too
    size, before, after, old = ((last - pd.Timedelta(days=n)).date() for n in (175, 266, 83, 900))
    fund = {"assets": 8.0e9, "currency": "EUR", "date": str(size), "source": "test"}
    monkeypatch.setattr(cs, "fetch_info", lambda t: {"currency": "EUR", "type": "ETF",
                                                     "name": "Test ETF EUR (Acc)"})
    monkeypatch.setattr(shares, "_shipped_funds", lambda: {"EXS1.DE": fund})
    cs.get_data("EXS1.DE")
    meta = cs._read_meta_ro("EXS1.DE")
    close = cs.load_column("EXS1.DE", "Close")
    ref = _close_on("EXS1.DE", size)
    assert meta["market_cap"]["value"] == pytest.approx(8.0e9 * meta["last_close"] / ref)
    assert meta["market_cap"]["currency"] == "EUR"
    # the Cache may move a later size back with the prices (intentional)...
    c = _close_on("EXS1.DE", before)
    cap, why = shares.cap_at("EXS1.DE", before, close, meta, "EUR")
    assert why is None and cap["value"] == pytest.approx(8.0e9 * c / ref)
    assert "flows ignored" in cap["basis"]
    assert shares.cap_at("EXS1.DE", old, close, meta, "EUR")[0] is None         # over a year
    # ...Black-Litterman uses only what was known at the end date
    row, why = tb._cap_from_cache("EXS1.DE", before)
    assert row is None and f"after {before}" in why
    row, why = tb._cap_from_cache("EXS1.DE", after)
    c = _close_on("EXS1.DE", after)
    assert why is None and row["Amount"] == pytest.approx(8.0e9 * c / ref)


def test_every_stored_instrument_without_a_record_gets_one_with_its_next_update(
        yahoo, monkeypatch):
    monkeypatch.setattr(cs, "fetch_info", lambda t: {"currency": "USD", "type": "ETF",
                                                     "name": "Some ETF"})
    monkeypatch.setattr(shares, "_shipped_funds", lambda: {})
    calls = []
    monkeypatch.setattr(shares, "fetch_fund", lambda t: calls.append(t) or None)
    cs.get_data("ACWI")                                    # Yahoo has none: asked once
    assert calls == ["ACWI"] and cs._read_meta_ro("ACWI").get("market_cap") is None
    later = pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=5)
    cs.get_data("ACWI", now=later)                         # asked again only after a month
    assert calls == ["ACWI"]
    cs._update_meta("ACWI", {"cap_checked": "2000-01-01"})
    rec = {"assets": 2.0e10, "currency": "USD", "date": str(dt.date.today()), "source": "t"}
    monkeypatch.setattr(shares, "fetch_fund", lambda t: calls.append(t) or rec)
    cs.get_data("ACWI", now=later + pd.Timedelta(days=5))
    assert calls == ["ACWI", "ACWI"]
    cap = cs._read_meta_ro("ACWI")["market_cap"]
    assert cap and cap["currency"] == "USD" and cap["value"] > 0
    assert cs.cache_overview().set_index("Ticker").loc["ACWI", "Market cap (bn)"] > 0


def test_fund_currency_comes_from_the_share_class_name():
    assert shares.fund_currency("iShares Core S&P 500 UCITS ETF USD (Acc)", "EUR") == "USD"
    assert shares.fund_currency("Amundi FTSE MIB UCITS ETF Acc", "EUR") == "EUR"
    assert shares.fund_currency("Some fund", "GBp") == "GBP"


def test_shipped_core_etfs_all_have_a_fund_size():
    from data import catalog, indices
    rows = catalog.load()
    etfs = set(rows[rows.Type.isin(shares.FUNDS)].Ticker)
    assert etfs and etfs <= set(shares._shipped_funds())
    core = {t for t in indices.core_tickers() if t in etfs}
    assert core and all(shares._shipped_funds()[t]["assets"] > 0 for t in core)


# --- fund size in the fund currency, availability at the date, renewal -------------------
def _close(values, start="2026-12-01"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


ETF_META = {"info": {"type": "ETF"}}


def test_fund_size_is_moved_with_the_price_in_the_fund_currency():
    # a GBP fund quoted in EUR: 100 -> 110 EUR only because GBP/EUR rose 10%
    close = _close([100.0, 110.0])
    rate = pd.Series([1.0, 1.1], index=close.index)                # EUR per 1 GBP
    rec = {"assets": 100.0, "currency": "GBP", "date": str(close.index[0].date())}
    meta = {**ETF_META, "fund_assets": rec}
    rates = {"GBPEUR=X": rate}
    cap, why = shares.cap_at("X", close.index[1], close, meta, "EUR", load_rate=rates.get)
    assert why is None and cap["currency"] == "GBP" and cap["value"] == pytest.approx(100.0)
    assert "in GBP at the rate of each day" in cap["basis"]
    # the same currency: the price ratio alone
    same = {**ETF_META, "fund_assets": {**rec, "currency": "EUR"}}
    cap, _ = shares.cap_at("X", close.index[1], close, same, "EUR", load_rate={}.get)
    assert cap["value"] == pytest.approx(110.0)
    # pence quotes: the scale cancels out
    cap, _ = shares.cap_at("X", close.index[1], close * 100, {**ETF_META, "fund_assets": rec},
                           "GBp", load_rate={}.get)
    assert cap["value"] == pytest.approx(110.0) and cap["currency"] == "GBP"


def test_fund_size_without_a_usable_rate_or_currency_is_manual():
    close = _close([100.0, 110.0])
    rec = {"assets": 100.0, "currency": "GBP", "date": str(close.index[0].date())}
    meta = {**ETF_META, "fund_assets": rec}
    cap, why = shares.cap_at("X", close.index[1], close, meta, "EUR", load_rate={}.get)
    assert cap is None and "GBP" in why and "exchange rate" in why
    stale = {"GBPEUR=X": pd.Series([1.0], index=[close.index[0] - pd.Timedelta(days=30)])}
    assert shares.cap_at("X", close.index[1], close, meta, "EUR", load_rate=stale.get)[0] is None
    bad = {**ETF_META, "fund_assets": {**rec, "currency": ""}}
    cap, why = shares.cap_at("X", close.index[1], close, bad, "EUR", load_rate={}.get)
    assert cap is None and "currency" in why


def test_the_capitalization_appears_once_the_fx_series_is_stored(yahoo, monkeypatch):
    from app import tab_black_litterman as tb
    monkeypatch.setattr(cs, "fetch_info", lambda t: {"currency": "EUR", "type": "ETF",
                                                     "name": "Test ETF GBP (Acc)"})
    day = cs.expected_last_session("EXS1.DE")
    monkeypatch.setattr(shares, "_shipped_funds", lambda: {"EXS1.DE": {
        "assets": 5.0e9, "currency": "GBP", "date": str(day.date() - dt.timedelta(days=30))}})
    cs.get_data("EXS1.DE")
    assert cs._read_meta_ro("EXS1.DE")["market_cap"] is None             # no GBP/EUR yet
    assert np.isnan(cs.cache_overview().set_index("Ticker").loc["EXS1.DE", "Market cap (bn)"])
    row, why = tb._cap_from_cache("EXS1.DE", day.date())
    assert row is None and "EUR→GBP" in why
    assert tb._cache_caps(["EXS1.DE"], day.date(), "EUR")[0]["Amount"] is None
    from conftest import make_history
    yahoo.data["GBPEUR=X"] = make_history("2024-01-02", day, base=1.17)
    cs.get_data("GBPEUR=X")
    row, why = tb._cap_from_cache("EXS1.DE", day.date())
    assert why is None and row["Currency"] == "GBP" and row["Amount"] > 0
    assert cs.cache_overview().set_index("Ticker").loc["EXS1.DE", "Market cap (bn)"] > 0


def test_a_weekend_valuation_uses_a_size_known_then_and_fridays_close():
    close = _close([100.0, 101.0, 102.0, 103.0, 104.0], start="2026-12-07")   # Mon..Fri
    rec = {"assets": 1.0e9, "currency": "EUR", "date": "2026-12-11"}           # Friday
    meta = {**ETF_META, "fund_assets": rec}
    cap, why = shares.cap_at("X", "2026-12-13", close, meta, "EUR", available=True)  # Sunday
    assert why is None and cap["date"] == "2026-12-11" and cap["value"] == pytest.approx(1.0e9)
    # retrieved on Monday: unknown on Sunday for Black-Litterman, moved back for the Cache
    later = {**ETF_META, "fund_assets": {**rec, "date": "2026-12-14"}}
    cap, why = shares.cap_at("X", "2026-12-13", close, later, "EUR", available=True)
    assert cap is None and "retrieved on 2026-12-14" in why
    assert shares.cap_at("X", "2026-12-13", close, later, "EUR")[0] is not None
    # a provider reference date: the ratio starts there, availability from retrieval
    asof = {**ETF_META, "fund_assets": {**rec, "as_of": "2026-12-08"}}
    cap, _ = shares.cap_at("X", "2026-12-13", close, asof, "EUR", available=True)
    assert cap["value"] == pytest.approx(1.0e9 * 104 / 101) and "Fund size 2026-12-08" in cap["basis"]
    # no Close near the date: manual
    cap, why = shares.cap_at("X", "2027-01-15", close, meta, "EUR", available=True)
    assert cap is None and "no stored Close" in why


def _ago(days):
    return str((pd.Timestamp.today() - pd.Timedelta(days=days)).date())


@pytest.mark.parametrize("kind", ["ETF", "Stock"])
def test_own_records_are_renewed_when_a_quarter_old(monkeypatch, kind):
    monkeypatch.setattr(shares, "_shipped", lambda: {})
    monkeypatch.setattr(shares, "_shipped_funds", lambda: {})
    calls = []
    new_f = {"assets": 2.0, "currency": "USD", "date": _ago(0), "source": "t"}
    new_s = {"history": [[_ago(1), 10]], "splits": [], "checked": _ago(0)}
    monkeypatch.setattr(shares, "fetch_fund", lambda t: calls.append(t) or new_f)
    monkeypatch.setattr(shares, "fetch", lambda t: calls.append(t) or new_s)

    def meta(age):
        own = ({"fund_assets": {"assets": 1.0, "currency": "USD", "date": _ago(age)}}
               if kind == "ETF" else
               {"shares": {"history": [[_ago(age), 5]], "splits": [], "checked": _ago(age)}})
        return {"info": {"type": kind}, **own}
    key = "fund_assets" if kind == "ETF" else "shares"
    assert shares.ensure("X", meta(10)) == {} and calls == []           # fresh
    upd = shares.ensure("X", meta(1070))                                # 2 Jan 2024-like: stale
    assert calls == ["X"] and upd[key] == (new_f if kind == "ETF" else new_s)
    assert shares.ensure("X", {**meta(1070), "cap_checked": _ago(3)}) == {}   # tried recently
    monkeypatch.setattr(shares, "fetch_fund", lambda t: None)           # provider error
    monkeypatch.setattr(shares, "fetch", lambda t: None)
    upd = shares.ensure("X", meta(1070))
    assert upd == {"cap_checked": _ago(0)}                              # the old record stays
    m = {**meta(1070), **upd}
    assert m[key] == meta(1070)[key]


def test_shipped_records_are_not_renewed_by_downloads(monkeypatch):
    monkeypatch.setattr(shares, "_shipped_funds", lambda: {"X": {"assets": 1.0, "currency": "EUR",
                                                                 "date": _ago(1000)}})
    monkeypatch.setattr(shares, "fetch_fund", lambda t: pytest.fail("asked Yahoo"))
    assert shares.ensure("X", {"info": {"type": "ETF"}}) == {}


def test_stored_market_caps_of_an_older_version_are_computed_again(yahoo, monkeypatch):
    rec = {"history": [[_ago(40), 1.6e10]], "splits": [], "checked": _ago(1)}
    monkeypatch.setattr(shares, "_shipped", lambda: {"AAPL": rec})
    monkeypatch.setattr(cs, "fetch_info", lambda t: {"currency": "USD", "type": "Stock"})
    cs.get_data("AAPL")
    good = cs._read_meta_ro("AAPL")["market_cap"]
    assert good["v"] == shares.CAP_VERSION
    cs._update_meta("AAPL", {"market_cap": {**good, "value": 1.0, "v": 1}})
    got = cs.cache_overview().set_index("Ticker").loc["AAPL", "Market cap (bn)"]
    assert got == pytest.approx(good["value"] / 1e9)


def test_market_cap_fetch_worker_preserves_the_requesting_workspace(yahoo, monkeypatch):
    from app import tab_black_litterman as tb
    from data import shares
    from data import workspace as ws

    _cached_stock(yahoo, monkeypatch)
    monkeypatch.delenv("OHLCV_USER_SPACE")
    checked = str(dt.date.today())
    new_record = {"history": [[checked, 1.5e10]], "splits": [], "checked": checked}

    def fetch(ticker):
        assert ws.space() == "test"
        assert ticker == "AAPL"
        return new_record

    monkeypatch.setattr(shares, "fetch", fetch)
    with ws.bound("test"):
        assert tb._fetch_missing(["AAPL"], dt.date.today()) == {}
        assert cs._read_meta_ro("AAPL")["shares"] == new_record


@pytest.mark.parametrize("cap", [223147032576, 22314703257600])
def test_current_minor_unit_market_cap_is_checked_and_normalized(cap):
    from app import tab_black_litterman as tb

    result, currency = tb._current_cap_from_info({
        "quoteType": "EQUITY", "currency": "GBp", "marketCap": cap,
        "sharesOutstanding": 1550924624, "regularMarketPrice": 14388.0,
    })
    assert currency == "GBP"
    assert result == pytest.approx(223147032576)


def test_current_yahoo_cap_is_reused_for_today_only(yahoo, monkeypatch):
    from types import SimpleNamespace

    from app import tab_black_litterman as tb

    _cached_stock(yahoo, monkeypatch, rec={
        "history": [["2020-01-02", 1.5e10]], "splits": [],
    })
    today = dt.date.today()
    payload = {"quoteType": "EQUITY", "marketCap": 3.5e12, "currency": "USD",
               "longName": "Apple Inc."}
    import yfinance as yf
    monkeypatch.setattr(yf, "Ticker", lambda ticker: SimpleNamespace(get_info=lambda: payload))
    rows = tb._fetch_caps(["AAPL"], today)
    assert rows["AAPL"]["Amount"] == 3.5e12
    assert tb._cap_from_cache("AAPL", today)[0] == rows["AAPL"]
    yesterday = today - dt.timedelta(days=1)
    assert tb._cap_from_cache("AAPL", yesterday)[0] is None
    assert tb._fetch_caps(["AAPL"], yesterday) == {}


def test_duplicate_issuer_uses_the_largest_cap_in_the_analysis_currency(monkeypatch):
    from app import tab_black_litterman as tb

    end = dt.date.today()
    alt = {"Ticker": "XYZ", "Amount": 80., "Currency": "GBP", "Issuer": "Same Corp"}
    main = {"Ticker": "XYZA", "Amount": 90., "Currency": "EUR", "Issuer": " same corp "}
    other = {"Ticker": "OTHER", "Amount": 150., "Currency": "EUR", "Issuer": "Other Corp"}
    rates = {"GBPEUR=X": pd.Series([1.25], index=[pd.Timestamp(end)])}
    monkeypatch.setattr(tb.fr, "cache_rate", rates.get)
    retained, skipped = tb._representative_caps([other, main, alt], "EUR", end)
    assert retained == [other, alt]
    assert skipped == {"XYZA": "XYZ"}
    assert tb._market_weights(["OTHER", "XYZ"], retained, "EUR", end) == pytest.approx([.6, .4])

    monkeypatch.setattr(tb.fr, "cache_rate", lambda symbol: None)
    retained, skipped = tb._representative_caps([alt, main, other], "EUR", end)
    assert retained == [main, other]
    assert skipped == {"XYZ": "XYZA"}


def test_equal_capitalizations_choose_a_stable_representative():
    from app import tab_black_litterman as tb

    end = dt.date.today()
    rows = [{"Ticker": t, "Amount": 10., "Currency": "EUR", "Issuer": "Same Corp"}
            for t in ("B", "A")]
    assert tb._representative_caps(rows, "EUR", end) == ([rows[1]], {"B": "A"})
    assert tb._representative_caps(rows[::-1], "EUR", end) == ([rows[1]], {"B": "A"})
