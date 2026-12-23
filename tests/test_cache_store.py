"""
Tests for cache_store: tickers, exchange calendar, update rules, optional
Adj Close / Dividends, data hygiene and — above all — the euro-area rule:
their history is always requested from Yahoo from 2002-01-01 (never earlier,
nothing dropped afterwards), whatever the path that downloads it.

Run:  python -m pytest
"""
import json

import numpy as np
import pandas as pd
import pytest
from conftest import make_history

import cache_store as cs

EURO = pd.Timestamp("2002-01-01")
OHLCV = ["Open", "High", "Low", "Close", "Volume"]


def ts(s):
    return pd.Timestamp(s, tz="UTC")


def assert_euro_history(ticker, yahoo):
    """Euro-area rule, checked everywhere: every Yahoo request for the ticker
    started on/after 2002-01-01, the cache holds exactly what Yahoo returned
    from that date (nothing dropped afterwards), and the data starts in 2002
    in the returned frame, on disk, in the metadata, in the Cache-tab overview
    and in the export; Adj Close (if any) is positive; the note is available."""
    starts = [s for t, s in yahoo.requests if t == ticker]
    assert starts and all(s is not None and s >= EURO for s in starts)
    df, meta = cs.load_cache(ticker)
    from_yahoo = yahoo.data[ticker].loc[EURO:df.index.max()]
    assert len(df) == len(from_yahoo)                       # nothing dropped
    assert df.index.min() >= EURO
    assert pd.read_parquet(cs._paths(ticker)[0]).index.min() >= EURO
    assert meta["from"] >= "2002-01-01"
    assert cs.data_notes(ticker)["euro_start"] == "2002-01-01"
    if "Adj Close" in df:
        assert (df["Adj Close"] > 0).all()
    ov = cs.cache_overview().set_index("Ticker")
    assert ov.at[ticker, "From"] >= EURO and not ov.at[ticker, "Stale"]
    first_exported = cs.export_frame(ticker, extended=True).to_csv(date_format="%Y-%m-%d").encode().splitlines()[1][:10].decode()
    assert first_exported >= "2002-01-01"


# --------------------------------------------------------------------------------
# Euro-area rule on every path: history requested from 2002, nothing dropped
# --------------------------------------------------------------------------------
@pytest.mark.parametrize("ticker, start, expected", [
    ("UNI.MI", None, EURO),                                   # full history
    ("UNI.MI", "1995-06-01", EURO),                           # moved forward
    ("UNI.MI", "2010-03-01", pd.Timestamp("2010-03-01")),     # left alone
    ("SAN.PA", None, EURO),
    ("AAPL", None, None),                                     # other market
    ("AAPL", "1995-06-01", pd.Timestamp("1995-06-01")),
])
def test_download_start(ticker, start, expected):
    assert cs.download_start(ticker, start) == expected


def _drop_last_rows(yahoo, ticker, n):
    """Seed the cache with a history n rows short, then restore Yahoo."""
    full = yahoo.data[ticker]
    yahoo.data[ticker] = full.iloc[:-n]
    return full


PATHS = {
    "first download, OHLCV only":
        lambda y, t: cs.get_data(t),
    "first download, with Adj Close & Dividends":
        lambda y, t: cs.get_data(t, extras=True),
    "Adj Close & Dividends added later (Cache tab / checkbox)":
        lambda y, t: (cs.get_data(t), cs.get_data(t, extras=True)),
    "force refresh / full re-download (Cache tab)":
        lambda y, t: (cs.get_data(t, extras=True), cs.get_data(t, force=True)),
    "Update selected, already up to date":
        lambda y, t: (cs.get_data(t, extras=True), cs.get_data(t)),
}


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("ticker", ["UNI.MI", "ENI.MI"])
def test_euro_history_on_every_download_path(yahoo, path, ticker):
    PATHS[path](yahoo, ticker)
    assert_euro_history(ticker, yahoo)


def test_euro_history_on_incremental_update(yahoo):
    full = _drop_last_rows(yahoo, "UNI.MI", 5)
    seed_now = ts(str(yahoo.data["UNI.MI"].index[-1].date()) + " 23:00")
    cs.get_data("UNI.MI", extras=True, now=seed_now)
    yahoo.data["UNI.MI"] = full
    df, src = cs.get_data("UNI.MI")
    assert src == "updated"
    assert_euro_history("UNI.MI", yahoo)


def test_euro_history_after_split_redownload(yahoo):
    full = _drop_last_rows(yahoo, "UNI.MI", 5)
    cs.get_data("UNI.MI", extras=True,
                now=ts(str(yahoo.data["UNI.MI"].index[-1].date()) + " 23:00"))
    full = full.copy()
    full[["Open", "High", "Low", "Close", "Adj Close"]] /= 3       # 3:1 split
    yahoo.data["UNI.MI"] = full
    df, src = cs.get_data("UNI.MI")
    assert src == "redownloaded"
    assert_euro_history("UNI.MI", yahoo)


def _write_old_cache(yahoo, ticker, fmt):
    """A cache written by an older version of the app, with pre-2002 rows."""
    old = yahoo.data[ticker].drop(columns="Stock Splits")
    old.index.name = "Date"
    meta = {"schema": 3, "last_checked": "2026-01-01"}
    if fmt == "csv":
        old[OHLCV].to_csv(cs.CACHE_DIR / f"{ticker}.csv")
    else:
        old.to_parquet(cs.CACHE_DIR / f"{ticker}.parquet")
        meta.update(rows=len(old), columns=list(old.columns), last_close=1.0,
                    to=str(old.index.max().date()), **{"from": str(old.index.min().date())})
    (cs.CACHE_DIR / f"{ticker}.json").write_text(json.dumps(meta))
    __import__("workspace").add_assets([ticker])            # in this user's cache


@pytest.mark.parametrize("fmt", ["csv", "parquet"])
def test_old_cache_with_pre_euro_rows_is_flagged_not_trimmed(yahoo, fmt):
    """Opening the Cache tab never cuts data: the old history is shown as it
    is, flagged Stale, and nothing is downloaded."""
    _write_old_cache(yahoo, "UNI.MI", fmt)
    yahoo.calls.clear()
    ov = cs.cache_overview().set_index("Ticker")
    assert ov.at["UNI.MI", "From"] < EURO and ov.at["UNI.MI", "Stale"]
    assert not yahoo.calls
    assert cs.load_cache("UNI.MI")[0].index.min() < EURO     # untouched on disk


@pytest.mark.parametrize("fmt", ["csv", "parquet"])
def test_old_cache_with_pre_euro_rows_is_redownloaded_from_2002(yahoo, fmt):
    _write_old_cache(yahoo, "UNI.MI", fmt)
    df, src = cs.get_data("UNI.MI", extras=True)
    assert src == "downloaded"
    assert cs._read_meta("UNI.MI")["full_download_reason"].startswith("pre-2002")
    assert_euro_history("UNI.MI", yahoo)


def test_non_euro_and_imported_histories_are_complete(yahoo):
    df, _ = cs.get_data("AAPL", extras=True)
    assert df.index.min() < EURO
    assert all(s is None for t, s in yahoo.requests if t == "AAPL")
    assert cs.data_notes("AAPL")["euro_start"] is None
    cs.save_imported("MYFUND.MI", yahoo.data["UNI.MI"][OHLCV])
    imp, meta = cs.load_cache("MYFUND.MI")
    assert imp.index.min() < EURO
    assert cs.data_notes("MYFUND.MI")["euro_start"] is None
    assert not cs.cache_overview().set_index("Ticker").at["MYFUND.MI", "Stale"]
    assert cs.get_data("MYFUND.MI")[0].index.min() < EURO      # never re-downloaded


def test_euro_ticker_with_only_pre_2002_data_is_reported(yahoo):
    yahoo.data["DEAD.MI"] = yahoo.data["UNI.MI"].loc[:"2001-12-31"]
    df, src = cs.get_data("DEAD.MI")
    assert df is None and src == "empty"
    assert cs.fetch_error("DEAD.MI")[0] == "pre_euro"
    assert "DEAD.MI" not in cs.cached_tickers()


def test_wrong_euro_ticker_is_still_not_found(yahoo):
    df, src = cs.get_data("XXXNOTREAL.MI")
    assert df is None and cs.fetch_error("XXXNOTREAL.MI")[0] == "not_found"


def test_post_2002_adj_close_is_yahoos_own(yahoo):
    df, _ = cs.get_data("UNI.MI", extras=True)
    assert np.allclose(df["Adj Close"], yahoo.data["UNI.MI"].loc[df.index, "Adj Close"])
    assert not cs.data_notes("UNI.MI")["ignored_dividends"]


@pytest.mark.parametrize("suffix", ["MI", "PA", "DE", "F", "AS", "MC", "BR", "LS",
                                    "VI", "HE", "IR", "AT"])
def test_all_euro_exchanges_are_covered(suffix):
    assert cs.euro_cutoff(f"XYZ.{suffix}") == EURO


@pytest.mark.parametrize("ticker", ["AAPL", "BRK-B", "^GSPC", "VOD.L", "7203.T", "EURUSD=X"])
def test_other_markets_are_not_covered(ticker):
    assert cs.euro_cutoff(ticker) is None


# --------------------------------------------------------------------------------
# Tickers and calendar
# --------------------------------------------------------------------------------
def test_normalize_tickers():
    valid, invalid = cs.normalize_tickers("eni.mi, RACE.MI  aapl;^gspc EURUSD=X BRK-B a/b ENI.MI")
    assert valid == ["ENI.MI", "RACE.MI", "AAPL", "^GSPC", "EURUSD=X", "BRK-B"]
    assert invalid == ["A/B"]


@pytest.mark.parametrize("ticker, now, expected", [
    ("AAPL", "2026-11-28 12:00", "2026-11-27"),     # Saturday -> Friday
    ("AAPL", "2026-11-26 23:00", "2026-11-25"),     # Thanksgiving skipped
    ("AAPL", "2026-11-25 18:00", "2026-11-24"),     # session still open
    ("AAPL", "2026-11-25 22:00", "2026-11-25"),     # after the close
    ("ENI.MI", "2026-11-26 18:00", "2026-11-26"),   # US holiday not applied in Milan
    ("ENI.MI", "2026-11-26 15:00", "2026-11-25"),   # Milan intraday
    ("ENI.MI", "2026-12-24 20:00", "2026-12-23"),   # Christmas Eve: Milan closed in 2026
    ("ENI.MI", "2027-12-24 20:00", "2027-12-24"),   # and open from 2027
    ("SAP.DE", "2026-12-28 10:00", "2026-12-23"),   # nothing from Thursday to Sunday
    ("SAP.DE", "2027-12-24 20:00", "2027-12-23"),
    ("AZN.L", "2026-12-24 20:00", "2026-12-24"),    # a half day is a session
    ("AZN.L", "2026-12-28 20:00", "2026-12-24"),    # Boxing Day substitute
    ("AAPL", "2026-12-28 10:00", "2026-12-24"),
    ("MC.PA", "2026-12-25 20:00", "2026-12-25"),    # no calendar: weekends only
])
def test_expected_last_session(ticker, now, expected):
    assert cs.expected_last_session(ticker, ts(now)) == pd.Timestamp(expected)


@pytest.mark.parametrize("market, year, official", [
    # Borsa Italiana, "Calendario delle negoziazioni" (After Hours closures excluded)
    ("MI", 2026, "01-01 04-03 04-06 05-01 12-24 12-25 12-31"),
    ("MI", 2027, "01-01 03-26 03-29"),
    # Deutsche Börse, trading calendar of Xetra and Börse Frankfurt
    ("DE", 2026, "01-01 04-03 04-06 05-01 12-24 12-25 12-31"),
    ("DE", 2027, "01-01 03-26 03-29 12-24 12-31"),
    # London Stock Exchange, business days (the bank holidays of gov.uk)
    ("L", 2026, "01-01 04-03 04-06 05-04 05-25 08-31 12-25 12-28"),
    ("L", 2027, "01-01 03-26 03-29 05-03 05-31 08-30 12-27 12-28"),
])
def test_closed_weekdays_are_those_of_the_official_calendars(market, year, official):
    days = pd.bdate_range(f"{year}-01-01", f"{year}-12-31")
    closed = [f"{d:%m-%d}" for d in days if not cs.is_session_day(f"X.{market}", d.date())]
    assert closed == official.split()


# --------------------------------------------------------------------------------
# Update rules
# --------------------------------------------------------------------------------
TST_FULL = make_history("2026-10-01", "2026-11-27")     # Yahoo's history "later"


@pytest.fixture
def tst(yahoo):
    yahoo.data["TST"] = TST_FULL.loc[:"2026-11-25"]        # ... and as of the 25th
    return yahoo


def test_default_download_is_plain_ohlcv_without_partial_bar(tst):
    df, src = cs.get_data("TST", now=ts("2026-11-25 18:00"))     # 25th still open
    assert src == "downloaded" and list(df.columns) == OHLCV
    assert df.index.max() == pd.Timestamp("2026-11-24")


def test_up_to_date_cache_does_not_download(tst):
    cs.get_data("TST", now=ts("2026-11-25 18:00"))
    tst.calls.clear()
    assert cs.get_data("TST", now=ts("2026-11-25 18:00"))[1] == "cache"
    assert not tst.calls


def test_extras_requested_later_trigger_full_download(tst):
    cs.get_data("TST", now=ts("2026-11-25 22:00"))
    df, src = cs.get_data("TST", extras=True, now=ts("2026-11-25 22:00"))
    assert src == "extended" and cs.has_extras(df)


def test_incremental_update_keeps_extras(tst):
    cs.get_data("TST", extras=True, now=ts("2026-11-25 22:00"))
    tst.data["TST"] = TST_FULL
    tst.calls.clear()
    df, src = cs.get_data("TST", now=ts("2026-11-27 22:00"))
    assert src == "updated" and cs.has_extras(df) and tst.calls == [("TST", "inc")]


def test_split_triggers_full_redownload(tst):
    cs.get_data("TST", now=ts("2026-11-25 22:00"))
    new = TST_FULL.copy()
    new[["Open", "High", "Low", "Close", "Adj Close"]] /= 10
    tst.data["TST"] = new
    df, src = cs.get_data("TST", now=ts("2026-11-27 22:00"))
    assert src == "redownloaded"
    assert df["Close"].pct_change().abs().max() < 0.5


def test_empty_check_not_repeated_within_the_hour(tst):
    cs.get_data("TST", now=ts("2026-11-25 22:00"))       # Yahoo has nothing after the 25th
    tst.calls.clear()
    cs.get_data("TST", now=ts("2026-11-27 22:00"))       # (26th = Thanksgiving)
    cs.get_data("TST", now=ts("2026-11-27 22:00"))
    assert len(tst.calls) == 1


def test_unknown_ticker_is_reported_as_not_found(yahoo):
    df, src = cs.get_data("XXXNOTREAL")
    assert df is None and src == "empty"
    assert cs.fetch_error("XXXNOTREAL")[0] == "not_found"


# --------------------------------------------------------------------------------
# Data hygiene for non-euro markets (safety net)
# --------------------------------------------------------------------------------
def test_bogus_dividend_on_other_market_is_ignored(yahoo):
    yahoo.data["UNI"] = yahoo.data["UNI.MI"]           # same data, non-euro ticker
    df, _ = cs.get_data("UNI", extras=True)
    assert df.index.min() < EURO
    assert (df["Adj Close"] > 0).all()
    assert len(cs.data_notes("UNI")["ignored_dividends"]) == 11


def test_consistent_data_is_left_untouched():
    clean = make_history("2020-01-01", "2020-06-30", dividends={"2020-03-02": 1.0})
    clean = cs._clean_frame(clean)
    same, ignored = cs.sanitize_extras(clean)
    assert not ignored and same["Adj Close"].equals(clean["Adj Close"])


# --------------------------------------------------------------------------------
# Export / delete
# --------------------------------------------------------------------------------
def test_export_and_delete(yahoo):
    cs.get_data("AAPL", extras=True)
    cs.get_data("ENI.MI")
    assert cs.export_frame("AAPL").to_csv(date_format="%Y-%m-%d").encode().splitlines()[0] == b"Date,Open,High,Low,Close,Volume"
    assert cs.export_frame("AAPL", extended=True).to_csv(date_format="%Y-%m-%d").encode().splitlines()[0] == \
        b"Date,Open,High,Low,Close,Adj Close,Volume,Dividends"
    assert cs.export_frame("ENI.MI", extended=True).to_csv(date_format="%Y-%m-%d").encode().splitlines()[0] == \
        b"Date,Open,High,Low,Close,Volume"                  # no extras cached
    cs.delete_cached_ticker("AAPL")
    assert "AAPL" not in cs.cached_tickers()


def test_adj_close_matches_backward_adjustment_formula():
    """recompute_adj_close == README formula:
    AP'_t = P_t * prod_{tau=t}^{T} (1 - D_{tau+1} / P_tau), D_{T+1} = 0,
    and its return equals P_t / (P_{t-1} - D_t) - 1."""
    df = make_history("2020-01-01", "2020-12-31",
                      dividends={"2020-03-02": 1.0, "2020-06-01": 0.8, "2020-09-01": 1.2})
    P, D = df["Close"].to_numpy(), df["Dividends"].to_numpy()
    T = len(P) - 1
    D_next = np.append(D[1:], 0.0)                       # D_{tau+1}, with D_{T+1} = 0
    expected = np.array([P[t] * np.prod(1 - D_next[t:] / P[t:]) for t in range(T + 1)])
    got = cs.recompute_adj_close(df).to_numpy()
    assert np.allclose(got, expected)
    assert got[-1] == P[-1] and (got <= P + 1e-12).all()
    r = got[1:] / got[:-1] - 1
    assert np.allclose(r, P[1:] / (P[:-1] - D[1:]) - 1)


def test_corrupt_cache_file_is_rebuilt_not_fatal(yahoo):
    (cs.CACHE_DIR / "AAPL.parquet").write_bytes(b"not a parquet file")
    (cs.CACHE_DIR / "AAPL.json").write_text('{"schema": 3}')
    __import__("workspace").add_assets(["AAPL"])
    ov = cs.cache_overview().set_index("Ticker")           # listed, with its error
    assert ov.at["AAPL", "Error"]
    df, src = cs.get_data("AAPL")                           # no exception
    assert src == "downloaded" and len(df) > 0
    assert cs.load_cache("AAPL")[0] is not None             # file rebuilt


def test_display_name_survives_updates_and_never_renames_the_ticker(yahoo):
    full = _drop_last_rows(yahoo, "^892400-USD-STRD", 3)
    cs.get_data("^892400-USD-STRD",
                now=ts(str(yahoo.data["^892400-USD-STRD"].index[-1].date()) + " 23:00"))
    cs.set_user_info("^892400-USD-STRD", name="My world index")
    yahoo.data["^892400-USD-STRD"] = full
    df, src = cs.get_data("^892400-USD-STRD")                  # incremental update
    assert src == "updated" and df.index.max() == full.index.max()
    cs.get_data("^892400-USD-STRD", force=True)                # full re-download
    assert cs.display_name("^892400-USD-STRD") == "My world index"
    ov = cs.cache_overview().set_index("Ticker")
    assert ov.at["^892400-USD-STRD", "Name"] == "My world index"
    assert (cs.CACHE_DIR / "^892400-USD-STRD.parquet").exists()
    cs.set_user_info("^892400-USD-STRD", name="")              # cleared -> known default
    assert cs.display_name("^892400-USD-STRD") == "MSCI ACWI (USD, standard)"


@pytest.mark.parametrize("ticker, ccy", [("^892400-USD-STRD", "USD"), ("EURUSD=X", "USD"),
                                         ("USDEUR=X", "EUR"), ("^123456-EUR-NET", "EUR")])
def test_currency_inferred_from_symbol(tmp_path, monkeypatch, ticker, ccy):
    monkeypatch.setattr(cs, "CACHE_DIR", tmp_path)
    assert cs.ticker_currency(ticker) == ccy


YAHOO_INFO = {"AAPL": {"name": "Apple Inc.", "type": "Stock", "currency": "USD",
                       "sector": "Technology", "industry": "Consumer Electronics"}}


def test_asset_info_stored_on_download_and_backfilled(yahoo, monkeypatch):
    monkeypatch.setattr(cs, "fetch_info", lambda t: dict(YAHOO_INFO.get(t, {})))
    cs.get_data("AAPL")
    assert cs.asset_info("AAPL") == {**YAHOO_INFO["AAPL"], "country": "United States"}  # catalog
    # a ticker cached by an older version (no info) gets it on its next use
    # that contacts Yahoo anyway (a new session); current cached data is served
    # without any request (cache-first)
    cs._update_meta("AAPL", {"info": None})
    assert cs.asset_info("AAPL")["sector"] is None
    yahoo.calls.clear()
    cs.get_data("AAPL")
    assert cs.asset_info("AAPL")["sector"] is None and yahoo.calls == []
    full = yahoo.data["AAPL"]
    cs.save_cache("AAPL", cs.load_cache("AAPL")[0].iloc[:-1], cs._read_meta("AAPL"))
    cs._update_meta("AAPL", {"info": None, "empty_check": None})
    yahoo.data["AAPL"] = full
    assert cs.get_data("AAPL")[1] == "updated"
    assert cs.asset_info("AAPL")["sector"] == "Technology"


def test_user_values_override_yahoo_and_survive_refreshes(yahoo, monkeypatch):
    monkeypatch.setattr(cs, "fetch_info", lambda t: dict(YAHOO_INFO.get(t, {})))
    cs.get_data("AAPL")
    cs.set_user_info("AAPL", name="Apple", sector="Big Tech", currency="eur")
    for _ in range(2):
        info = cs.asset_info("AAPL")
        assert (info["name"], info["sector"], info["currency"], info["type"]) == \
            ("Apple", "Big Tech", "EUR", "Stock")
        cs.get_data("AAPL", force=True)          # full re-download
        cs.refresh_info("AAPL")                  # Cache tab "Update"
    assert cs.asset_info("AAPL", auto_only=True)["sector"] == "Technology"
    cs.set_user_info("AAPL", sector="")          # cleared -> Yahoo's value again
    assert cs.asset_info("AAPL")["sector"] == "Technology"
    ov = cs.cache_overview().set_index("Ticker")
    assert ov.at["AAPL", "Name"] == "Apple" and ov.at["AAPL", "Type"] == "Stock"


def test_user_info_on_imported_history(yahoo):
    cs.save_imported("MYFUND", yahoo.data["AAPL"][OHLCV].tail(300))
    assert cs.asset_info("MYFUND")["currency"] is None
    cs.set_user_info("MYFUND", currency="USD", type="Fund", name="My fund")
    assert cs.ticker_currency("MYFUND") == "USD"
    assert cs.cache_overview().set_index("Ticker").at["MYFUND", "Type"] == "Fund"


@pytest.mark.parametrize("ticker", ["PIMCO-INCOME-WITH-ADJ-DIV", "VANGUARD500-WITH-ADJ-DIV",
                                    "MY-FUND-ABC-X"])
def test_no_fake_currency_from_file_names(tmp_path, monkeypatch, ticker):
    """Regression: 'ADJ' was taken as a currency from imported file names."""
    monkeypatch.setattr(cs, "CACHE_DIR", tmp_path)
    assert cs.ticker_currency(ticker) is None


def test_types_inferred_for_fx_and_indices(tmp_path, monkeypatch):
    monkeypatch.setattr(cs, "CACHE_DIR", tmp_path)
    assert cs.asset_info("USDEUR=X")["type"] == "Currency"
    assert cs.asset_info("^GSPC")["type"] == "Index"


def test_validate_info_against_yahoo(yahoo, monkeypatch):
    monkeypatch.setattr(cs, "fetch_info", lambda t: dict(YAHOO_INFO.get(t, {})))
    monkeypatch.setattr(cs, "currency_on_yahoo", lambda c: c in ("USD", "EUR", "GBp"))
    cs.get_data("AAPL")
    # values Yahoo does not use are rejected
    assert cs.validate_info("AAPL", "sector", "Tech stuff")[0] is False
    assert cs.validate_info("AAPL", "type", "Share")[0] is False
    assert cs.validate_info("AAPL", "currency", "XYZ")[0] is False
    assert cs.validate_info("AAPL", "currency", "SEK")[0] is False    # no Yahoo FX rate
    # valid values: accepted; a note when they differ from what Yahoo reports
    assert cs.validate_info("AAPL", "sector", "Technology") == (True, None)
    ok, msg = cs.validate_info("AAPL", "sector", "Energy")
    assert ok and "Yahoo Finance reports sector 'Technology'" in msg
    assert cs.validate_info("AAPL", "currency", "EUR")[0] is True
    assert cs.validate_info("AAPL", "name", "anything") == (True, None)
    assert "Technology" in cs.YF_SECTORS and len(cs.YF_SECTORS) == 11


def test_file_memory_rereads_changed_files_and_returns_copies(yahoo):
    """Metadata and prices are kept in memory between reruns, but a file changed on
    disk is read again, and changing a returned object never alters the memory."""
    cs.get_data("AAPL")
    df1, meta1 = cs.load_cache("AAPL")
    meta1["name"] = "mutated"
    df1.iloc[0, 0] = -1.0
    df2, meta2 = cs.load_cache("AAPL")
    assert meta2.get("name") != "mutated" and df2.iloc[0, 0] != -1.0
    cs.set_user_info("AAPL", name="Apple (mine)")              # rewrites the JSON
    assert cs.asset_info("AAPL")["name"] == "Apple (mine)"
    cs.set_user_info("AAPL", name="Apple (mine 2)")
    assert cs.asset_info("AAPL")["name"] == "Apple (mine 2)"


def test_fetch_info_falls_back_when_yahoo_refuses_ticker_info(monkeypatch):
    """On servers Yahoo often refuses Ticker.info (HTTP 401 Invalid Crumb)."""
    import cache_store as cs_

    class Refused:
        def __init__(self, t):
            self.t = t

        @property
        def info(self):
            raise RuntimeError("HTTP Error 401: Invalid Crumb")

        def get_history_metadata(self):
            return {"currency": "USD", "instrumentType": "EQUITY", "longName": "Apple Inc."}

    class Search:
        def __init__(self, q, **kw):
            self.quotes = [{"symbol": q, "longname": "Apple Inc.", "quoteType": "EQUITY",
                            "sectorDisp": "Technology", "industryDisp": "Consumer Electronics",
                            "exchange": "NMS"}]
    monkeypatch.setattr(cs_.yf, "Ticker", Refused)
    monkeypatch.setattr(cs_.yf, "Search", Search)
    info = cs_.fetch_info("AAPL")
    assert info == {"name": "Apple Inc.", "type": "Stock", "sector": "Technology",
                    "industry": "Consumer Electronics", "exchange": "NMS", "currency": "USD"}


@pytest.fixture
def seeded(yahoo, tmp_path, monkeypatch):
    """A seed/ layer with AAPL and MSFT (built by the app itself), then an
    empty cache/: the seed is read in place, never copied."""
    for t in ("AAPL", "MSFT"):
        cs.get_data(t)
    seed = tmp_path / "seed"
    seed.mkdir()
    for f in list(cs.CACHE_DIR.iterdir()):
        if f.name.startswith(("AAPL.", "MSFT.")):
            f.rename(seed / f.name)
    monkeypatch.setattr(cs, "SEED_DIR", seed)
    monkeypatch.delenv("OHLCV_NO_SEED", raising=False)
    yahoo.calls.clear()
    return seed


def _snapshot(d):
    return sorted((f.name, f.stat().st_mtime_ns) for f in d.iterdir())


def test_seed_is_read_in_place_and_never_written(seeded):
    before = _snapshot(seeded)
    assert {"AAPL", "MSFT"} <= set(cs.cached_tickers())
    assert not any(f.name.startswith(("AAPL.", "MSFT.")) for f in cs.CACHE_DIR.iterdir())
    df, meta = cs.load_cache("AAPL")
    assert df is not None and len(df) == meta["rows"]
    assert cs.load_column("AAPL", "Close").equals(df["Close"])
    assert cs.load_dates("MSFT").equals(cs.load_cache("MSFT")[0].index)
    assert "AAPL" in set(cs.cache_overview()["Ticker"])
    assert _snapshot(seeded) == before                      # nothing copied, nothing written


def test_cache_has_priority_over_seed(seeded, yahoo):
    cs.get_data("AAPL", force=True)                         # writes cache/AAPL.*
    assert (cs.CACHE_DIR / "AAPL.parquet").exists()
    cs.set_user_info("AAPL", name="Mine")
    assert cs.asset_info("AAPL")["name"] == "Mine"
    assert cs.load_cache("AAPL")[0] is not None


def test_seed_tickers_are_core_data_and_protected(seeded):
    """Everything in seed/ is core data: in every user's cache, never removed."""
    before = _snapshot(seeded)
    assert cs.delete_cached_ticker("AAPL") is False
    assert "AAPL" in cs.cached_tickers() and cs.load_cache("AAPL")[0] is not None
    assert _snapshot(seeded) == before                      # seed untouched


def test_no_seed_env_hides_the_seed(seeded, monkeypatch):
    monkeypatch.setenv("OHLCV_NO_SEED", "1")
    assert "AAPL" not in cs.cached_tickers() and cs.load_cache("AAPL")[0] is None


def test_missing_seed_dir_is_harmless(yahoo, tmp_path, monkeypatch):
    monkeypatch.setattr(cs, "SEED_DIR", tmp_path / "nowhere")
    monkeypatch.delenv("OHLCV_NO_SEED", raising=False)
    assert cs.cached_tickers() == [] and cs.load_cache("AAPL")[0] is None


def test_selective_parquet_reads(yahoo, monkeypatch):
    cs.get_data("AAPL", extras=True)
    calls = []
    real = cs._pq_columns

    def spy(path, columns):
        calls.append(columns)
        return real(path, columns)
    monkeypatch.setattr(cs, "_pq_columns", spy)
    cs._FILE_MEMO["column"].clear()
    s = cs.load_column("AAPL", "Adj Close")
    d = cs.load_dates("AAPL")
    assert calls == [["Adj Close"], []]                      # one column, then the index only
    assert s.name == "Adj Close" and len(s) == len(d)
    cs.load_column("AAPL", "Adj Close")                      # memo: no new read
    assert len(calls) == 2
    assert cs.load_column("AAPL", "Nope") is None


def test_memo_is_bounded_and_invalidated_on_change(yahoo, monkeypatch):
    monkeypatch.setitem(cs._MEMO_LIMITS, "column", 2)
    cs._FILE_MEMO["column"].clear()
    for t in ("AAPL", "MSFT", "ENI.MI"):
        cs.get_data(t)
        cs.load_column(t, "Close")
    assert len(cs._FILE_MEMO["column"]) <= 2
    old = cs.load_column("AAPL", "Close")
    df = cs.load_cache("AAPL")[0].iloc[:-5]
    cs.save_cache("AAPL", df, {})
    assert len(cs.load_column("AAPL", "Close")) == len(old) - 5   # new file read


def test_concurrent_atomic_writes_never_leave_partial_files(tmp_path):
    import threading
    target = tmp_path / "x.json"
    payloads = [json.dumps({"n": i, "pad": "x" * 20000}) for i in range(8)]

    failures = []

    def writer(text):
        try:
            for _ in range(20):
                cs._atomic_write(target, lambda p, t=text: p.write_text(t))
        except Exception as e:                              # noqa: BLE001
            failures.append(e)
    threads = [threading.Thread(target=writer, args=(t,)) for t in payloads]
    for th in threads:
        th.start()
    errors = []
    for _ in range(200):                                    # readers meanwhile
        try:
            if target.exists():
                assert target.read_text() in payloads
        except PermissionError:                             # Windows: file being replaced
            pass
        except AssertionError as e:
            errors.append(e)
    for th in threads:
        th.join()
    assert not errors and not failures
    assert target.read_text() in payloads
    assert not list(tmp_path.glob("*.tmp"))                 # no temporary left behind


def test_corrupt_metadata_is_treated_as_missing(yahoo):
    cs.get_data("AAPL")
    (cs.CACHE_DIR / "AAPL.json").write_text("{not json")
    cs._FILE_MEMO["json"].clear()
    assert isinstance(cs._read_meta("AAPL"), dict)
    cs.cache_overview()                                     # no exception


def test_windows_reserved_ticker_names(yahoo):
    """CON.DE (Continental): Windows forbids files named CON.*"""
    assert cs.file_stem("CON.DE") == "_CON.DE" and cs.file_stem("ENI.MI") == "ENI.MI"
    assert cs.ticker_of("_CON.DE") == "CON.DE" and cs.ticker_of("_X") == "_X"
    yahoo.data["CON.DE"] = make_history("2020-01-01", cs.expected_last_session("CON.DE"))
    df, src = cs.get_data("CON.DE")
    assert src == "downloaded" and not df.empty
    assert (cs.CACHE_DIR / "_CON.DE.parquet").exists()
    assert "CON.DE" in cs.cached_tickers()
    cs.delete_cached_ticker("CON.DE")
    assert "CON.DE" not in cs.cached_tickers()


def test_sector_list_is_yahoos():
    const = pytest.importorskip("yfinance.const")
    assert cs.YF_SECTORS == sorted(const.SECTOR_INDUSTY_MAPPING)


# --- Yahoo rate limit ------------------------------------------------------------------------------
def _rate_limited_then_ok(yahoo, monkeypatch, fails):
    """yf.download answers 'Too Many Requests' `fails` times, then normally."""
    import logging
    real, n = yahoo.download, {"calls": 0}

    def flaky(ticker, *a, **k):
        n["calls"] += 1
        if n["calls"] <= fails:
            logging.getLogger("yfinance").error(
                f"['{ticker}']: YFRateLimitError('Too Many Requests. Rate limited. "
                "Try after a while.')")
            return pd.DataFrame()
        return real(ticker, *a, **k)
    monkeypatch.setattr(cs.yf, "download", flaky)
    waits = []
    monkeypatch.setattr(cs, "_sleep", waits.append)
    return n, waits


def test_rate_limited_download_is_retried_after_waiting(yahoo, monkeypatch):
    n, waits = _rate_limited_then_ok(yahoo, monkeypatch, fails=2)
    df, src = cs.get_data("AAPL")
    assert src == "downloaded" and not df.empty
    assert n["calls"] == 3 and waits[:2] == list(cs.RATE_LIMIT_WAITS[:2])
    assert cs._info_paused()                       # optional info calls paused meanwhile


def test_rate_limit_that_persists_is_reported(yahoo, monkeypatch):
    n, waits = _rate_limited_then_ok(yahoo, monkeypatch, fails=99)
    df, src = cs.get_data("AAPL")
    assert df is None
    assert cs.fetch_error("AAPL")[0] == "rate_limited"
    assert n["calls"] == len(cs.RATE_LIMIT_WAITS) + 1


def test_yahoo_calls_are_spaced(monkeypatch):
    t = {"now": 100.0}
    waits = []
    monkeypatch.setattr(cs, "_clock", lambda: t["now"])
    monkeypatch.setattr(cs, "_sleep", lambda s: (waits.append(s), t.__setitem__("now", t["now"] + s)))
    monkeypatch.setattr(cs, "YAHOO_MIN_INTERVAL", 0.6)
    monkeypatch.setitem(cs._YAHOO, "last", 0.0)
    cs._yahoo_gate()
    cs._yahoo_gate()
    t["now"] += 1.0
    cs._yahoo_gate()
    assert waits == [pytest.approx(0.6)]


def test_yahoo_calls_slow_down_after_a_rate_limit(monkeypatch):
    t = {"now": 100.0}
    waits = []
    monkeypatch.setattr(cs, "_clock", lambda: t["now"])
    monkeypatch.setattr(cs, "_sleep", lambda s: (waits.append(s), t.__setitem__("now", t["now"] + s)))
    monkeypatch.setattr(cs, "YAHOO_MIN_INTERVAL", 0.25)
    monkeypatch.setattr(cs, "YAHOO_SLOW_INTERVAL", 1.0)
    monkeypatch.setitem(cs._YAHOO, "last", 0.0)
    monkeypatch.setitem(cs._YAHOO, "info_off_until", 0.0)
    cs._yahoo_gate()
    cs._yahoo_gate()                                    # normal pace
    cs._pause_info()                                    # a 429 was answered
    cs._yahoo_gate()                                    # slow pace for the cooldown
    t["now"] += cs.INFO_COOLDOWN_S
    cs._yahoo_gate()
    cs._yahoo_gate()                                    # back to the normal pace
    assert waits == [pytest.approx(0.25), pytest.approx(1.0), pytest.approx(0.25)]


def test_info_is_skipped_while_rate_limited(monkeypatch):
    calls = []
    monkeypatch.setattr(cs.yf, "Ticker", lambda t: calls.append(t))
    monkeypatch.setitem(cs._YAHOO, "info_off_until", cs._clock() + 60)
    assert cs.fetch_info("AAPL") == {} and not calls


def test_newer_seed_wins_over_an_older_local_copy(seeded, yahoo):
    full = cs.load_cache("AAPL")[0]
    cs.save_cache("AAPL", full.iloc[:-10], {})                          # old local copy
    cs.set_user_info("AAPL", name="Mine")
    assert len(cs.load_cache("AAPL")[0]) == len(full)                   # seed is newer: used
    assert cs.asset_info("AAPL")["name"] == "Mine"                      # user's name kept
    cs.set_user_info("AAPL", sector="Tech")                            # edit: still the seed data
    assert len(cs.load_cache("AAPL")[0]) == len(full)
    assert cs.asset_info("AAPL")["name"] == "Mine"
    imp = full.iloc[:-10]                         # a CSV with the symbol of a core series:
    with pytest.raises(ValueError, match="core series"):        # refused, never replaces it
        cs.save_imported("AAPL", imp)
    assert len(cs.load_cache("AAPL")[0]) == len(full)


def test_labels_set_after_download_are_private_and_available_immediately(yahoo):
    df, _ = cs.get_data("AAPL")
    assert not df.empty
    cs.set_user_info("AAPL", country="WORLD", currency="GBp")
    assert cs.asset_info("AAPL")["country"] == "WORLD"
    assert cs.ticker_currency("AAPL") == "GBp"
    assert cs.asset_info("AAPL", auto_only=True)["currency"] == "USD"
    assert cs.cache_overview().set_index("Ticker").at["AAPL", "Country"] == "WORLD"
    import catalog
    assert catalog.with_status().set_index("Ticker").at["AAPL", "Country"] == "WORLD"


# --- snapshots see every write of this process ------------------------------------------
def _save_history(ticker, end):
    import workspace as ws
    cs.save_cache(ticker, make_history("2020-01-01", end), {})
    ws.add_assets([ticker])


def test_a_snapshot_sees_a_write_made_inside_it():
    """The page runs under one snapshot: data saved during the run (a download,
    a legacy cache converted) are read at once, not the remembered metadata."""
    _save_history("SNAP", "2024-06-28")
    with cs.snapshot():
        assert cs._read_meta_ro("SNAP")["to"] == "2024-06-28"
        _save_history("SNAP", "2024-12-31")
        assert cs._read_meta_ro("SNAP")["to"] == "2024-12-31"


def test_a_snapshot_sees_a_write_made_by_a_worker_thread():
    """Download workers run in their own thread (without the page's snapshot):
    the process-wide write counter still clears what the page remembered."""
    import threading
    import workspace as ws
    _save_history("SNAP", "2024-06-28")
    space = ws.space()
    with cs.snapshot():
        assert cs._read_meta_ro("SNAP")["to"] == "2024-06-28"

        def worker():
            with ws.bound(space):
                _save_history("SNAP", "2024-12-31")
        t = threading.Thread(target=worker)
        t.start()
        t.join()
        assert cs._read_meta_ro("SNAP")["to"] == "2024-12-31"
