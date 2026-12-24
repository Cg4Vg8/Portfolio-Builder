"""
Problems found by using the app in a browser, page by page (22-23 December 2026):
one test each. Every one fails on the version it was found in (3897784).
"""
import datetime as dt
import io
import itertools
import json
import re
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import test_tab_markowitz as mkt
from conftest import app_sources, make_history, open_tab
from streamlit.testing.v1 import AppTest
from test_tab_black_litterman import bl_app  # noqa: F401  (a fixture)

from app import ui
from data import cache_store as cs
from data import catalog, csv_import, index_groups, indices
from data import market_update as mu
from data import saved_portfolios as sp
from data import watchlists as wl
from engine import black_litterman_settings as bs
from engine import frontier as fr
from engine import fx, rates

APP = str(Path(__file__).resolve().parents[1] / "ohlcv_app.py")


def captions(at):
    return " | ".join(c.value for c in at.caption)


def button(at, key):
    return at.button(key=key)


@pytest.fixture
def app(yahoo):
    """The app, with more titles on Yahoo: of the catalog or not."""
    for t, base in (("MSFT", 300.0), ("GME", 20.0), ("VOO", 400.0), ("ENI.MI", 14.0),
                    ("SAP.DE", 120.0)):
        yahoo.data[t] = make_history("2012-01-02", cs.expected_last_session(t), base=base)
    cs.get_data("ESTR")
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception
    return at


# --- Watchlists ---------------------------------------------------------------------------
def test_a_watchlist_keeps_the_titles_outside_the_catalog_and_my_cache(app):
    """They were dropped from the selection: *Save* would have deleted them, and
    *Download missing data* and *Open in Markowitz* left them out."""
    listed = ["VOO", "SAP.DE", "GME", "AAPL"]
    assert not {"VOO", "GME"} & set(catalog.load()["Ticker"])
    data = wl.save("Mix", listed)
    open_tab(app, "Watchlists")
    assert "**4** in the watchlist" in captions(app)
    assert "(4)" in button(app, "btn_wl_missing").label          # none downloaded yet
    assert "(4)" in button(app, "btn_wl_to_mk").label
    assert button(app, "btn_wl_save").disabled                      # nothing changed
    table = app.dataframe[0].value
    assert list(table["Ticker"][:4]) == listed and table["Select"][:4].all()  # listed first
    assert not table["Select"][4:].any() and table["Ticker"].is_unique
    assert set(table["Cache"][:4]) == {"Not downloaded"}
    # one title of the catalog out, one in, saved: the others stay
    key = f"wl_ed_{data['id']}"
    app.session_state[f"{key}_sel"] = {"VOO", "GME", "AAPL", "MSFT"}
    app.run()
    button(app, "btn_wl_save").click().run()
    assert wl.load("Mix")["tickers"] == ["VOO", "GME", "AAPL", "MSFT"]
    assert "**4** in the watchlist" in captions(app) and not app.exception
    button(app, "btn_wl_missing").click().run()
    assert set(wl.load("Mix")["tickers"]) <= set(cs.cached_tickers())
    button(app, "btn_wl_to_mk").click().run()
    assert set(app.session_state["mk_assets"]) == {"VOO", "GME", "AAPL", "MSFT"}


def test_a_title_taken_out_of_a_watchlist_can_be_put_back_before_saving(app):
    data = wl.save("Mix", ["GME", "AAPL"])
    open_tab(app, "Watchlists")
    app.session_state[f"wl_ed_{data['id']}_sel"] = {"AAPL"}
    app.run()
    assert "GME" in list(app.dataframe[0].value["Ticker"]) and "Unsaved changes" in captions(app)
    button(app, "btn_wl_save").click().run()
    assert wl.load("Mix")["tickers"] == ["AAPL"]
    assert "GME" not in list(app.dataframe[0].value["Ticker"])        # nowhere else: no row


def test_watchlist_dates_are_readable(app):
    wl.save("Mix", ["AAPL"])
    open_tab(app, "Watchlists")
    line = next(m.value for m in app.markdown if m.value.startswith("**Assets**"))
    assert re.fullmatch(r"\*\*Assets\*\* · created \d{4}-\d\d-\d\d \d\d:\d\d · modified "
                        r"\d{4}-\d\d-\d\d \d\d:\d\d", line)


def test_an_imported_watchlist_always_finds_a_free_name():
    wl.save("Banks", ["AAPL"])
    names = [wl.save_imported("banks", ["MSFT"])["name"] for _ in range(3)]
    assert names == ["banks (imported)", "banks (imported 2)", "banks (imported 3)"]
    assert wl.load("Banks")["tickers"] == ["AAPL"]                   # mine is kept
    long = "x" * wl.MAX_NAME
    wl.save(long, ["AAPL"])
    assert wl.save_imported(long, ["AAPL"])["name"].endswith("x (imported)")


def test_reading_a_watchlist_file():
    # a table: its Ticker column, wherever it is, and never the names
    raw = b"Name,Ticker,Weight\nApple Inc.,AAPL,40%\nEni,ENI.MI,60%\n"
    assert wl.read_import(raw, "a.csv") == ("a", ["AAPL", "ENI.MI"], [])
    # one line with several tickers: all of them
    assert wl.read_import(b"AAPL, MSFT, KO", "b.txt")[1] == ["AAPL", "MSFT", "KO"]
    assert wl.read_import(b"Ticker\nAAPL\nnot a ticker\n", "c.csv") == (
        "c", ["AAPL"], ["NOT A TICKER"])
    with pytest.raises(ValueError, match="no tickers"):
        wl.read_import(b"Ticker\n", "d.csv")


# --- lists of tickers ------------------------------------------------------------------------
@pytest.mark.parametrize("raw, valid, invalid", [
    (b"Ticker\nAAPL\nnvda\nAAPL\nnot a ticker\n", ["AAPL", "NVDA"], ["NOT A TICKER"]),
    (b"Ticker;Name\nENI.MI;Eni S.p.A.\nSAP.DE;SAP\n", ["ENI.MI", "SAP.DE"], []),
    (b"AAPL,Apple Inc.\nMSFT,Microsoft\n", ["AAPL", "MSFT"], []),
    (b"AAPL MSFT\nKO; PG\n", ["AAPL", "MSFT", "KO", "PG"], []),
    ("Ticker\nENI.MI\n".encode("utf-16"), ["ENI.MI"], []),
])
def test_only_tickers_are_read_from_a_list(raw, valid, invalid):
    """"not a ticker" became the tickers NOT and A."""
    assert csv_import.parse_ticker_list(raw) == (valid, invalid)


# --- CSV histories -----------------------------------------------------------------------------
def history(n=260):
    idx = pd.bdate_range("2019-01-02", periods=n)
    close = np.round(100 + 5 * np.sin(np.arange(n) / 9) + np.arange(n) / 50, 2)
    return pd.DataFrame({"Close": close}, index=pd.Index(idx, name="Date"))


@pytest.mark.parametrize("kw", [
    {"date_format": "%d/%m/%Y"}, {"date_format": "%d-%m-%Y"}, {"date_format": "%d.%m.%Y"},
    {"date_format": "%m/%d/%Y"}, {"date_format": "%Y/%m/%d"}, {"date_format": "%Y%m%d"},
    {"date_format": "%d/%m/%y"}, {"date_format": "%Y-%m-%d 00:00:00+01:00"},
    {"date_format": "%d %b %Y"}, {"date_format": "%d/%m/%Y", "sep": ";", "decimal": ","},
    {"date_format": "%d.%m.%Y", "sep": "\t", "decimal": ","},
])
def test_every_row_of_a_csv_keeps_its_date_and_price(kw):
    """Day-first dates were read month-first: 104 rows of 254 kept, with day and
    month swapped, and no message; semicolons and decimal commas were refused."""
    want = history()
    got, notes = csv_import.read_history_csv(io.BytesIO(want.to_csv(**kw).encode()))
    assert list(got.index) == list(want.index)
    assert np.allclose(got["Close"], want["Close"])
    assert not any("left out" in n for n in notes)


def test_italian_column_names_thousands_and_volumes():
    raw = ('"Data","Ultimo","Apertura","Massimo","Minimo","Vol.","Var. %"\n'
           '"22.12.2026","34.567,12","34.500,00","34.600,10","34.400,00","1,23M","0,45%"\n'
           '"21.12.2026","34.412,00","34.300,00","34.500,00","34.200,00","456,7K","-0,1%"\n')
    df, notes = csv_import.read_history_csv(io.BytesIO(raw.encode("utf-8-sig")))
    assert list(df.index) == [pd.Timestamp("2026-12-21"), pd.Timestamp("2026-12-22")]
    assert df.iloc[1].tolist() == [34500.0, 34600.1, 34400.0, 34567.12, 1_230_000.0]
    assert notes == ["dates read as day/month/year", "decimal comma"]


@pytest.mark.parametrize("raw, why", [
    (b"Date,Close\n01/02/2019,10.5\n02/02/2019,10.6\n", "day/month or as month/day"),
    (b"Date,Close\n31/01/2019,10.5\n01/31/2019,10.6\n", "two different orders"),
    (b"Date,Close\n2019-01-02,10.5\n03/01/2019,10.6\n", "different ways"),
    (b"Data,Prezzo\n02/01/2019,102,09\n31/01/2019,99,55\n", "semicolons"),
    (b"Date;NAV\n2019-01-02;10.234\n2019-01-03;10.250\n", "two ways"),
    (b'Date,NAV\n2019-01-02,"1,234"\n2019-01-03,"1,250"\n', "two ways"),
    (b"Date;NAV\n2019-01-02;10,2\n2019-01-03;10.2\n", "two ways"),
    (b"", "empty"), (b"\n  \n", "empty"), (b"Date,Close\n", "no rows"),
    (b"PK\x03\x04\x14\x00", "not a text file"), (bytes(range(256)), "not a text file"),
])
def test_a_csv_that_cannot_be_read_for_sure_is_refused_with_the_reason(raw, why):
    with pytest.raises(ValueError, match=why):
        csv_import.read_history_csv(io.BytesIO(raw))


def test_rows_left_out_of_a_csv_are_reported():
    raw = (b"Date,Close\n2019-01-02,10\nn/a,11\n2019-01-04,0\n2019-01-05,-3\n2019-01-06,n.d.\n"
           b"2019-01-07,12\nTotal,99\n2019-01-07,13\n")
    df, notes = csv_import.read_history_csv(io.BytesIO(raw))
    assert df["Close"].tolist() == [10, 13]
    said = " | ".join(notes)
    for text in ("2 rows without a valid date left out (e.g. 'n/a')", "1 row without a number",
                 "2 rows with a price of zero or less left out", "1 row of a day already"):
        assert text in said


def test_a_csv_without_a_header_keeps_its_first_row():
    df, _ = csv_import.read_history_csv(io.BytesIO(b"2019-01-02,102.09\n2019-01-03,99.5\n"))
    assert df["Close"].tolist() == [102.09, 99.5]


def test_the_header_of_a_semicolon_file_shows_its_columns():
    raw = "Data;Chiusura;Chiusura rettificata;Dividendi\n02/01/2019;10,5;9,8;0,1\n".encode()
    assert csv_import.detect_csv_extras(raw) == (True, True)


# --- exchange rates --------------------------------------------------------------------------
def test_every_analysis_currency_is_reached_with_the_core_series_only():
    """Analyses in CHF and JPY left out every European and US title until a rate
    was downloaded by hand: the core series reach them through sterling."""
    root = Path(cs.__file__).parents[1] / "seed"
    core = {f"{p}=X": pd.read_parquet(root / f"{p}=X.parquet", columns=["Close"])["Close"]
            for p in ("EURUSD", "GBPUSD", "GBPEUR", "GBPCHF", "GBPJPY")}
    last = min(s.index.max() for s in core.values())
    days = pd.bdate_range(last - pd.DateOffset(years=5), last)
    for ccy, base in itertools.permutations(fx.BASE_CURRENCIES, 2):
        rate, how = fx.resolve_rate(ccy, base, core.get, dates=days)
        assert rate is not None and rate.notna().all(), (ccy, base, how)
        assert set(re.findall(r"[A-Z]{6}=X", how)) <= fx.rate_symbols(ccy, base)
    chf, how = fx.resolve_rate("EUR", "CHF", core.get, dates=days)
    assert how == "1/GBPEUR=X × GBPCHF=X" and 0.8 < chf.iloc[-1] < 1.2
    # the pairs that had a rate keep the one they had
    assert fx.resolve_rate("USD", "EUR", core.get, dates=days)[1] == "1/EURUSD=X"
    assert fx.resolve_rate("GBP", "CHF", core.get, dates=days)[1] == "GBPCHF=X"


def test_a_swiss_franc_analysis_accepts_european_titles(app, yahoo):
    from app import tab_markowitz as mk
    from engine import frontier as fr
    for pair, level in (("GBPEUR=X", 1.15), ("GBPCHF=X", 1.1)):
        h = make_history("2010-01-04", cs.expected_last_session(pair), base=level * 10)
        h[["Open", "High", "Low", "Close", "Adj Close"]] /= 10
        yahoo.data[pair] = h
        cs.get_data(pair)
    for t in ("ENI.MI", "SAP.DE"):
        cs.get_data(t, extras=True)
    end = cs.expected_last_session("ENI.MI")
    got = fr.universe_status(["ENI.MI", "SAP.DE"], end - pd.DateOffset(years=5), end, "CHF")
    assert set(got["Status"]) == {"Eligible"}
    # the result depends on both legs: an update of one marks it as to be redone
    assert {"GBPEUR=X", "GBPCHF=X"} <= set(mk.data_inputs(["ENI.MI"], ["EUR"], "CHF", None))


# --- Saved portfolios ------------------------------------------------------------------------
def saved(name, at="2026-12-20 10:00:00", **kw):
    """A portfolio in the list, as if saved at `at`."""
    return sp.save_allocation(name, {"weights": {"AAPL": 1.0}, "objective": "Test",
                                     "saved_at": at, **kw}, keep_date=True)


def test_saving_from_markowitz_never_replaces_a_saved_portfolio(app):
    """The same name overwrote the older portfolio without a word (the
    Black-Litterman page refused it)."""
    mine = saved("My mix")
    mkt.load(app, "AAPL, MSFT, USDEUR=X")
    mkt.calculate(mkt.choose(app, ["AAPL", "MSFT"]))
    for name in ("My mix", "  my MIX "):
        app.text_input(key="mk_save_name").set_value(name).run()
        button(app, "btn_save_portfolio").click().run()
        assert any("'My mix' already exists" in e.value for e in app.error)
        assert sp.list_allocations() == [mine] and not app.success
    assert sp.load_allocation(mine)["objective"] == "Test"
    app.text_input(key="mk_save_name").set_value("Another").run()
    button(app, "btn_save_portfolio").click().run()
    assert not app.error and sp.find("Another")


def test_saved_portfolios_are_listed_from_the_latest(app):
    """They came in the order of their random ids."""
    order = [f"p{i}" for i in range(8)]
    for i in (3, 0, 6, 1, 7, 2, 5, 4):
        saved(order[i], f"2026-12-{20 - i} 09:00:00")
    saved("a twin of p7", "2026-12-13 09:00:00")                       # same time: by name
    order.insert(7, "a twin of p7")
    assert [sp.summary(s)["name"] for s in sp.list_allocations()] == order
    open_tab(app, "Saved")
    labels = [e.label for e in app.expander if e.label.startswith(":material/work:")]
    assert [re.search(r" · (.+) — ", x)[1] for x in labels] == order


def test_the_export_of_all_portfolios_is_never_an_old_one(app):
    """The prepared file stayed the first one after a portfolio was saved or deleted."""
    saved("one")
    open_tab(app, "Saved")
    button(app, "btn_pf_all").click().run()
    assert "_pf_all" in app.session_state
    second = saved("two", "2026-12-21 10:00:00")
    app.run()
    assert "_pf_all" not in app.session_state                       # to be prepared again
    button(app, "btn_pf_all").click().run()
    assert b'"two"' in app.session_state["_pf_all"][1]
    sp.delete_allocation(second)
    app.run()
    assert "_pf_all" not in app.session_state


def test_the_import_sections_stay_open_and_show_their_result(app):
    """Without a key of its own the section closed when the list above it
    changed: the outcome, errors included, was never seen."""
    wl.save("Mix", ["AAPL"])
    open_tab(app, "Watchlists")
    assert "wl_io_open" in app.session_state
    open_tab(app, "Saved")
    app.session_state["pf_io_open"] = True
    app.session_state["_pf_msg"] = (["one"], ["x.json: not a JSON file"])
    app.run()
    assert app.session_state["pf_io_open"]
    assert [s.value for s in app.success] == ["Imported: one"]
    assert [e.value for e in app.error] == ["Not imported — x.json: not a JSON file"]


def test_an_imported_file_does_not_stay_in_the_uploader(app, monkeypatch):
    """With one good and one bad file both stayed there: a second press imported the
    good one again, as "(2)"."""
    import streamlit as st

    class Upload(io.BytesIO):
        def __init__(self, name, data):
            super().__init__(data)
            self.name = name
    good = {"schema": "portfolio-builder/portfolios", "version": 2,
            "portfolios": [{"name": "Good", "weights": {"AAPL": 0.6, "MSFT": 0.4}}]}
    bad = {**good, "portfolios": [{"name": "Bad", "weights": {"AAPL": "a"}}]}
    files, keys = [Upload("good.json", json.dumps(good).encode()),
                   Upload("bad.json", json.dumps(bad).encode())], []

    def uploader(label, key=None, **kw):
        keys.append(key)
        return files if key == keys[0] else []           # another key: an empty uploader
    open_tab(app, "Saved")
    monkeypatch.setattr(st, "file_uploader", uploader)
    app.run()
    button(app, "btn_pf_import").click().run()
    assert not app.exception and [s.value for s in app.success] == ["Imported: Good"]
    assert len(app.error) == 1 and "bad.json" in app.error[0].value
    assert keys[-1] != keys[0] and not [b for b in app.button if b.key == "btn_pf_import"]


def test_a_saved_portfolio_says_how_its_returns_were_estimated(app):
    """Only the covariance was named: a CAPM result looked like any other."""
    mkt.load(app, "AAPL, MSFT, USDEUR=X")
    at = mkt.calculate(mkt.choose(app, ["AAPL", "MSFT"]))
    at.text_input(key="mk_save_name").set_value("Mean").run()
    button(at, "btn_save_portfolio").click().run()
    data = sp.load_allocation(sp.find("Mean"))
    data["settings"].update(mk_estimator="Hybrid", mk_capm_mode="Local")
    sp.save_allocation("Model", data)
    open_tab(at, "Saved")
    for name in ("Mean", "Model"):
        at.session_state[f"pf_open_{sp.find(name)}"] = True
    at.run()
    captions = {c.value for c in at.caption if c.value.startswith("Expected returns ")}
    assert captions == {"Expected returns Hybrid Historical–CAPM · local benchmarks",
                        "Expected returns Historical arithmetic mean"} and not at.exception


def test_the_risk_free_rate_of_a_saved_portfolio_is_written_once(app):
    stems = {text: saved(f"p{i}", risk_free_rate=0.0198, risk_free=raw) for i, (raw, text) in
             enumerate({"r_f = 1.98% p.a. (custom: 2.00% effective).":
                        "risk-free 1.98% p.a. (custom: 2.00% effective)",
                        "older text": "risk-free 1.98% (older text)",
                        None: "risk-free 1.98%"}.items())}
    open_tab(app, "Saved")
    for text, stem in stems.items():
        app.session_state[f"pf_open_{stem}"] = True
    app.run()
    lines = [c.value for c in app.caption if "risk-free" in c.value]
    assert sorted(lines) == sorted(stems)


def test_a_reopened_black_litterman_portfolio_says_what_to_do(bl_app):  # noqa: F811
    at = bl_app
    button(at, "btn_bl_prior").click().run()
    at.text_input(key="bl_save_name").set_value("BL one").run()
    button(at, "btn_bl_save").click().run()
    stem = sp.find("BL one")
    open_tab(at, "Saved")
    at.session_state[f"pf_open_{stem}"] = True
    at.run()
    button(at, f"btn_load_{stem}").click().run()
    told = [i.value for i in at.info if "'BL one'" in i.value]
    assert len(told) == 1 and "Calculate market-implied returns" in told[0]
    button(at, "btn_bl_prior").click().run()
    at.run()
    assert not any("'BL one'" in i.value for i in at.info) and not at.exception


def told(at):
    return " | ".join(i.value for i in at.info)


def save_half(app):
    """A portfolio half way between the risk-free rate and the max Sharpe, saved as 'half'."""
    mkt.calculate(mkt.ready(app))
    best = app.session_state["mk_frontier"]["frontier"].tangency
    mkt.typed(app, "mk_vol_num", round(best.vol * 50, 4))
    app.text_input(key="mk_save_name").set_value("half").run()
    button(app, "btn_save_portfolio").click().run()
    return mkt.selected(app).alpha


def reopen(app, name):
    stem = sp.find(name)
    open_tab(app, "Saved")
    app.session_state[f"pf_open_{stem}"] = True
    app.run()
    button(app, f"btn_load_{stem}").click().run()
    assert not app.exception


def test_a_reopened_portfolio_says_only_what_is_true(app):
    """Under the frontier just recalculated it said "the previous frontier was discarded.
    Press Calculate frontier", and "loaded from the saved analysis" over other settings."""
    alpha = save_half(app)
    mkt.choose(app, ["AAPL", "MSFT"])
    mkt.calculate(app)                                          # another result on the page
    reopen(app, "half")
    assert mkt.selected(app).alpha == pytest.approx(alpha)
    assert "the saved point is selected again" in told(app) and "discarded" not in told(app)
    app.selectbox(key="mk_base").set_value("USD").run()          # no longer the saved one
    assert "discarded" in told(app) and "saved analysis" not in told(app)
    reopen(app, "half")
    mkt.calculate(app)
    assert "saved analysis" not in told(app) and "discarded" not in told(app)


def settle(at, how, back_to):
    """The missing titles, by a button of the page or from the Catalog."""
    if how != "catalog":
        button(at, how).click().run()
    else:
        open_tab(at, "Download")
        at.text_area(key="multi_text").set_value("ENI.MI")
        button(at, "btn_single").click().run()
        open_tab(at, back_to)
    assert not at.exception


@pytest.mark.parametrize("how, titles", [
    ("btn_mk_missing", ["AAPL", "ENI.MI", "MSFT"]), ("catalog", ["AAPL", "ENI.MI", "MSFT"]),
    ("btn_mk_missing_skip", ["AAPL", "MSFT"])])
def test_a_reopened_portfolio_waits_for_its_missing_titles(app, how, titles):
    """"The frontier is recalculated" was not true, and the saved point was lost."""
    alpha = save_half(app)
    cs.delete_cached_ticker("ENI.MI")
    reopen(app, "half")
    assert "mk_frontier" not in app.session_state
    assert "once the missing assets are downloaded or left out" in told(app)
    settle(app, how, "Markowitz")
    assert sorted(app.session_state["mk_assets"]) == titles
    assert mkt.selected(app).alpha == pytest.approx(alpha)
    assert "the saved point is selected again" in told(app)


@pytest.mark.parametrize("how", ["btn_bl_missing", "catalog"])
def test_black_litterman_takes_its_missing_titles_once_downloaded(bl_app, how):  # noqa: F811
    """It asked to download them with no button to do it, and they stayed "missing", out of
    the selection, after a download from the Catalog."""
    at = bl_app
    button(at, "btn_bl_prior").click().run()
    at.text_input(key="bl_save_name").set_value("BL one").run()
    button(at, "btn_bl_save").click().run()
    prior = at.session_state["bl_prior"]["prior"]
    cs.delete_cached_ticker("ENI.MI")
    reopen(at, "BL one")
    assert any("not in your cache: ENI.MI" in w.value for w in at.warning)
    settle(at, how, "Black-Litterman")
    assert sorted(at.session_state["bl_uni_sel"]) == ["AAPL", "ENI.MI", "MSFT"]
    assert not any("not in your cache" in w.value for w in at.warning)
    button(at, "btn_bl_prior").click().run()
    assert at.session_state["bl_prior"]["prior"] == pytest.approx(prior)


def test_a_black_litterman_portfolio_brings_only_its_assets_to_markowitz(bl_app):  # noqa: F811
    """"Assets, period, currency, risk-free choice and weight limits loaded": not true."""
    at = bl_app
    button(at, "btn_bl_prior").click().run()
    at.text_input(key="bl_save_name").set_value("BL one").run()
    button(at, "btn_bl_save").click().run()
    open_tab(at, "Markowitz")
    at.selectbox(key="mk_base").set_value("USD").run()
    at.radio(key="mk_uni_src").set_value("Saved portfolio").run()
    at.selectbox(key="mk_uni_pf").set_value(sp.find("BL one")).run()
    button(at, "btn_mk_uni_pf").click().run()
    assert at.selectbox(key="mk_base").value == "USD" and "mk_frontier" in at.session_state
    assert told(at).startswith("Assets loaded from the saved analysis 'BL one'")


def test_a_title_that_cannot_be_downloaded_says_why(app):
    """The warning came back the same, without a word; in a watchlist the failure was
    green, with the raw words of the source."""
    why = "GONE (not found on Yahoo Finance"
    mkt.load(app, "AAPL, MSFT")
    app.session_state["mk_missing"] = {"source": "watchlist 'x'", "tickers": ["GONE"]}
    app.run()
    button(app, "btn_mk_missing").click().run()
    assert any("Not downloaded: " + why in w.value for w in app.warning)
    wl.save("x", ["AAPL", "GONE"])
    open_tab(app, "Watchlists")
    button(app, "btn_wl_missing").click().run()
    assert any("Downloaded 0 of 1" in w.value and why in w.value for w in app.warning)
    assert not app.success and not app.exception


def test_a_watchlist_takes_the_place_of_a_portfolio_still_waiting(app):
    save_half(app)
    wl.save("two", ["AAPL", "MSFT"])
    cs.delete_cached_ticker("ENI.MI")
    reopen(app, "half")
    app.radio(key="mk_uni_src").set_value("Saved watchlist").run()
    app.selectbox(key="mk_uni_wl").set_value("two").run()
    button(app, "btn_mk_uni_wl").click().run()
    assert sorted(app.session_state["mk_assets"]) == ["AAPL", "MSFT"] and not app.exception
    assert "mk_frontier" not in app.session_state and "saved analysis" not in told(app)


@pytest.mark.parametrize("cached", [True, False])
def test_a_rate_in_a_watchlist_does_not_stop_the_calculation(app, cached):
    """An exchange rate, an interest rate or an index is no asset to invest in: in the
    cache it was called "not in your cache", and once downloaded it was still missing."""
    mkt.load(app, "AAPL, MSFT")
    wl.save("mix", ["AAPL", "MSFT", "USDEUR=X"])
    if cached:
        cs.get_data("USDEUR=X")
    open_tab(app, "Markowitz")
    app.radio(key="mk_uni_src").set_value("Saved watchlist").run()
    app.selectbox(key="mk_uni_wl").set_value("mix").run()
    button(app, "btn_mk_uni_wl").click().run()
    if not cached:
        assert any("not in your cache: USDEUR=X" in w.value for w in app.warning)
        button(app, "btn_mk_missing").click().run()
    assert not any("not in your cache" in w.value for w in app.warning)
    assert any(c.value.startswith("Left out") and "USDEUR=X" in c.value for c in app.caption)
    button(app, "btn_frontier").click().run()
    assert "mk_frontier" in app.session_state and not app.exception


def test_a_rate_in_a_watchlist_does_not_stop_black_litterman(bl_app):  # noqa: F811
    at = bl_app
    wl.save("mix", ["AAPL", "MSFT", "USDEUR=X"])                  # the rate is in the cache
    at.radio(key="bl_source").set_value("Saved watchlist").run()
    at.selectbox(key="bl_source_id_Saved watchlist").set_value("mix").run()
    button(at, "btn_bl_source").click().run()
    assert not any("not in your cache" in w.value for w in at.warning)
    button(at, "btn_bl_prior").click().run()
    assert at.session_state["bl_uni_sel"] == {"AAPL", "MSFT"} and "bl_prior" in at.session_state


def test_a_new_frontier_is_never_called_discarded(app):
    """A setting changed and the button pressed at once arrive in the same run."""
    mkt.calculate(mkt.ready(app))
    before = app.session_state["mk_frontier"]["sig"]
    app.selectbox(key="mk_cov_estimator").set_value("Ledoit–Wolf")
    button(app, "btn_frontier").click().run()
    assert app.session_state["mk_frontier"]["sig"] != before and "discarded" not in told(app)
    df, meta = cs.load_cache("AAPL")                             # a past price corrected
    df.iloc[5, df.columns.get_loc("Adj Close")] *= 1.01
    cs.save_cache("AAPL", df, meta)
    app.run()
    assert "mk_frontier" not in app.session_state
    assert "changed since the calculation" in told(app) and "Assets, period" not in told(app)


# --- texts, tables and charts -------------------------------------------------------------------
def test_a_long_history_shows_its_years_and_whole_dates(yahoo):
    """The axis of the chart said "January, July, January…" and the table cut
    its dates ("2026-12-18 00:0")."""
    cs.get_data("AAPL", extras=True)

    def page():
        from app import ui as u
        from data import cache_store
        u.show_ticker("AAPL", cache_store.load_cache("AAPL")[0], "cache", extended=True, key="t")
    at = AppTest.from_function(page, default_timeout=60).run()
    assert not at.exception, at.exception
    axis = json.loads(at.get("vega_lite_chart")[0].proto.spec)["encoding"]["x"]["axis"]
    assert axis["format"] == "%Y" and axis["tickCount"]["interval"] == "year"
    dates = json.loads(at.dataframe[-1].proto.columns)["_index"]["type_config"]
    assert (dates["type"], dates["format"]) == ("date", "YYYY-MM-DD")


def test_the_euro_note_names_only_the_histories_it_concerns(app, yahoo):
    """It said "from 2002" for histories that begin in 2012, listed 45 tickers
    and came back after every update."""
    old = [f"T{i}.MI" for i in range(11)]
    for i, t in enumerate(old):
        yahoo.data[t] = make_history("1998-01-05", cs.expected_last_session(t), base=20.0 + i)
        cs.get_data(t)
    cs.get_data("ENI.MI")                                                # listed later (2012)
    assert cs.data_notes("ENI.MI")["euro_start"] is None
    assert ui.euro_note_text(["ENI.MI", "AAPL"]) is None
    text = ui.euro_note_text([*old, "ENI.MI"])
    assert "2002-01-01" in text and "**T0.MI, " in text and "and 3 more**" in text
    assert "ENI.MI" not in text
    open_tab(app, "Cache")
    app.session_state["cache_sel"] = {"T0.MI"}
    app.run()
    button(app, "btn_cache_update").click().run()
    assert app.success and not any("Euro-area history" in s.value for s in app.success)


def test_the_removal_dialog_says_what_is_lost(yahoo):
    """"your CSV imports are deleted unless you still have the file" """
    cs.get_data("AAPL")
    cs.save_imported("MYFUND", make_history("2019-01-02", "2024-01-02")[["Close"]])

    def page():
        import streamlit as st

        from app import tab_cache
        tab_cache.confirm_delete_dialog(st.session_state["titles"])
    said = {}
    for titles in (["AAPL"], ["AAPL", "MYFUND"]):
        at = AppTest.from_function(page, default_timeout=60)
        at.session_state["titles"] = titles
        at.run()
        assert not at.exception, at.exception
        said[len(titles)] = next(m.value for m in at.markdown if m.value.startswith("Remove **"))
    assert "Remove **1 instrument**" in said[1] and "CSV" not in said[1]
    assert "**1 CSV import** (MYFUND) is **deleted for good**" in said[2]


def test_a_click_in_the_cache_tab_reads_no_history_again(app, monkeypatch):
    """The euro note read the metadata of every title at every click, two thirds of
    the time of the page."""
    mkt.load(app, "AAPL, ENI.MI")
    open_tab(app, "Cache")
    asked, real = [], cs.data_notes
    monkeypatch.setattr(cs, "data_notes", lambda t: asked.append(t) or real(t))
    for _ in range(2):                    # the second time if the minute has just changed
        asked.clear()
        app.run()
        if not asked:
            break
    assert not asked and not app.exception
    assert ui.euro_tickers(["ENI.MI"]) == [] and asked == ["ENI.MI"]     # another question


def test_a_cell_without_a_value_is_empty(app):
    """The rows of the cash and of the total said "None" for price and shares."""
    mkt.load(app, "AAPL, MSFT, USDEUR=X")
    mkt.calculate(mkt.choose(app, ["AAPL", "MSFT"]))
    tables = [d.proto for d in app.dataframe]
    assert tables and all(p.HasField("placeholder") and p.placeholder == "" for p in tables)


def test_the_cells_still_to_fill_are_empty_and_take_any_number(bl_app):  # noqa: F811
    """The limits of each asset and the views said "None" in every cell not filled yet,
    and an expected return of 8.25% became 8.2% as it was typed (a column with a `step`)."""
    def editors(at):
        return [d.proto for d in at.dataframe if d.proto.editing_mode]
    button(bl_app, "btn_bl_prior").click().run()          # the views come after the prior
    views = editors(bl_app)
    open_tab(bl_app, "Markowitz")
    bl_app.session_state["mk_assets"] = ["AAPL", "MSFT"]
    bl_app.run()
    bl_app.toggle(key="mk_cons_on").set_value(True).run()
    limits = editors(bl_app)
    assert len(views) == 4 and len(limits) == 2           # with the assets, the capitalizations
    assert all(p.HasField("placeholder") and p.placeholder == "" for p in views + limits)
    kinds = [c["type_config"] for p in views + limits
             for c in json.loads(p.columns).values() if c.get("type_config")]
    numbers = [k for k in kinds if k["type"] == "number"]
    assert len(numbers) == 7 and not any(k.get("step") for k in numbers)


def test_a_capitalization_typed_by_hand_is_named(bl_app, monkeypatch):  # noqa: F811
    """The column Source went on saying "Shares × Close (Yahoo)" beside it."""
    import streamlit as st
    assert "3 of 3 capitalizations available" in captions(bl_app)
    assert "Entered by hand" not in captions(bl_app)
    editor = st.data_editor

    def typed(data, **kw):
        out = editor(data, **kw)
        return out.assign(Amount=out["Amount"].where(out["Ticker"] != "ENI.MI", 2.5e11)) \
            if "Amount" in out else out
    monkeypatch.setattr(st, "data_editor", typed)
    bl_app.run()
    assert not bl_app.exception and "Entered by hand: ENI.MI." in captions(bl_app)


def test_large_numbers_are_easy_to_read(bl_app):  # noqa: F811
    """Volumes without thousands separators, capitalizations with three decimals."""
    amounts = next(d.value["Amount"] for d in bl_app.dataframe if "Amount" in d.value.columns)
    assert len(amounts) == 3 and all(a > 1e9 and a == int(a) for a in amounts)

    def page():
        from app import ui as u
        from data import cache_store
        u.show_ticker("AAPL", cache_store.load_cache("AAPL")[0], "cache", extended=True, key="t")
    one = AppTest.from_function(page, default_timeout=60).run()
    volume = json.loads(one.dataframe[-1].proto.columns)["Volume"]["type_config"]
    assert (volume["format"], volume["step"]) == ("accounting", 1)
    wide = ui.autofit_columns(pd.DataFrame({"V": [1234567890123]}), index=False)["V"]["width"]
    assert wide == len("1,234,567,890,123") * 8 + 32


def test_a_saved_index_group_says_so_and_stays_selected(app):
    """*Save group* saved the group and showed the same form as before."""
    app.session_state["cache_labels_open"] = True
    open_tab(app, "Cache")
    app.text_input(key="grp_name_cache_").set_value(" My  funds ").run()
    app.text_input(key="grp_bench_cache_").set_value("acwi").run()
    button(app, "grp_save_cache").click().run()
    assert any("Group 'My funds' saved" in s.value for s in app.success)
    gid = app.selectbox(key="grp_sel_cache").value
    assert index_groups.custom_groups() == {gid: {"name": "My funds", "benchmark": "ACWI"}}
    assert app.text_input(key=f"grp_name_cache_{gid}").value == "My funds"
    assert app.text_input(key=f"grp_bench_cache_{gid}").value == "ACWI"
    app.selectbox(key="grp_sel_cache").set_value("").run()              # a new one: empty form
    assert not app.success and app.text_input(key="grp_name_cache_").value == ""
    app.selectbox(key="grp_sel_cache").set_value(gid).run()
    button(app, "grp_del_cache").click().run()
    assert any("Group 'My funds' deleted" in s.value for s in app.success)
    assert app.selectbox(key="grp_sel_cache").value == "" and not index_groups.custom_groups()
    assert not app.exception


def test_last_update_and_last_checked_are_on_the_same_clock():
    """On a computer in Rome, the same update was at 09:23 in a column and at 10:23
    in the next one."""
    for month in (1, 7):
        at = dt.datetime(2026, month, 5, 21, 32, 24, tzinfo=dt.UTC)
        assert cs.as_date(at.strftime("%Y-%m-%dT%H:%M:%S.%fZ"), local=True) == pd.Timestamp(
            at.astimezone().replace(tzinfo=None))
    assert cs.as_date("2026-01-05 21:32:24", local=True) == pd.Timestamp("2026-01-05 21:32:24")


def test_the_black_litterman_result_tells_how_many_views_it_used(bl_app):  # noqa: F811
    """A view with an empty cell stays in the browser: the result without it looked
    like any other."""
    at = bl_app
    button(at, "btn_bl_prior").click().run()
    assert "A row is used once all its cells are filled" in captions(at)
    assert "No view used. Market benchmark" in captions(at)
    at.session_state["bl_seed_rows"] = [
        {"Type": "Absolute", "Asset": "AAPL", "Versus": None, bs.VIEW_VALUE: 12.0,
         bs.VIEW_ERROR: 3.0}]
    at.run()
    assert not at.exception and "1 view used. Market benchmark" in captions(at)


def test_wrong_dates_are_not_called_too_few_assets(app):
    """With two assets selected and the end before the start, the disabled button
    asked for "at least two eligible assets"."""
    mkt.load(app, "AAPL, MSFT, USDEUR=X")
    mkt.choose(app, ["AAPL", "MSFT"])
    app.date_input(key="mk_start").set_value(dt.date.today()).run()
    told = [c.value for c in app.caption]
    assert app.button(key="btn_frontier").disabled
    assert "Choose a start date before the end date." in told
    assert "Choose at least two eligible assets." not in told


def test_a_history_stored_without_its_country_has_the_one_of_the_catalog(yahoo):
    """More than half of the histories, downloaded before the app kept the country, had an
    empty cell in the Cache tab, and its filter left them out."""
    yahoo.data["GME"] = yahoo.data["AAPL"]                     # not in the catalog
    cs.get_data("AAPL")
    cs.get_data("GME")
    for t in ("AAPL", "GME"):
        cs._update_meta(t, {"info": {"name": t, "type": "Stock", "currency": "USD"}})
    country = lambda: cs.cache_overview().set_index("Ticker")["Country"].to_dict()  # noqa: E731
    assert country() == {"AAPL": "United States", "GME": ""}
    cs.set_user_info("AAPL", country="Ireland")               # mine still wins
    assert country()["AAPL"] == "Ireland"


def test_the_missing_rate_is_told_until_another_one_is_chosen(app):
    """The analysis in francs asked to choose a rate even after one was chosen."""
    mkt.load(app, "AAPL, MSFT, USDEUR=X")
    mkt.choose(app, ["AAPL", "MSFT"])
    app.selectbox(key="mk_base").set_value("CHF").run()

    def told():
        return [w.value for w in app.warning if "No CHF risk-free series" in w.value]
    assert len(told()) == 1 and app.selectbox(key="mk_rf_sel").value is None
    app.selectbox(key="mk_rf_sel").set_value("custom").run()
    assert not app.exception and not told()


@pytest.mark.parametrize("n", [2, 12, 14, 15, 34, 46, 60])
def test_the_rows_of_the_correlations_keep_their_names(n):
    """With 12 titles one name of the columns was missing, with 46 every other
    name of the rows was."""
    from app import charts
    from app import tab_markowitz as mk
    assert n <= mk.HEATMAP_MAX == 60         # above, the map is not drawn
    t = [f"T{i}" for i in range(n)]
    spec = charts.correlation_heatmap(pd.DataFrame(np.eye(n), t, t), {}).to_dict()
    enc = spec["layer"][0]["encoding"]
    rows, columns = enc["y"]["axis"], enc["x"]["axis"]
    assert rows.get("labelOverlap") is False
    assert (columns.get("labelOverlap") is False) == (n <= 14)
    # the px of a row against the size of its name
    assert (spec["height"] - 95) / n >= 1.3 * rows.get("labelFontSize", 12)
    assert 220 <= spec["height"] <= 900


@pytest.mark.parametrize("n", [1, 2, 4, 6, 8, 12, 40])
def test_every_title_has_its_name_in_the_risk_chart(n):
    """With 4 to 8 titles the browser hid every other name: the rows were lower
    than the names (about 95 px of the height go to the axis and the legend)."""
    from app import charts
    spec = charts.risk_split_chart([f"T{i}" for i in range(n)]).to_dict()
    assert (spec["height"] - 95) / n >= 22
    y = next(x["encoding"]["y"] for x in spec["layer"] if "y" in x["encoding"])
    assert y["axis"]["labelOverlap"] is False


def test_one_is_singular():
    assert [ui.count(n, "asset") for n in (0, 1, 2)] == ["0 assets", "1 asset", "2 assets"]
    assert ui.count(1, "personal history", "personal histories") == "1 personal history"
    assert ui.count(3, "personal history", "personal histories") == "3 personal histories"


def test_black_litterman_says_which_input_is_missing(bl_app):  # noqa: F811
    at = bl_app
    at.session_state["bl_start"] = at.session_state["bl_end"]
    at.run()
    assert [i.value for i in at.info] == ["To continue: choose a start date before the end date."]
    at.session_state["bl_uni_sel"] = {"AAPL"}
    at.session_state["bl_start"] = pd.Timestamp("2020-01-02").date()
    at.run()
    assert [i.value for i in at.info] == ["To continue: choose at least two assets (1 selected)."]


def test_every_date_is_written_year_month_day(bl_app):  # noqa: F811
    at = bl_app
    seen = {d.key: d.proto.format for d in at.date_input}
    open_tab(at, "Markowitz")
    seen |= {d.key: d.proto.format for d in at.date_input}
    open_tab(at, "Catalog")
    at.selectbox(key="cat_cov").set_value("Custom date range").run()
    seen |= {d.key: d.proto.format for d in at.date_input}
    assert len(seen) == 6 and set(seen.values()) == {"YYYY-MM-DD"}, seen


def test_a_long_name_leaves_room_for_the_weights():
    from app import tab_markowitz as mk
    df = pd.DataFrame({"Asset": ["An extremely long name of an exchange-traded fund" * 2, "Eni"],
                       "Weight": [0.4, 0.6]})
    assert ui.autofit_columns(df, mk.table_config(df), index=False)["Asset"]["width"] <= 220
    short = df.assign(Asset=["Eni", "BP"])
    assert ui.autofit_columns(short, mk.table_config(short), index=False)["Asset"]["width"] < 120
    # the pencil of a column that can be edited takes room in its header too
    empty = pd.DataFrame({"Name": [""], "Rows": [1]})
    width = ui._autofit_kwargs(empty, {"hide_index": True}, ["Name"])["column_config"]
    assert width["Name"]["width"] >= 80 > width["Rows"]["width"]


def test_the_advice_for_an_imported_title_can_be_followed(yahoo):
    """It said to fetch in the Cache tab what only the user's file can hold."""
    from engine import frontier as fr
    end = cs.expected_last_session("AAPL")
    cs.get_data("AAPL", extras=False)
    cs.save_imported("MYFUND", make_history("2015-01-02", end)[["Open", "High", "Low", "Close",
                                                               "Volume"]])
    got = fr.universe_status(["AAPL", "MYFUND"], end - pd.DateOffset(years=3), end, "USD")
    why = dict(zip(got["Ticker"], got["Reason"]))
    assert "fetch it in the Cache tab" in why["AAPL"]
    assert "import it again with that column" in why["MYFUND"] and "fetch" not in why["MYFUND"]


def test_the_report_of_a_restore_can_be_closed(app):
    app.session_state["cache_bk_open"] = True
    app.session_state["_bk_report"] = {"watchlists": ["a"], "portfolios": [], "imported": ["X"],
                                       "available": ["AAPL", "MSFT"], "skipped": [], "missing": [],
                                       "missing_imports": []}
    open_tab(app, "Cache")
    assert any(s.value.startswith("Restored: 1 watchlist, 0 portfolios, 1 imported history, "
                                  "2 cache assets") for s in app.success)
    button(app, "btn_bk_close").click().run()
    assert not any("Restored" in s.value for s in app.success)


# --- is a history up to date? --------------------------------------------------------------------
@pytest.mark.parametrize("ticker, to, asked, now, state", [
    # Frankfurt closes at 18:00 Rome (17:00 UTC in winter): Tuesday 22 December 2026
    ("EXS1.DE", "2026-12-21", None, "2026-12-22 16:59", "Up to date"),
    ("EXS1.DE", "2026-12-21", None, "2026-12-22 17:00", "Update due"),
    ("EXS1.DE", "2026-12-21", None, "2026-12-23 04:59", "Update due"),
    ("EXS1.DE", "2026-12-21", None, "2026-12-23 05:01", "Stale"),          # 12 hours: late
    ("EXS1.DE", "2026-12-18", None, "2026-12-22 17:30", "Stale"),          # Monday's was missing
    # Yahoo was asked on Monday evening and had an empty bar for that day
    ("EXS1.DE", "2026-12-18", "2026-12-21", "2026-12-21 23:10", "No data yet"),
    ("EXS1.DE", "2026-12-18", "2026-12-21", "2026-12-22 16:00", "No data yet"),
    ("EXS1.DE", "2026-12-18", "2026-12-21", "2026-12-22 17:30", "Update due"),
    ("EXS1.DE", "2026-12-18", "2026-12-22", "2026-12-23 09:00", "No data yet"),
    ("EXS1.DE", "2026-12-17", "2026-12-22", "2026-12-23 09:00", "Stale"),  # nothing for 3 sessions
    ("EXS1.DE", "2026-12-16", "2026-12-21", "2026-12-22 17:30", "Stale"),
    # a weekend and the Christmas closures are no sessions
    ("EXS1.DE", "2026-12-23", None, "2026-12-27 12:00", "Up to date"),
    ("AAPL", "2026-12-24", None, "2026-12-28 20:00", "Up to date"),
    ("AAPL", "2026-12-24", None, "2026-12-28 21:30", "Update due"),
    # SONIA: the value of three business days before, from 16:00 London
    ("SONIA", "2026-12-16", None, "2026-12-22 08:00", "Up to date"),
    ("SONIA", "2026-12-16", None, "2026-12-22 15:59", "Up to date"),
    ("SONIA", "2026-12-16", None, "2026-12-22 16:00", "Update due"),
    ("SONIA", "2026-12-17", None, "2026-12-22 23:00", "Up to date"),
])
def test_a_history_is_stale_only_when_its_update_is_late(ticker, to, asked, now, state):
    """"Stale" appeared at the very minute a market closed, before any update
    could run (SONIA: from midnight), and stayed when Yahoo had no price."""
    meta = {"from": "2012-01-02", "to": to}
    if asked:
        meta["empty_check"] = {"session": asked, "at": now}
    assert cs.freshness(ticker, meta, pd.Timestamp(now, tz="UTC")) == state


def test_a_session_yahoo_does_not_have_is_told_and_asked_again(app, yahoo):
    """Yahoo's bar of 21 December 2026 was empty for two ETFs: after the update
    they were "Stale", and the day after a session was missing in silence."""
    full = yahoo.data["AAPL"]
    yahoo.data["AAPL"] = full.iloc[:-1]
    yahoo.calls.clear()
    cs.get_data("AAPL", extras=True)
    assert cs.freshness("AAPL", cs._read_meta_ro("AAPL")) == "No data yet"
    cs.get_data("AAPL", extras=True)                                  # not twice in an hour
    assert len(yahoo.calls) == 1
    status = catalog.with_status().set_index("Ticker").at["AAPL", "Cache"]
    assert status == "No data yet" and catalog.needs_download("AAPL", status)
    cs._update_meta("AAPL", {"empty_check": None})
    assert mu.update(["AAPL"])["awaiting"] == ["AAPL"]                  # the report agrees
    open_tab(app, "Cache")
    app.session_state["cache_quick"] = ["stale"]
    app.session_state["cache_mon_open"] = True
    app.run()
    table = next(d.value for d in app.dataframe if "Freshness" in d.value.columns)
    shown = dict(zip(table["Ticker"], table["Freshness"]))
    shown.pop("ESTR", None)                 # made up to New York's last session, not the ECB's
    assert shown == {"AAPL": "No data yet"}
    assert next(m.value for m in app.metric if m.label == "Stale histories").startswith("0 of")


def test_the_view_of_one_title_says_why_the_last_session_is_missing(app, yahoo):
    """It ended on 21 December and only said that today's bar comes after the close."""
    assert set(ui.LATE) == set(cs.NOT_CURRENT)
    full = yahoo.data["AAPL"]
    open_tab(app, "Download")
    app.session_state["cat_show_details"] = True
    for data, note in ((full.iloc[:-1], True), (full, False)):
        yahoo.data["AAPL"] = data
        if "AAPL" in cs.cached_tickers():
            cs._update_meta("AAPL", {"empty_check": None})
        app.text_area(key="multi_text").set_value("AAPL")
        button(app, "btn_single").click().run()
        assert not app.exception
        assert ("the source has no price for it yet (*No data yet*)" in captions(app)) == note
        assert (f"The last completed session is {full.index[-1]:%Y-%m-%d}" in captions(app)) == note


def test_a_day_without_a_price_is_shown_until_the_source_has_it(app, yahoo):
    full = yahoo.data["ENI.MI"]
    hole = full.index[-3]
    yahoo.data["ENI.MI"] = full.drop(hole).iloc[:-1]
    cs.get_data("ENI.MI", extras=True)
    assert cs._read_meta_ro("ENI.MI")["gaps"] == [str(hole.date())]
    open_tab(app, "Cache")
    table = next(d.value for d in app.dataframe if "Freshness" in d.value.columns)
    shown = dict(zip(table["Ticker"], table["Missing sessions"]))
    assert shown == {"ENI.MI": str(hole.date()), "ESTR": ""}
    # the next update asks for the last days again: the price has arrived
    yahoo.data["ENI.MI"] = full
    cs._update_meta("ENI.MI", {"empty_check": None})
    df, how = cs.get_data("ENI.MI", extras=True)
    assert how == "updated" and hole in df.index and cs._read_meta_ro("ENI.MI")["gaps"] == []
    app.run()
    table = next(d.value for d in app.dataframe if "Freshness" in d.value.columns)
    assert "Missing sessions" not in table.columns                    # nothing to tell


def test_only_sessions_count_as_missing_days():
    days = pd.bdate_range("2026-11-02", "2026-12-30")
    closed = pd.DatetimeIndex(["2026-12-24", "2026-12-25"])            # Milan, Frankfurt
    for t in ("ENI.MI", "SAP.DE"):
        assert cs.recent_gaps(t, days.difference(closed)) == []
        assert cs.recent_gaps(t, days.difference([*closed, pd.Timestamp("2026-12-21")])) == [
            "2026-12-21"]
    assert cs.recent_gaps("AZN.L", days) == []
    assert cs.recent_gaps("AZN.L", days.difference([pd.Timestamp("2026-12-25")])) == []
    assert cs.recent_gaps("AAPL", days.difference([pd.Timestamp("2026-11-26")])) == []  # too old
    assert cs.recent_gaps("AAPL", days.difference([pd.Timestamp("2026-12-24")])) == ["2026-12-24"]
    for t in ("EURUSD=X", "^IRX", "BTC-USD", "SONIA", "7203.T"):       # other calendars
        assert cs.recent_gaps(t, days[::3]) == []
    assert cs.recent_gaps("AAPL", days[:1]) == [] and cs.recent_gaps("BRK-B", days[::2])


def sessions(df, ticker="AAPL"):
    """The sessions of a made-up history, which has a row on every working day."""
    return [d for d in df.index if cs.is_session_day(ticker, d.date())]


def test_a_stored_session_survives_when_yahoo_empties_its_bar(yahoo):
    """On 23 December 2026 Yahoo no longer sent the last sessions of the European
    ETFs, there the evening before: a new download of the whole history lost them."""
    full = yahoo.data["AAPL"]
    cs.get_data("AAPL", extras=True)
    stored = cs.load_cache("AAPL")[0]
    gone = [sessions(full)[i] for i in (-1, -4, -30)]
    yahoo.data["AAPL"] = full.drop(gone)
    df, _ = cs.get_data("AAPL", force=True)
    pd.testing.assert_frame_equal(df, stored, check_freq=False)
    assert not cs._read_meta_ro("AAPL").get("empty_check")

    # a dividend after them: every earlier Adj Close changes in the same proportion
    later = pd.concat([full.iloc[:-1], full.iloc[-1:]])
    later.loc[full.index[-1], "Dividends"] = 0.02 * full["Close"].iloc[-2]
    later["Adj Close"] = cs.recompute_adj_close(later)
    cs.save_cache("AAPL", stored.iloc[:-1], cs._read_meta("AAPL"))
    yahoo.data["AAPL"] = later.drop(gone[1:])
    df, src = cs.get_data("AAPL")
    assert src == "redownloaded" and set(gone) <= set(df.index)
    for col in ("Close", "Adj Close"):
        np.testing.assert_allclose(df[col], later[col], rtol=1e-5)
    assert abs(df["Adj Close"].loc[gone[2]] / stored["Adj Close"].loc[gone[2]] - 1) > 0.01


def test_a_stored_price_on_another_basis_is_not_kept(yahoo):
    full = yahoo.data["AAPL"]
    cs.get_data("AAPL", extras=True)
    prices = ["Open", "High", "Low", "Close", "Adj Close"]
    split = full.copy()
    split[prices] /= 4                                                    # a 4:1 split
    gone = sessions(full)[-5]
    yahoo.data["AAPL"] = split.drop(gone)
    df, _ = cs.get_data("AAPL", force=True)
    assert gone not in df.index                            # its stored price is before the split
    assert df["Close"].pct_change().abs().max() < 0.5
    assert cs._read_meta_ro("AAPL")["gaps"] == [str(gone.date())]
    # a bar on a holiday, then corrected by the source: gone from the store too
    day = pd.Timestamp("2025-12-25")
    yahoo.data["AAPL"] = full
    assert day in cs.get_data("AAPL", force=True)[0].index
    yahoo.data["AAPL"] = full.drop(day)
    assert day not in cs.get_data("AAPL", force=True)[0].index


def test_a_failed_request_is_repeated_and_never_taken_for_a_missing_price(yahoo, monkeypatch):
    """A network error was noted as "the source has nothing": the other attempts
    were not made, nobody was told, and the title was not asked again for an hour."""
    full, real = yahoo.data["AAPL"], cs.yf.download
    yahoo.data["AAPL"] = full.iloc[:-1]
    cs.get_data("AAPL", now=pd.Timestamp(full.index[-1].date(), tz="UTC"))
    assert cs.freshness("AAPL", cs._read_meta_ro("AAPL")) != "Up to date"
    yahoo.data["AAPL"], down = full, [2]

    def download(ticker, **kw):
        down[0] -= 1
        if down[0] >= 0:
            raise ConnectionError("connection reset")
        return real(ticker, **kw)
    monkeypatch.setattr(cs.yf, "download", download)
    (got,), _ = cs.fetch_many(["AAPL"], attempts=3, sleep=lambda s: None)      # the third arrives
    assert got.ok and got.source == "updated"
    assert cs.freshness("AAPL", cs._read_meta_ro("AAPL")) == "Up to date"

    cs.save_cache("AAPL", cs._clean_frame(full.iloc[:-1]), {})
    down[0] = 99                                                     # the network stays down
    status = mu.update(["AAPL"], retries=2, sleep=lambda s: None)
    assert status["status"] == "failed" and "connection reset" in status["failed"]["AAPL"]
    meta = cs._read_meta_ro("AAPL")
    assert not meta.get("empty_check") and cs.freshness("AAPL", meta) == "Update failed"
    down[0] = 0                                               # back: asked again at once
    assert cs.get_data("AAPL")[1] == "updated"


def test_a_series_that_cannot_be_updated_is_not_called_updated(app, yahoo, monkeypatch):
    """With the network down, *Calculate frontier* wrote "updated from the ECB" for a
    rate two weeks old, and *Fetch benchmark histories* only "cache"."""
    def down(*a, **k):
        raise ConnectionError("connection refused")
    mkt.load(app, "AAPL, MSFT, USDEUR=X")
    mkt.choose(app, ["AAPL", "MSFT"])
    full = {t: cs.get_data(t, extras=True)[0] for t in ("ESTR", "ACWI")}
    for t, df in full.items():
        cs.save_cache(t, df.iloc[:-15], {})
    monkeypatch.setattr(rates, "ecb_download", down)
    monkeypatch.setattr(cs.yf, "download", down)
    q, how = fr.rate_quotes("ESTR", download=True)
    assert len(q) == len(full["ESTR"]) - 15
    assert how.startswith("ESTR in the cache; update failed: ") and "connection refused" in how

    app.selectbox(key="mk_estimator").set_value("CAPM").run()
    button(app, "btn_mk_capm_fetch").click().run()
    said = next(w.value for w in app.warning if w.value.startswith("ACWI: "))
    assert "not updated (download error: " in said and "connection refused" in said
    assert f"stored history {full['ACWI'].index[0].date()} – " in said


def test_the_message_of_an_update_says_what_happened(app, yahoo, monkeypatch):
    """It said *Updated* also for a title without anything new, and for one whose
    request had failed."""
    real, full = cs.yf.download, dict(yahoo.data)
    for t in ("MSFT", "GME", "VOO"):
        cs.get_data(t)
        cut = full[t].iloc[:-1]
        cs.save_cache(t, cs._clean_frame(cut), {})
    yahoo.data["GME"] = full["GME"].iloc[:-1]                    # Yahoo has no last session

    def download(ticker, **kw):
        if ticker == "VOO":
            raise ConnectionError("connection refused")
        return real(ticker, **kw)
    monkeypatch.setattr(cs.yf, "download", download)
    monkeypatch.setattr(cs, "_sleep", lambda s: None)
    monkeypatch.setattr(cs.time, "sleep", lambda s: None)
    open_tab(app, "Cache")
    app.session_state["cache_sel"] = {"MSFT", "GME", "VOO"}
    app.run()
    next(b for b in app.button if b.label.startswith(":material/sync: Update selected")).click().run()
    said = next(w.value for w in app.warning if "Updated" in w.value)
    assert "Updated: MSFT" in said and "no price yet for the last session: GME" in said
    assert re.search(r"Failed \(download error: .*connection refused.*\): VOO", said)
    assert cs.freshness("VOO", cs._read_meta_ro("VOO")) == "Update failed"
    # the same title loaded from the Catalog: its stored history, and why it is not updated
    open_tab(app, "Catalog")
    app.text_area(key="multi_text").set_value("VOO").run()
    app.button(key="btn_single").click().run()
    assert not app.exception
    assert "**VOO**: stored history shown, not updated: download error" in captions(app)
    assert ui.fail_reason("VOO", ("truncated", "shorter than the stored one")).startswith("shorter")


def test_a_failure_is_over_when_its_session_arrives(yahoo):
    full = yahoo.data["AAPL"]
    yahoo.data["AAPL"] = full.iloc[:-1]
    df, _ = cs.get_data("AAPL")
    meta = cs._read_meta_ro("AAPL")
    cs.note_failure("AAPL", "HTTP 500")
    failed = cs._read_meta_ro("AAPL")
    assert cs.freshness("AAPL", failed) == "Update failed"
    # the daily job brings that session: later the old failure says nothing
    last = cs.expected_last_session("AAPL")
    arrived = {**meta, "to": str(last.date()), "last_failure": failed["last_failure"]}
    assert cs.freshness("AAPL", arrived) == "Up to date"
    later = pd.Timestamp(last.date() + pd.Timedelta(days=30), tz="UTC")
    assert cs.freshness("AAPL", arrived, later) == "Stale"


def test_the_data_job_is_triggered_all_day_and_a_failed_run_waits():
    """GitHub started about one run every three hours: the triggers of the
    evening only brought the data in the night, or not at all."""
    text = (Path(APP).parent / ".github/workflows/update-data.yml").read_text(encoding="utf-8")
    minutes, hours = re.search(r'cron: "(\S+) (\S+) \* \* \*"', text).groups()
    assert hours == "*" and len(minutes.split(",")) == 4 and "0" not in minutes.split(",")
    run = dt.datetime(2026, 12, 22, 18, 20, tzinfo=mu.ROME)
    failed = {"started": run.isoformat(), "status": "failed"}
    assert not mu.is_due(run + dt.timedelta(minutes=45), failed)
    assert mu.is_due(run + dt.timedelta(minutes=60), failed)
    assert not mu.is_due(run + dt.timedelta(minutes=60), {**failed, "status": "partial"})


def test_a_visit_survives_an_hour_without_a_connection():
    """After 2 minutes without a connection (Streamlit's default) every choice
    was lost and, for a visitor who had not signed in, the private space too."""
    from streamlit import config
    options = tomllib.loads((Path(APP).parent / ".streamlit/config.toml").read_text("utf-8"))
    assert options["server"]["disconnectedSessionTTL"] >= 3600
    assert "server.disconnectedSessionTTL" in config._config_options_template


# --- speed: the same numbers in less time --------------------------------------------------------
def test_the_prices_of_many_titles_are_read_under_one_lock(yahoo, monkeypatch):
    """One lock file per title and per read: half the time of a calculation."""
    from data import workspace as ws
    from engine import frontier as fr
    for t in ("AAPL", "MSFT", "ENI.MI"):
        yahoo.data[t] = make_history("2020-01-02", cs.expected_last_session(t))
        cs.get_data(t, extras=True)
    taken, real = [], ws.locked

    def counted(path, *args, **kwargs):
        taken.append(path)
        return real(path, *args, **kwargs)
    monkeypatch.setattr(ws, "locked", counted)
    prices, currencies, problems = fr.load_adjusted(["AAPL", "MSFT", "ENI.MI"])
    assert list(prices) == list(currencies) == ["AAPL", "MSFT", "ENI.MI"] and not problems
    assert len(taken) == 1


@pytest.mark.parametrize("rule", ["W-FRI", "M"])
def test_the_last_price_of_each_complete_period(rule):
    """The definition, written plainly: the last price of the periods that end
    on or before the cutoff."""
    from engine import frontier as fr
    rng = np.random.default_rng(7)
    days = pd.bdate_range("2024-01-01", "2026-06-30")
    for _ in range(40):
        some = days[np.sort(rng.choice(len(days), rng.integers(1, 200), replace=False))]
        prices = pd.DataFrame({"A": rng.random(len(some)), "B": rng.random(len(some))}, some)
        end = some[-1] + pd.Timedelta(days=int(rng.integers(-40, 20)))
        cutoff = min(end, max(some[-1], fr.last_full_day()))
        periods = prices.index.to_period(rule)
        want = {}
        for day, period in zip(prices.index, periods, strict=True):
            if period.end_time.normalize() <= cutoff:
                want[period] = day
        got = fr.complete_period_prices(prices, rule, end)
        assert list(got.index) == list(want.values())
        pd.testing.assert_frame_equal(got, prices.loc[list(want.values())])


# --- the documentation says what the app does ----------------------------------------------------
def test_the_guide_follows_the_app():
    root = Path(APP).parent
    guide, readme, notes, features = (
        (root / f).read_text(encoding="utf-8")
        for f in ("app/tab_readme.py", "README.md", "docs/ARCHITECTURE.md", "docs/FEATURES.md"))
    many = str(len(catalog.load()))
    assert re.findall(r"(?:app knows|lists the) (\d+)", guide) == [many] * 2
    for text in (readme, notes, features):
        assert set(re.findall(r"\b(\d+) instruments", text)) == {many}
    for text in (guide, notes):
        assert "Download selected" not in text                    # no such button
        assert ":23 and :53" not in text and "23 and 53" not in text
    for state in cs.NOT_CURRENT:                      # every state and column is explained
        assert guide.count(state) >= 2, state
    assert "Missing sessions" in guide and "through USD or GBP" in guide
    blocks = re.findall(r"^(\d)\. \*\*", guide.split("**One page")[1], re.M)
    assert blocks == [str(i + 1) for i in range(len(blocks))] and len(blocks) == 7
    for names in (csv_import.CLOSE_NAMES, csv_import.ADJ_NAMES, csv_import.DIV_NAMES):
        assert all(f"`{x}`" in guide.lower() for x in names)


def test_the_links_of_the_documents_lead_somewhere():
    """Files, sections and the tests named in the README; every module is in the map."""
    root = Path(APP).parent
    docs = [root / "README.md", *sorted((root / "docs").glob("*.md"))]
    for doc in docs:
        text = doc.read_text(encoding="utf-8")
        for link in re.findall(r"\]\(([^)\s]+)\)|(?:src|href)=\"([^\"]+)\"", text):
            link = link[0] or link[1]
            if link.startswith("#"):
                titles = re.findall(r"^#+ (.+)$", text, re.M)
                assert link[1:] in {re.sub(r"[^\w -]", "", x.lower()).replace(" ", "-") for x in titles}
            elif not link.startswith("http"):
                assert (doc.parent / link).exists(), (doc.name, link)
    for name, file in re.findall(r"\[`(test_\w+)`\]\(([\w/.]+)\)", docs[0].read_text(encoding="utf-8")):
        assert f"def {name}(" in (root / file).read_text(encoding="utf-8"), name
    listed = (root / "docs/ARCHITECTURE.md").read_text(encoding="utf-8")
    assert not [p.name for p in app_sources() if f"`{p.name}`" not in listed]


def test_no_formula_of_the_documents_turns_into_italics():
    """GitHub read (1-alpha)*mean + alpha*CAPM as italics and dropped its signs."""
    root = Path(APP).parent
    for doc in [root / "README.md", root / "CHANGELOG.md", *sorted((root / "docs").glob("*.md"))]:
        text = re.sub(r"```.*?```|`[^`]*`", "", doc.read_text(encoding="utf-8"), flags=re.S)
        assert not re.search(r"[\w)\]]\*[\w(\[]", text), doc.name


def test_a_new_version_of_a_guide_shows_without_a_restart(tmp_path, monkeypatch):
    """The app kept the text of its first visit: a change of docs/ alone never showed."""
    from app import tab_readme
    (tmp_path / "docs").mkdir()
    monkeypatch.setattr(tab_readme, "__file__", str(tmp_path / "app" / "tab_readme.py"))
    for text in ("old", "new"):
        (tmp_path / "docs" / "G.md").write_text(f"# Title\n\n{text}", encoding="utf-8")
        assert tab_readme._doc("G.md") == text


def test_the_documents_shown_in_the_app_fit_in_its_guide(app):
    """The link to COVARIANCE.md led nowhere inside the app, and the title of the
    Black-Litterman guide was larger than the section around it."""
    open_tab(app, "README")
    assert not app.exception
    shown = [m.value for m in app.markdown]
    text = next(t for t in shown if "How much a view counts" in t)
    assert not text.startswith("# ") and not re.search(r"^#{1,3} ", text, re.M)
    links = re.findall(r"\]\(([^)]+\.md)\)", " ".join(shown))
    assert links and all(link.startswith("https://github.com/") for link in links)
    root = Path(APP).parent
    assert all((root / link.split("/blob/main/")[1]).exists() for link in links)
    assert any("Start here" in i.value for i in app.info)


def test_the_catalog_starts_with_everything_it_shows_selected(app, yahoo):
    """And with a filter the selection is what is shown, not the whole catalog, until it
    is touched."""
    open_tab(app, "Catalog")
    every = set(catalog.load()["Ticker"])
    assert app.session_state["cat_sel"] == every and not yahoo.calls
    group = lambda v: app.multiselect(key="cat_f_Index").set_value(v).run()  # noqa: E731
    group(["DAX 40"])
    assert app.session_state["cat_sel"] == set(indices.DAX40)
    assert app.button(key="btn_cat_dl").label == f"Add to my cache ({len(indices.DAX40)})"
    open_tab(app, "README")
    open_tab(app, "Catalog")
    group([])
    assert app.session_state["cat_sel"] == every
    app.button(key="btn_cat_clear").click().run()                     # touched: it stays so
    group(["DAX 40"])
    assert not app.session_state["cat_sel"]
    app.button(key="btn_cat_all").click().run()
    group([])
    assert app.session_state["cat_sel"] == set(indices.DAX40) and not app.exception


def test_a_tick_ends_the_automatic_selection(app):
    open_tab(app, "Catalog")
    app.session_state["cat_sel"].discard("AAPL")                      # what a tick of the table does
    app.multiselect(key="cat_f_Index").set_value(["DAX 40"]).run()
    kept = app.session_state["cat_sel"]
    assert "MSFT" in kept and "AAPL" not in kept


def test_both_optimizations_start_with_the_same_coverage(bl_app):  # noqa: F811
    from app import tab_markowitz as mk
    at = bl_app
    bl_start, bl_end = (at.date_input(key=k).value for k in ("bl_start", "bl_end"))
    bl_shown = at.multiselect(key="bl_uni_f_Coverage").value
    open_tab(at, "Markowitz")
    assert bl_shown == at.multiselect(key="mk_uni_f_Coverage").value == list(mk.MIN_5Y)
    assert (bl_start, bl_end) == tuple(at.date_input(key=k).value for k in ("mk_start", "mk_end"))


def test_the_state_of_the_histories_changes_only_with_the_sessions_due():
    """The remembered tables are built again when _sessions_due changes: with the same
    answer from it, every history must be in the same state."""
    tickers = ("AAPL", "ENI.MI", "SAP.DE", "MC.PA", "HSBA.L", "^FTSE", "7203.T", "0700.HK", "BHP.AX",
               "RY.TO", "EURUSD=X", "ESTR", "SONIA")
    seen, times = {}, pd.date_range("2026-12-22 00:03", "2026-12-29 00:00", freq="17min", tz="UTC")
    for now in times:
        ends = [(now - pd.Timedelta(days=d)).tz_localize(None).normalize() for d in range(9)]
        states = tuple(cs.behind(t, to, asked, now) for t in tickers for to in ends
                       for asked in (None, ends[0], ends[2]))
        due = cs._sessions_due(now)
        assert seen.setdefault(due, states) == states, now
    assert 20 < len(seen) < len(times) / 4                            # a few times a day


def test_a_click_in_the_catalog_reads_no_metadata(app, monkeypatch):
    open_tab(app, "Catalog")
    app.run()
    reads, real = [], cs._read_meta_now
    monkeypatch.setattr(cs, "_read_meta_now", lambda t: reads.append(t) or real(t))
    app.multiselect(key="cat_f_Index").set_value(["DAX 40"]).run()
    assert not reads and not app.exception


def test_a_page_opened_before_the_labels_changed_keeps_its_tab(app):
    app.session_state["main_tab"] = "\U0001F4CA Markowitz optimization"
    app.run()
    assert app.session_state["main_tab"] == ":material/show_chart: Markowitz" and not app.exception


def test_one_style_of_icons():
    """Material symbols in the labels, no emoji anywhere in the interface."""
    emoji = re.compile("[\U0001F300-\U0001FAFF\u2B00-\u2BFF\uFE0F]")
    found = {f.name: emoji.findall(f.read_text(encoding="utf-8")) for f in app_sources()}
    assert {k: v for k, v in found.items() if v} == {"ohlcv_app.py": ["\U0001F4CA"]}   # browser tab


def test_charts_follow_the_dark_theme(monkeypatch):
    """The same drawing in other colours; the light one when the theme is unknown."""
    import types

    import streamlit as st

    from app import charts
    shown = []
    monkeypatch.setattr(charts.st, "session_state", {})
    monkeypatch.setattr(charts.st, "vega_lite_chart", lambda spec, **k: shown.append(spec))
    data = charts.var_data(pd.Series([-0.02, 0.01, 0.0]), -0.015)
    for kind in ("light", None, "dark"):
        monkeypatch.setattr(st, "context", types.SimpleNamespace(theme=types.SimpleNamespace(type=kind)))
        charts.show_remembered("k", (1,), lambda: charts.var_chart("1-day"), data)
    light, unknown, dark = shown
    assert light == unknown and light["background"] == "white"
    assert dark["background"] == charts.DARK["white"] and dark["layer"][1]["mark"]["color"] == "#f2605f"
    assert charts.AXIS_COLOR not in json.dumps({k: v for k, v in dark.items() if k != "datasets"})
    assert dark["datasets"]["returns"] is data["returns"]
