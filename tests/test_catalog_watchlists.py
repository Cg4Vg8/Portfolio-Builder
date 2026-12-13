"""
Catalog-first architecture: catalog completeness and filtering, selection,
on-demand downloads, core data protection, watchlists (CRUD, import / export,
missing assets, per-user storage), the Markowitz Investment Universe and the
automatic-update eligibility. Fake Yahoo, no network.
"""
import json
from pathlib import Path

import pandas as pd
import pytest
from conftest import open_tab
from streamlit.testing.v1 import AppTest

import cache_store as cs
import catalog
import frontier as fr
import indices
import market_update as mu
import watchlists as wl

APP = str(Path(__file__).resolve().parents[1] / "ohlcv_app.py")


@pytest.fixture
def wdir(private_space):
    return private_space / "watchlists"


@pytest.fixture
def app(yahoo, wdir):
    __import__("cache_store").get_data("ESTR")
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception
    return at


# --- catalog ---------------------------------------------------------------------------
def test_catalog_is_complete_and_metadata_only(monkeypatch):
    cat = catalog.load()
    assert set(cat["Ticker"]) == set(indices.catalog_tickers())          # nothing lost
    stocks = cat[cat["Type"] == "Stock"]
    assert (stocks["Name"] != "").all() and (stocks["Currency"] != "").all()
    assert (stocks["Country"] != "").all() and (stocks["Index"] != "").all()
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **k: pytest.fail("history read"))
    catalog.with_status()                                                  # no history read


def test_catalog_filters_and_group():
    cat = catalog.load()
    uk = catalog.filter_frame(cat, "", Index=["FTSE 100"])
    assert set(uk["Ticker"]) == set(indices.FTSE100)
    assert len(catalog.filter_frame(uk, "", Country=["United Kingdom"])) >= 40   # Yahoo domicile
    assert set(catalog.filter_frame(cat, "", Index=["FTSE MIB"])["Ticker"]) == \
        set(indices.FTSEMIB40)
    assert catalog.filter_frame(cat, "apple")["Ticker"].tolist() == ["AAPL"]
    assert len(catalog.filter_frame(cat, "", Currency=["GBp"], Sector=["Energy"])) >= 2


def test_catalog_scales_to_thousands(monkeypatch, tmp_path):
    import time
    big = pd.concat([catalog.load()] * 10, ignore_index=True)             # 2,400 rows
    big["Ticker"] = [f"T{i}" for i in range(len(big))]
    t = time.perf_counter()
    for _ in range(10):
        catalog.filter_frame(big, "co", Country=["United States"], Sector=["Technology"])
    assert (time.perf_counter() - t) / 10 < 0.05                          # < 50 ms a filter


def test_catalog_tab_group_selection_persists_and_downloads(app, yahoo):
    open_tab(app, "Catalog")
    app.multiselect(key="cat_f_Index").set_value(["S&P 100"]).run()
    assert not app.session_state["cat_sel"]                               # a filter only
    app.button(key="btn_cat_all").click().run()
    assert app.session_state["cat_sel"] == set(indices.SP100)
    app.multiselect(key="cat_f_Country").set_value(["Germany"]).run()     # filter: kept
    assert set(indices.SP100) <= app.session_state["cat_sel"]
    app.button(key="btn_cat_clear").click().run()
    assert not app.session_state["cat_sel"]
    app.session_state["cat_sel"] = {"AAPL", "MSFT"}
    app.session_state["cat_ver"] = 99
    app.run()
    assert any("**2** selected" in c.value and "2 network requests" in c.value
               for c in app.caption)
    yahoo.calls.clear()
    app.button(key="btn_cat_dl").click().run()
    assert not app.exception
    assert {"AAPL", "MSFT"} <= set(cs.cached_tickers())
    assert {t for t, _ in yahoo.calls} >= {"AAPL", "MSFT"}                 # only the selection
    first = cs.load_cache("AAPL")[0].index.min()
    assert first >= cs.history_start("10 years") - pd.Timedelta(days=5)   # default: 10 years


# --- core data and cache ---------------------------------------------------------------
def test_core_data_are_protected_and_usage_is_reported(yahoo, wdir):
    import tab_cache
    wl.save("Mine", ["AAPL", "SAP.DE"])
    used = tab_cache.usage(["AAPL", "MSFT"])
    assert used == {"AAPL": ["watchlist 'Mine'"]}
    cs.get_data("AAPL")
    cs.delete_cached_ticker("AAPL")
    assert wl.load("Mine")["tickers"] == ["AAPL", "SAP.DE"]            # identity kept
    assert "AAPL" in set(catalog.load()["Ticker"])


def test_seed_holds_core_data_only():
    seed = cs.SEED_DIR
    stems = {cs.ticker_of(p.stem) for p in Path(seed).glob("*.parquet")}
    assert stems == set(indices.core_tickers())
    size = sum(p.stat().st_size for p in Path(seed).iterdir()) / 1e6
    assert size < 5                                                    # MB
    import pyarrow.parquet as pq
    assert all(pq.ParquetFile(p).metadata.row_group(0).column(0).compression == "ZSTD"
               for p in Path(seed).glob("*.parquet"))


def test_automatic_update_eligibility(yahoo):
    cs.get_data("AAPL")
    cs.get_data("MSFT")
    cs.save_cache("CSV1", cs.load_cache("MSFT")[0], {"imported": True})
    lst = mu.tickers_to_update()
    assert set(indices.core_tickers()) <= set(lst)                     # core: always
    assert {"AAPL", "MSFT"} <= set(lst) and "CSV1" not in lst          # active / imported
    assert not set(indices.FTSE100) & set(lst)                   # catalog only: never
    cs.set_auto_update("MSFT", False)
    assert "MSFT" not in mu.tickers_to_update()
    o = cs.cache_overview().set_index("Ticker")
    assert o.at["MSFT", "Auto update"] == False and o.at["AAPL", "Category"] == "Personal"  # noqa: E712
    assert o.at["CSV1", "Category"] == "Imported" and o.at["AAPL", "Size (KB)"] > 0


# --- watchlists ------------------------------------------------------------------------
def test_watchlist_crud_import_export(wdir):
    a = wl.save("Tech", ["aapl", "MSFT", "AAPL"])
    assert a["tickers"] == ["AAPL", "MSFT"] and a["created"] and a["modified"]
    with pytest.raises(ValueError):
        wl.save("Tech", ["X"], overwrite=False)
    wl.rename("Tech", "Big tech")
    assert wl.names() == ["Big tech"] and wl.load("Big tech")["created"] == a["created"]
    wl.save("Copy", wl.load("Big tech")["tickers"], overwrite=False)
    assert wl.names() == ["Big tech", "Copy"]
    name, tks = wl.parse_import(wl.export_json("Copy"), "Copy.json")
    assert (name, tks) == ("Copy", ["AAPL", "MSFT"])
    name, tks = wl.parse_import(wl.export_csv("Copy"), "x.csv")
    assert tks == ["AAPL", "MSFT"]
    assert wl.parse_import(b"Symbol\nENI.MI\nSAP.DE\n", "eu.csv") == ("eu", ["ENI.MI", "SAP.DE"])
    wl.delete("Copy")
    assert wl.names() == ["Big tech"]
    data = json.loads((wdir / f"{a['id']}.json").read_text())     # file named by the id
    assert data["tickers"] == ["AAPL", "MSFT"] and set(data) == {
        "id", "name", "tickers", "created", "modified"}               # references only
    with pytest.raises(ValueError):
        wl.save("x" * 200, ["AAPL"])                                   # name too long
    wl.save("../../etc/passwd", ["AAPL"])                              # a name, never a path
    assert all(p.parent == wdir for p in wdir.rglob("*.json"))


def test_watchlist_add_and_missing(yahoo, wdir):
    cs.get_data("AAPL")
    wl.add("New", ["AAPL", "AZN.L"])                                   # created on the fly
    wl.add("New", ["MSFT", "AAPL"])
    assert wl.load("New")["tickers"] == ["AAPL", "AZN.L", "MSFT"]
    assert wl.missing(wl.load("New")["tickers"]) == ["AZN.L", "MSFT"]


def test_watchlists_tab_flow(app, yahoo):
    cs.get_data("AAPL", extras=True)
    open_tab(app, "Watchlists")
    app.text_input(key="wl_new_name").set_value("Mix").run()
    app.button(key="btn_wl_new").click().run()
    assert wl.names() == ["Mix"] and app.session_state["wl_name"] == "Mix"
    assert not app.metric                                              # no dashboard
    wl.save("Mix", ["AAPL", "MSFT"])
    app.run()
    assert "(1)" in app.button(key="btn_wl_missing").label           # MSFT missing
    app.button(key="btn_wl_missing").click().run()
    assert not app.exception and "MSFT" in cs.cached_tickers()
    app.button(key="btn_wl_to_mk").click().run()
    assert app.session_state["mk_assets"] == ["AAPL", "MSFT"]
    assert "Markowitz" in app.session_state["main_tab"]
    assert not app.exception


# --- Markowitz investment universe -----------------------------------------------------
def test_universe_status_explains_exclusions(yahoo):
    for t in ("AAPL", "MSFT", "ENI.MI"):
        cs.get_data(t, extras=True)
    end = cs.expected_last_session("AAPL")
    s = fr.universe_status(["AAPL", "ENI.MI"], end - pd.Timedelta(days=700), end, "EUR")
    s = s.set_index("Ticker")
    assert s.at["ENI.MI", "Status"] == "Eligible"
    assert s.at["AAPL", "Status"] == "Excluded" and "Missing FX conversion" in s.at["AAPL", "Reason"]
    s2 = fr.universe_status(["AAPL"], end - pd.Timedelta(days=10), end, "USD").set_index("Ticker")
    assert "Insufficient historical data" in s2.at["AAPL", "Reason"]
    s3 = fr.universe_status(["AAPL"], "1950-01-01", "1960-01-01", "USD").set_index("Ticker")
    assert "Incompatible analysis period" in s3.at["AAPL", "Reason"]


def test_markowitz_universe_sources_and_save(app, yahoo, wdir):
    for t in ("AAPL", "MSFT", "ENI.MI", "UNI.MI"):
        cs.get_data(t, extras=True)
    wl.save("EU", ["ENI.MI", "UNI.MI", "SAP.DE"])
    open_tab(app, "Markowitz")
    app.radio(key="mk_uni_src").set_value("Saved watchlist").run()
    app.selectbox(key="mk_uni_wl").set_value("EU").run()
    app.button(key="btn_mk_uni_wl").click().run()
    assert app.session_state["mk_assets"] == ["ENI.MI", "UNI.MI"]
    assert any("SAP.DE" in w.value for w in app.warning)                 # missing: listed
    assert app.button(key="btn_frontier").disabled                       # until a choice
    app.button(key="btn_mk_missing_skip").click().run()                  # use the available
    assert not app.button(key="btn_frontier").disabled
    app.multiselect(key="mk_uni_f_Currency").set_value(["USD"]).run()    # filter only:
    assert app.session_state["mk_assets"] == ["ENI.MI", "UNI.MI"]        # selection kept
    assert "mk_frontier" not in app.session_state                       # and no solver run
    app.multiselect(key="mk_uni_f_Currency").set_value([]).run()
    app.button(key="btn_mk_uni_clear").click().run()
    app.multiselect(key="mk_uni_f_Index").set_value(["S&P 100"]).run()   # filter only:
    assert app.session_state["mk_assets"] == []                          # nothing selected
    assert app.multiselect(key="mk_uni_f_Coverage").value == ["5-10 years", "10-20 years", "20+ years"]
    app.multiselect(key="mk_uni_f_Coverage").set_value([]).run()
    app.button(key="btn_mk_uni_all").click().run()                       # explicit
    assert app.session_state["mk_assets"] == ["AAPL", "MSFT"]
    app.text_input(key="mk_uni_wlname").set_value("US pair").run()
    app.button(key="btn_mk_uni_save").click().run()
    assert wl.load("US pair")["tickers"] == ["AAPL", "MSFT"]


def test_earlier_group_names_in_a_session_are_read_as_the_new_ones(yahoo, wdir):
    for t in ("AAPL", "MSFT"):                          # two titles: the source block shows
        cs.get_data(t)
    app = AppTest.from_file(APP, default_timeout=300)
    app.session_state["cat_f_Index"] = ["FTSE 100 (top 50)", "FTSE MIB 40"]  # before the
    app.session_state["mk_uni_src"] = "Market group"                    # widgets (removed)
    app.session_state["cat_group"] = "S&P 100"                          # removed selectors:
    app.session_state["mk_uni_grp"] = "DAX 40"                          # their state goes
    app.run()
    assert not app.exception
    assert "cat_group" not in app.session_state and "mk_uni_grp" not in app.session_state
    assert app.session_state["cat_f_Index"] == ["FTSE 100", "FTSE MIB"]
    assert app.multiselect(key="cat_f_Index").options == ["S&P 100", "DAX 40", "FTSE MIB",
                                                          "FTSE 100"]
    open_tab(app, "Markowitz")                          # the source runs with its tab
    assert app.session_state["mk_uni_src"] == "Manual selection"


def test_default_beta_benchmarks_ship_usable_offline():
    import numpy as np
    for ticker in [indices.GLOBAL_BENCHMARK, *indices.LOCAL_BENCHMARKS.values()]:
        root = Path(cs.SEED_DIR)
        frame = pd.read_parquet(root / f'{ticker}.parquet', columns=['Adj Close'])
        meta = json.loads((root / f'{ticker}.json').read_text())
        assert meta['rows'] == len(frame) and meta['info']['currency']
        assert meta['info']['type'] == 'ETF'
        assert (meta['info']['country'], meta['info']['currency']) == indices.BENCHMARK_MARKETS[ticker]
        assert frame.index.is_unique and frame.index.is_monotonic_increasing
        assert np.isfinite(frame['Adj Close']).all() and (frame['Adj Close'] > 0).all()
        assert frame.index.max() >= frame.index.min() + pd.DateOffset(years=5)
