"""Market groups: one multiple-choice filter (union, empty = all) in Catalog,
Cache, Watchlists and Markowitz, independent of the selection."""
import re
from pathlib import Path

import pandas as pd
import pytest
from conftest import open_tab
from streamlit.testing.v1 import AppTest

from data import cache_store as cs
from data import catalog, indices

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "ohlcv_app.py")
GROUPS = ["S&P 100", "DAX 40", "FTSE MIB", "FTSE 100"]


# --- the filter logic ----------------------------------------------------------------
def test_group_options_are_the_four_groups_in_a_fixed_order():
    assert catalog.group_options() == GROUPS
    assert catalog.group_options(catalog.load()["Index"]) == GROUPS
    assert catalog.group_options(pd.Series(["FTSE MIB 40", "", None])) == GROUPS  # legacy


def test_empty_single_multiple_all_and_duplicates():
    cat = catalog.load()

    def tickers(groups):
        return set(catalog.filter_frame(cat, "", Index=groups)["Ticker"])
    assert tickers([]) == set(cat["Ticker"])                              # empty: no filter
    assert tickers(["DAX 40"]) == set(indices.DAX40)                      # single
    assert tickers(["DAX 40", "FTSE MIB"]) == set(indices.DAX40) | set(indices.FTSEMIB40)
    every = set().union(*map(set, indices.INDICES.values()))
    assert tickers(GROUPS) == every                                       # all: the union
    assert tickers(["FTSE MIB 40"]) == set(indices.FTSEMIB40)             # earlier name
    df = pd.DataFrame({"Ticker": ["X", "Y", "Z"], "Name": ["x", "y", "z"],
                       "Index": ["S&P 100, DAX 40", "DAX 40", ""]})
    both = catalog.filter_frame(df, "", Index=["S&P 100", "DAX 40"])
    assert list(both["Ticker"]) == ["X", "Y"]                             # X listed once
    assert catalog.filter_frame(df, "", Index=["S&P 100"])["Ticker"].tolist() == ["X"]


# --- the app -------------------------------------------------------------------------
@pytest.fixture
def app(yahoo, private_space):
    cs.get_data("ESTR")
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception
    return at


def shown(at, key):
    """(selected, shown, total) from the caption of the selection table `key`."""
    for c in at.caption:
        m = re.search(r"\*\*(\d+)\*\* \w[\w ]* · (\d+) of (\d+) shown", c.value)
        if m and c.key is None:
            return tuple(int(x) for x in m.groups())
    raise AssertionError("no selection caption")


def test_catalog_groups_filter_only_and_reset(app, yahoo):
    open_tab(app, "Catalog")
    box = app.multiselect(key="cat_f_Index")
    assert box.label == catalog.GROUP_LABEL and box.value == [] and box.options == GROUPS
    total = len(catalog.load())
    assert shown(app, "cat") == (total, total, total)                     # empty: all, selected
    yahoo.calls.clear()
    box.set_value(["S&P 100"]).run()
    assert shown(app, "cat") == (len(indices.SP100), len(indices.SP100), total)       # single
    app.multiselect(key="cat_f_Index").set_value(["S&P 100", "FTSE 100"]).run()
    assert shown(app, "cat")[1] == len(indices.SP100) + len(indices.FTSE100)  # union
    app.multiselect(key="cat_f_Index").set_value(GROUPS).run()
    assert shown(app, "cat")[1] == len(catalog.filter_frame(catalog.load(), "", Index=GROUPS))
    # choosing groups downloaded and added nothing
    assert not yahoo.calls
    assert "MSFT" not in cs.cached_tickers()
    # explicit selection, kept when a group is removed or the filter is cleared
    app.multiselect(key="cat_f_Index").set_value(["DAX 40"]).run()
    app.button(key="btn_cat_all").click().run()
    assert app.session_state["cat_sel"] == set(indices.DAX40)
    app.multiselect(key="cat_f_Index").set_value(["DAX 40", "FTSE MIB"]).run()
    app.multiselect(key="cat_f_Index").set_value(["FTSE MIB"]).run()     # remove one
    assert app.session_state["cat_sel"] == set(indices.DAX40)
    app.multiselect(key="cat_f_Index").set_value([]).run()               # reset
    assert shown(app, "cat") == (len(indices.DAX40), total, total)
    assert not app.exception and not yahoo.calls


def test_cache_column_filter_uses_the_same_groups(app, yahoo):
    open_tab(app, "Catalog")                                     # add to my cache
    app.text_area(key="multi_text").set_value("AAPL, MSFT, ENI.MI, ACWI")
    app.button(key="btn_single").click().run()
    assert not app.exception
    open_tab(app, "Cache")
    app.session_state["cache_filters_open"] = True
    app.run()
    key = "cache_f0_Index"
    box = app.multiselect(key=key)
    assert box.label == catalog.GROUP_LABEL
    assert [o.split(" · ")[0] for o in box.options] == GROUPS          # "S&P 100 · 2"

    def tickers():
        return set(next(d.value for d in app.dataframe
                        if "Freshness" in d.value.columns)["Ticker"])
    everything = tickers()
    assert {"AAPL", "MSFT", "ENI.MI"} <= everything
    box.set_value(["S&P 100"]).run()
    assert tickers() == {"AAPL", "MSFT"}
    app.multiselect(key=key).set_value(["S&P 100", "FTSE MIB"]).run()
    assert tickers() == {"AAPL", "MSFT", "ENI.MI"}
    assert any("1 active" in e.label for e in app.expander)
    app.button(key="btn_cache_reset").click().run()                     # reset all filters
    assert tickers() == everything
    assert not app.exception


def test_markowitz_starts_empty_and_groups_never_select(app, yahoo):
    for t in ("AAPL", "MSFT", "ENI.MI"):
        cs.get_data(t)
    open_tab(app, "Markowitz")
    assert app.session_state["mk_assets"] == []
    assert app.multiselect(key="mk_uni_f_Index").label == catalog.GROUP_LABEL
    assert "Market group" not in app.radio(key="mk_uni_src").options
    app.multiselect(key="mk_uni_f_Index").set_value(["S&P 100", "FTSE MIB"]).run()
    assert app.session_state["mk_assets"] == []                          # filter only
    assert "mk_frontier" not in app.session_state                       # nothing computed
    assert app.multiselect(key="mk_uni_f_Coverage").value == ["5-10 years", "10-20 years", "20+ years"]
    app.multiselect(key="mk_uni_f_Coverage").set_value([]).run()
    app.button(key="btn_mk_uni_all").click().run()
    assert set(app.session_state["mk_assets"]) == {"AAPL", "MSFT", "ENI.MI"}
    app.multiselect(key="mk_uni_f_Index").set_value(["FTSE MIB"]).run()  # selection kept
    assert set(app.session_state["mk_assets"]) == {"AAPL", "MSFT", "ENI.MI"}
    assert "mk_frontier" not in app.session_state and not app.exception


def test_watchlist_editor_has_the_group_filter_and_keeps_the_list(app):
    from data import watchlists as wl
    wl.save("Mix", ["AAPL", "SAP.DE"])
    open_tab(app, "Watchlists")                                  # the only one: shown
    boxes = [m for m in app.multiselect if m.label == catalog.GROUP_LABEL]
    assert boxes and boxes[0].options == GROUPS and boxes[0].value == []
    boxes[0].set_value(["DAX 40"]).run()
    assert wl.load("Mix")["tickers"] == ["AAPL", "SAP.DE"]               # unchanged
    assert not app.exception


def test_or_within_a_filter_and_between_filters():
    cat = catalog.load()

    def rows(**f):
        return catalog.filter_frame(cat, "", **f)
    assert len(rows()) == len(cat)                                        # all empty: all
    tech = rows(Sector=["Technology"])
    assert len(tech) and (tech["Sector"] == "Technology").all()          # Index empty + sector
    assert set(tech["Ticker"]) == set(cat.loc[cat["Sector"] == "Technology", "Ticker"])
    eur = rows(Currency=["EUR"])
    assert set(eur["Ticker"]) == set(cat.loc[cat["Currency"] == "EUR", "Ticker"])
    both = rows(Index=["S&P 100", "DAX 40"], Sector=["Technology"])     # OR within, AND
    want = {t for t in set(indices.SP100) | set(indices.DAX40)            # between
            if t in set(tech["Ticker"])}
    assert set(both["Ticker"]) == want and len(want) > 1
    assert {"SAP.DE", "AAPL"} <= want


def test_no_single_group_selector_and_empty_filters_in_any_tab(app):
    from data import watchlists as wl
    wl.save("Mix", ["AAPL", "SAP.DE"])
    for t in ("AAPL", "MSFT"):
        cs.get_data(t)
    for tab in ("Catalog", "Cache", "Watchlists", "Markowitz"):
        open_tab(app, tab)
        # (the "Manage my index groups" editor picks a group to edit: not a filter)
        assert not [s for s in app.selectbox if not str(s.key).startswith("grp_sel_")
                    and ("group" in s.label.lower() or s.label in ("Index", "Market group"))]
        assert not [b for b in app.button if "entire index" in b.label.lower()
                    or b.label == "Use group"]
        # filters empty, except Markowitz Coverage (default: at least 5 years)
        expected = {"mk_uni_f_Coverage": ["5-10 years", "10-20 years", "20+ years"]}
        assert all(m.value == expected.get(m.key, []) for m in app.multiselect
                   if m.key and "_f" in m.key), tab
    open_tab(app, "Catalog")
    assert [m.label for m in app.multiselect if m.key and m.key.startswith("cat_f_")] == [
        "Index", "Country", "Sector", "Currency", "Asset class", "Cache"]
    assert all(m.placeholder == "All" for m in app.multiselect
               if m.key and m.key.startswith("cat_f_"))
    assert app.session_state["cat_sel"] == set(catalog.load()["Ticker"])  # all, at the start
