"""Private labels set after loading, never before (Catalog tab: typed
tickers, catalog selection, CSV ticker list, CSV price history), the Cache
tab's "My labels" editor following the table above, and the Markowitz
Coverage default.

AppTest cannot upload files nor type into a data editor: `scripted` replaces
only those two widgets (st.file_uploader and ui.edit_df) with scripted ones;
everything else — validation, download, saving, privacy, updates — is the
real app code against the fake Yahoo of conftest.py."""
import io

import pandas as pd
import pytest
from conftest import open_tab
from streamlit.delta_generator import DeltaGenerator
from streamlit.testing.v1 import AppTest
from test_app_ui import APP

from app import tab_download, ui
from data import cache_store as cs
from data import workspace as ws


class Upload(io.BytesIO):
    def __init__(self, data: bytes, name: str):
        super().__init__(data)
        self.name, self.file_id = name, name


@pytest.fixture
def scripted(monkeypatch):
    """edits[key prefix] = {ticker or row number: {column: value}}; seen[key prefix] =
    the frames the editor showed; uploads[widget key] = file(s)."""
    state = {"edits": {}, "seen": {}, "uploads": {}}
    real = ui.edit_df

    def edit_df(data, **kw):
        key = kw.get("key", "")
        for prefix, rows in state["edits"].items():
            if key.startswith(prefix):
                state["seen"].setdefault(prefix, []).append(data.copy())
                data = data.copy()
                for which, cols in rows.items():
                    i = which if isinstance(which, int) else \
                        data.index[data["Ticker"] == which][0]
                    for c, v in cols.items():
                        data.loc[i, c] = v
                real(data, **kw)                   # the widget is still drawn
                return data
        return real(data, **kw)

    def file_uploader(self, label, *a, key=None, accept_multiple_files=False, **kw):
        f = state["uploads"].get(key)
        if f is None:
            return [] if accept_multiple_files else None
        for x in (f if isinstance(f, list) else [f]):
            x.seek(0)
        return f

    monkeypatch.setattr(ui, "edit_df", edit_df)
    monkeypatch.setattr(tab_download, "edit_df", edit_df)
    monkeypatch.setattr(DeltaGenerator, "file_uploader", file_uploader)
    import streamlit as st
    monkeypatch.setattr(st, "file_uploader", lambda *a, **k: file_uploader(None, *a, **k))
    return state


@pytest.fixture
def app(yahoo, scripted):
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception
    return at


def _other_user_sees_provider_values(monkeypatch, ticker, field):
    mine = cs.asset_info(ticker)[field]
    monkeypatch.setenv("OHLCV_USER_SPACE", "someone-else")
    theirs = cs.asset_info(ticker)[field]
    monkeypatch.setenv("OHLCV_USER_SPACE", "test")
    assert theirs == cs.asset_info(ticker, auto_only=True)[field] != mine
    assert cs.asset_info(ticker)[field] == mine


def _update_keeps_labels(ticker, labels):
    df, meta = cs.load_cache(ticker)
    cs.save_cache(ticker, df.iloc[:-3], meta)             # three sessions behind
    _, src = cs.get_data(ticker)
    assert src == "updated"
    cs.get_data(ticker, force=True)                       # and a full re-download
    info = cs.asset_info(ticker)
    assert {k: info[k] for k in labels} == labels


LABELS = {"Name": "My Apple", "Type": "Stock", "Currency": "USD", "Country": "WORLD",
          "Sector": "Technology", "Industry": "Devices"}
COLUMNS = ["Ticker", "Name", "Type", "Currency", "Country", "Sector", "Industry",
           "Index (official)", "My index groups", "Yahoo Finance says"]


def _no_editor_before_loading(app):
    """No label editor and no "Edit my labels before loading" box before Load."""
    assert not [c for c in app.checkbox if "before loading" in str(c.label)]
    assert "custom_edit_labels" not in app.session_state
    assert "catalog_edit_labels" not in app.session_state


def _save(app, key):
    app.button(key=f"btn_save_info_{key}").click().run()
    assert not app.exception


@pytest.mark.parametrize("details", [False, True])
def test_typed_tickers_labels_after_loading(app, scripted, monkeypatch, details):
    open_tab(app, "Download")
    if details:
        app.checkbox(key="cat_show_details").check()
    app.text_area(key="multi_text").set_value("AAPL MSFT").run()
    _no_editor_before_loading(app)
    assert "info_editor_dl" not in scripted["seen"]
    app.button(key="btn_single").click().run()
    assert not app.exception and not app.error, [e.value for e in app.error]
    assert {"AAPL", "MSFT"} <= set(ws.assets())
    assert ws.labels("AAPL") == {}                        # nothing set before loading
    app.session_state["dl_labels_open"] = True
    scripted["edits"]["info_editor_dl"] = {"AAPL": LABELS}
    app.run()
    shown = scripted["seen"]["info_editor_dl"][-1]
    assert list(shown["Ticker"]) == ["AAPL", "MSFT"] and list(shown.columns) == COLUMNS
    _save(app, "dl")
    assert not app.error, [e.value for e in app.error]
    info = cs.asset_info("AAPL")
    assert info == {k.lower(): v for k, v in LABELS.items()}
    assert set(ws.labels("AAPL")) <= {k.lower() for k in LABELS}
    assert ws.labels("MSFT") == {}                        # untouched row: no override
    _other_user_sees_provider_values(monkeypatch, "AAPL", "country")
    _update_keeps_labels("AAPL", {k.lower(): v for k, v in LABELS.items()})


def test_invalid_label_after_loading_is_not_saved(app, scripted):
    open_tab(app, "Download")
    app.text_area(key="multi_text").set_value("AAPL").run()
    app.button(key="btn_single").click().run()
    assert "AAPL" in ws.assets()                          # the history is loaded anyway
    app.session_state["dl_labels_open"] = True
    scripted["edits"]["info_editor_dl"] = {"AAPL": {"Sector": "Not a sector"}}
    app.run()
    _save(app, "dl")
    assert ws.labels("AAPL") == {}
    assert any("Not a sector" in e.value for e in app.error)


def test_catalog_selection_labels_after_loading(app, scripted, monkeypatch):
    open_tab(app, "Download")
    app.session_state["cat_sel"] = {"AAPL", "MSFT"}
    app.run()
    _no_editor_before_loading(app)
    app.button(key="btn_cat_dl").click().run()
    assert not app.exception and not app.error, [e.value for e in app.error]
    assert {"AAPL", "MSFT"} <= set(ws.assets())
    app.session_state["dl_labels_open"] = True
    scripted["edits"]["info_editor_dl"] = {"MSFT": {"Country": "Ireland",
                                                    "Industry": "Cloud"}}
    app.run()
    shown = scripted["seen"]["info_editor_dl"][-1].set_index("Ticker")
    assert set(shown.index) == {"AAPL", "MSFT"}
    _save(app, "dl")
    assert ws.labels("MSFT") == {"country": "Ireland", "industry": "Cloud"}
    assert ws.labels("AAPL") == {}
    _other_user_sees_provider_values(monkeypatch, "MSFT", "country")
    _update_keeps_labels("MSFT", {"country": "Ireland", "industry": "Cloud"})


def test_csv_ticker_list_labels_after_loading(app, scripted):
    scripted["uploads"]["multi_file"] = Upload(b"Ticker\nMSFT\nENI.MI\n", "list.csv")
    open_tab(app, "Download")
    _no_editor_before_loading(app)
    app.button(key="btn_single").click().run()
    assert not app.exception and not app.error, [e.value for e in app.error]
    assert {"MSFT", "ENI.MI"} <= set(ws.assets())
    app.session_state["dl_labels_open"] = True
    scripted["edits"]["info_editor_dl"] = {"ENI.MI": {"Country": "Europe",
                                                      "Name": "Eni (mine)"}}
    app.run()
    assert list(scripted["seen"]["info_editor_dl"][-1]["Ticker"]) == ["MSFT", "ENI.MI"]
    _save(app, "dl")
    assert ws.labels("ENI.MI") == {"country": "Europe", "name": "Eni (mine)"}
    assert ws.labels("MSFT") == {}


def test_csv_history_import_labels_after_importing(app, scripted, monkeypatch):
    days = pd.bdate_range("2020-01-01", periods=400)
    csv = "Date,Close\n" + "\n".join(f"{d.date()},{100 + i * .1:.2f}"
                                    for i, d in enumerate(days))
    scripted["uploads"]["imp_files"] = [Upload(csv.encode(), "MYFUND.csv")]
    scripted["edits"]["imp_plan_"] = {}                  # only to see the plan
    open_tab(app, "Download")
    plan = scripted["seen"]["imp_plan_"][-1]
    assert list(plan.columns) == ["File", "Ticker", "Adj Close", "Dividends"]
    app.button(key="btn_import").click().run()
    assert not app.exception and not app.error, [e.value for e in app.error]
    assert app.session_state["imp_results"] == ["MYFUND"]
    assert ws.labels("MYFUND") == {}
    scripted["edits"]["info_editor_imp"] = {"MYFUND": {
        "Name": "My balanced fund", "Type": "Fund", "Currency": "EUR",
        "Country": "Italy", "Industry": "Balanced"}}
    app.run()
    assert list(scripted["seen"]["info_editor_imp"][-1]["Ticker"]) == ["MYFUND"]
    _save(app, "imp")
    assert not app.error, [e.value for e in app.error]
    info = cs.asset_info("MYFUND")
    assert (info["name"], info["type"], info["currency"], info["country"],
            info["industry"]) == ("My balanced fund", "Fund", "EUR", "Italy", "Balanced")
    assert cs.ticker_currency("MYFUND") == "EUR"
    monkeypatch.setenv("OHLCV_USER_SPACE", "someone-else")     # a private import
    assert "MYFUND" not in cs.cached_tickers() and cs.asset_info("MYFUND")["country"] is None


def test_my_labels_follow_search_filter_and_sort_with_autosave(app, scripted):
    open_tab(app, "Download")
    app.text_area(key="multi_text").set_value("AAPL MSFT ENI.MI").run()
    app.button(key="btn_single").click().run()
    open_tab(app, "Cache")
    app.session_state["cache_labels_open"] = True
    app.session_state["cache_filters_open"] = True
    app.run()
    app.checkbox(key="info_autosave_cache").check().run()
    seen = scripted["seen"]
    # search above: only MSFT; the first row of the editor is MSFT
    scripted["edits"]["info_editor_cache"] = {0: {"Country": "Ireland"}}
    app.text_input(key="cache_search").set_value("msft").run()
    assert list(seen["info_editor_cache"][-1]["Ticker"]) == ["MSFT"]
    assert ws.labels("MSFT").get("country") == "Ireland" and not ws.labels("AAPL")
    # column filter above (currency EUR): ENI.MI only, first row = ENI.MI
    scripted["edits"].pop("info_editor_cache")
    app.text_input(key="cache_search").set_value("")
    app.session_state["cache_f0_Currency"] = ["EUR"]
    app.run()
    scripted["edits"]["info_editor_cache"] = {0: {"Country": "Europe"}}
    app.run()
    assert list(seen["info_editor_cache"][-1]["Ticker"]) == ["ENI.MI"]
    assert ws.labels("ENI.MI").get("country") == "Europe" and not ws.labels("AAPL")
    # sort above (Ticker descending): first row of the editor = the first of the table
    scripted["edits"].pop("info_editor_cache")
    app.session_state["cache_f0_Currency"] = []
    app.session_state["cache_sort"] = ["Ticker ↓"]
    app.run()
    scripted["edits"]["info_editor_cache"] = {0: {"Name": "Top row"}}
    app.run()
    rows = list(seen["info_editor_cache"][-1]["Ticker"])
    top = next(d.value for d in app.dataframe if "Freshness" in d.value.columns)
    assert rows == list(top["Ticker"]) and rows == sorted(rows, key=str.upper, reverse=True)
    assert ws.labels(rows[0]).get("name") == "Top row"
    assert all(ws.labels(t).get("name") != "Top row" for t in rows[1:])
    # the label search inside the editor narrows further
    scripted["edits"].pop("info_editor_cache")
    app.text_input(key="cache_label_search").set_value("aapl").run()
    assert "1 instrument in the label editor" in " ".join(c.value for c in app.caption)


def test_coverage_starts_at_5_years_or_more_and_is_independent_of_the_period(app):
    from test_tab_markowitz import ready
    ready(app, titles=("AAPL", "MSFT"), fx=False)
    period = (app.session_state["mk_start"], app.session_state["mk_end"])
    cov = app.multiselect(key="mk_uni_f_Coverage")
    assert cov.value == ["5-10 years", "10-20 years", "20+ years"]
    cov.set_value([]).run()
    assert not app.exception and app.multiselect(key="mk_uni_f_Coverage").value == []
    assert (app.session_state["mk_start"], app.session_state["mk_end"]) == period
    app.multiselect(key="mk_uni_f_Coverage").set_value(["20+ years"]).run()
    assert (app.session_state["mk_start"], app.session_state["mk_end"]) == period
