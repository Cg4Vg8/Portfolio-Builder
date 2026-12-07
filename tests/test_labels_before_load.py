"""Private labels set before a history enters the cache (Catalog tab: typed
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

import cache_store as cs
import tab_download
import ui
import workspace as ws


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


def test_typed_tickers_labels_before_loading(app, scripted, monkeypatch):
    labels = {"Name": "My Apple", "Type": "Stock", "Currency": "USD", "Country": "WORLD",
              "Sector": "Technology", "Industry": "Devices"}
    scripted["edits"]["custom_labels_"] = {"AAPL": labels}
    open_tab(app, "Download")
    app.text_area(key="multi_text").set_value("AAPL MSFT").run()
    app.checkbox(key="custom_edit_labels").check().run()
    shown = scripted["seen"]["custom_labels_"][-1]
    assert list(shown["Ticker"]) == ["AAPL", "MSFT"]
    assert list(shown.columns) == ["Ticker", "Name", "Type", "Currency", "Country",
                                   "Sector", "Industry"]
    app.button(key="btn_single").click().run()
    assert not app.exception and not app.error, [e.value for e in app.error]
    assert {"AAPL", "MSFT"} <= set(ws.assets())
    info = cs.asset_info("AAPL")
    assert info == {k.lower(): v for k, v in labels.items()}
    assert ws.labels("MSFT") == {}                        # untouched row: no override
    _other_user_sees_provider_values(monkeypatch, "AAPL", "country")
    _update_keeps_labels("AAPL", {k.lower(): v for k, v in labels.items()})


def test_invalid_label_is_rejected_and_nothing_is_loaded(app, scripted):
    scripted["edits"]["custom_labels_"] = {"AAPL": {"Sector": "Not a sector"}}
    open_tab(app, "Download")
    app.text_area(key="multi_text").set_value("AAPL").run()
    app.checkbox(key="custom_edit_labels").check().run()
    app.button(key="btn_single").click().run()
    assert not app.exception
    assert "AAPL" not in ws.assets() and ws.labels("AAPL") == {}
    assert [t for t, why in app.session_state["single_failed"]
            if why.startswith("invalid label:") and "Not a sector" in why] == ["AAPL"]


def test_catalog_selection_labels_before_loading(app, scripted, monkeypatch):
    scripted["edits"]["catalog_labels_"] = {"MSFT": {"Country": "Ireland",
                                                     "Industry": "Cloud"}}
    open_tab(app, "Download")
    app.session_state["cat_sel"] = {"AAPL", "MSFT"}
    app.run()
    app.checkbox(key="catalog_edit_labels").check().run()
    shown = scripted["seen"]["catalog_labels_"][-1].set_index("Ticker")
    assert shown.loc["MSFT", "Name"] and shown.loc["MSFT", "Country"] == "United States"
    app.button(key="btn_cat_dl").click().run()
    assert not app.exception and not app.error, [e.value for e in app.error]
    assert {"AAPL", "MSFT"} <= set(ws.assets())
    assert ws.labels("MSFT") == {"country": "Ireland", "industry": "Cloud"}
    assert ws.labels("AAPL") == {}
    _other_user_sees_provider_values(monkeypatch, "MSFT", "country")
    _update_keeps_labels("MSFT", {"country": "Ireland", "industry": "Cloud"})


def test_csv_ticker_list_labels_before_loading(app, scripted):
    scripted["uploads"]["multi_file"] = Upload(b"Ticker\nMSFT\nENI.MI\n", "list.csv")
    scripted["edits"]["custom_labels_"] = {"ENI.MI": {"Country": "Europe",
                                                      "Name": "Eni (mine)"}}
    open_tab(app, "Download")
    app.checkbox(key="custom_edit_labels").check().run()
    assert list(scripted["seen"]["custom_labels_"][-1]["Ticker"]) == ["MSFT", "ENI.MI"]
    app.button(key="btn_single").click().run()
    assert not app.exception and not app.error, [e.value for e in app.error]
    assert {"MSFT", "ENI.MI"} <= set(ws.assets())
    assert ws.labels("ENI.MI") == {"country": "Europe", "name": "Eni (mine)"}
    assert ws.labels("MSFT") == {}


def test_csv_history_import_with_labels(app, scripted, monkeypatch):
    days = pd.bdate_range("2020-01-01", periods=400)
    csv = "Date,Close\n" + "\n".join(f"{d.date()},{100 + i * .1:.2f}"
                                    for i, d in enumerate(days))
    scripted["uploads"]["imp_files"] = [Upload(csv.encode(), "MYFUND.csv")]
    scripted["edits"]["imp_plan_"] = {0: {"Name": "My balanced fund", "Type": "Fund",
                                          "Currency": "EUR", "Country": "Italy",
                                          "Industry": "Balanced"}}
    open_tab(app, "Download")
    app.button(key="btn_import").click().run()
    assert not app.exception and not app.error, [e.value for e in app.error]
    assert app.session_state["imp_results"] == ["MYFUND"]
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
    assert "1 instruments in the label editor" in " ".join(c.value for c in app.caption)


def test_coverage_starts_at_5_10_years_and_is_independent_of_the_period(app):
    from test_optimizer_tab import ready
    ready(app, titles=("AAPL", "MSFT"), fx=False)
    period = (app.session_state["mk_start"], app.session_state["mk_end"])
    cov = app.multiselect(key="mk_uni_f_Coverage")
    assert cov.value == ["5-10 years"]
    cov.set_value([]).run()
    assert not app.exception and app.multiselect(key="mk_uni_f_Coverage").value == []
    assert (app.session_state["mk_start"], app.session_state["mk_end"]) == period
    app.multiselect(key="mk_uni_f_Coverage").set_value(["20+ years"]).run()
    assert (app.session_state["mk_start"], app.session_state["mk_end"]) == period
