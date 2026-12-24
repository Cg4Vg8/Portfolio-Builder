"""
UI tests: run the real Streamlit app headlessly (streamlit.testing) against
the fake Yahoo from conftest.py and check that the euro-history note
("downloaded from 2002-01-01") is shown wherever a euro-area history appears.

The CSV list upload of the "Catalog" tab cannot be driven here
(AppTest has no file upload); the tickers it reads are parsed by
parse_tickers_csv / normalize_tickers and then follow the same path as the
typed list, which is tested below.
"""
import json
from pathlib import Path

import pandas as pd
import pytest
from conftest import open_tab
from streamlit.testing.v1 import AppTest

from data import cache_store as cs

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "ohlcv_app.py")


def src_of(module):
    return (ROOT / "app" / f"{module}.py").read_text(encoding="utf-8")
NOTE = "Euro-area history"


def notes(at):
    """Text of every info box and caption currently on the page."""
    return [e.value for e in [*at.info, *at.caption]]


def cache_row(at, ticker):
    """The ticker's row in the Cache-tab overview table."""
    return _cache_table(at).set_index("Ticker").loc[ticker]


def is_stale(row):
    return row["Freshness"] in ("Stale", "Update failed")


def has_note(at, ticker):
    return any(NOTE in v and ticker in v for v in notes(at))


@pytest.fixture
def app(yahoo):
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception
    return at


def load(at, tickers, extras=True, details=False):
    """Load tickers from the Catalog tab (`details`: charts and details after
    the download, off by default)."""
    open_tab(at, "Download")
    if not extras:
        at.checkbox(key="single_ext").uncheck()
    if details:
        at.checkbox(key="cat_show_details").check()
    at.text_area(key="multi_text").set_value(tickers)
    at.button(key="btn_single").click().run()
    assert not at.exception
    return at


def test_adj_close_checkbox_is_on_by_default(app):
    assert app.checkbox(key="single_ext").value is True


def test_restored_settings_win_without_a_widget_state_warning(yahoo, monkeypatch):
    """A backup restore writes the saved settings in Session State before the
    widgets exist: the saved values win over the widgets' defaults and the
    app's .streamlit/config.toml keeps Streamlit from logging its "default
    value but also set via the Session State API" warning for them."""
    from streamlit import config
    from streamlit.elements.lib import policies
    logged = []
    monkeypatch.setattr(policies, "_shown_default_value_warning", False)
    monkeypatch.setattr(policies._LOGGER, "warning",
                        lambda msg, *a, **k: logged.append(msg % a))
    toml = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert "disableWidgetStateDuplicationWarning = true" in toml
    assert config.get_option("global.disableWidgetStateDuplicationWarning") is True
    at = AppTest.from_file(APP, default_timeout=180)
    at.session_state["single_ext"] = False       # value=True widget
    at.session_state["mk_short"] = True          # value=False widget
    at.run()
    assert not at.exception
    assert at.checkbox(key="single_ext").value is False
    assert not [m for m in logged if "Session State API" in m]


def test_market_data_cron_avoids_minute_zero_and_covers_the_rome_evening():
    """GitHub drops scheduled runs under load, above all at minute 0, and starts
    the others hours late: triggers off the hour, all day (is_due keeps one
    update per slot)."""
    text = (ROOT / ".github/workflows/update-data.yml").read_text(encoding="utf-8")
    cron = next(l.split('"')[1] for l in text.splitlines() if "cron:" in l)
    minutes, hours = cron.split()[:2]
    assert not {"0", "*"} & set(minutes.split(",")) and len(minutes.split(",")) >= 2
    first, last = (0, 23) if hours == "*" else (int(h) for h in hours.split("-"))
    assert first <= 16 and last >= 21           # 18:15 Rome in CEST is 16:15 UTC


def test_cache_tab_add_adj_close_is_on_by_default(app):
    load(app, "AAPL")                       # the Cache tab needs a ticker
    open_tab(app, "Cache")
    assert app.checkbox(key="cache_upd_ext").value is True


@pytest.mark.parametrize("extras", [True, False])
def test_single_euro_ticker_shows_note(app, extras):
    app.session_state["cat_cov"] = "Full history"            # cut at 2002
    load(app, "UNI.MI", extras=extras, details=True)
    assert has_note(app, "UNI.MI")


def test_a_history_that_starts_after_2002_has_no_note(app):
    load(app, "UNI.MI")                                       # the default: 10 years
    assert not any(NOTE in v for v in notes(app))


def test_single_us_ticker_has_no_note(app):
    load(app, "AAPL")
    assert not any(NOTE in v for v in notes(app))


def test_multiple_tickers_summary_shows_note_and_failures(app):
    app.session_state["cat_cov"] = "Full history"            # euro cutoff vs full US
    load(app, "AAPL, UNI.MI, ENI.MI, XXXNOTREAL", details=True)
    assert has_note(app, "UNI.MI") and has_note(app, "ENI.MI")
    page = " ".join(m.value for m in app.markdown)
    assert "XXXNOTREAL" in page and "not found on Yahoo Finance" in page
    app.session_state["single_lastday"] = True                # the table, opened
    app.run()
    summary = next(d.value for d in app.dataframe if "Status" in d.value.columns)
    assert summary.loc["UNI.MI", "From"] >= "2002-01-01"
    assert summary.loc["AAPL", "From"] < "2002-01-01"


def test_cache_tab_shows_note(app):
    app.session_state["cat_cov"] = "Full history"
    load(app, "UNI.MI")
    open_tab(app, "Cache")
    uni = cache_row(app, "UNI.MI")
    assert pd.Timestamp(uni["From"]) >= pd.Timestamp("2002-01-01")
    assert has_note(app, "UNI.MI")


def test_old_cache_file_is_flagged_then_redownloaded_from_2002(yahoo):
    """A pre-2002 file left by an older version: at startup it is shown as is
    (nothing cut, nothing downloaded), flagged Stale and noted; loading the
    ticker re-downloads it from Yahoo starting on 2002-01-01."""
    old = yahoo.data["UNI.MI"].drop(columns="Stock Splits")
    old.index.name = "Date"
    old.to_parquet(cs.CACHE_DIR / "UNI.MI.parquet")
    (cs.CACHE_DIR / "UNI.MI.json").write_text(json.dumps({
        "schema": 3, "last_checked": "2026-01-01", "rows": len(old),
        "from": str(old.index.min().date()), "to": str(old.index.max().date()),
        "last_close": 1.0, "columns": list(old.columns)}))
    cs.adopt_legacy_cache()                 # single-user install: its old files are its cache
    yahoo.calls.clear()
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    open_tab(at, "Cache")
    assert not at.exception and not yahoo.calls
    row = cache_row(at, "UNI.MI")
    assert pd.Timestamp(row["From"]) < pd.Timestamp("2002-01-01") and is_stale(row)
    assert has_note(at, "UNI.MI")

    load(at, "UNI.MI")
    assert yahoo.requests and all(s >= pd.Timestamp("2002-01-01")
                                  for t, s in yahoo.requests if t == "UNI.MI")
    open_tab(at, "Cache")
    row = cache_row(at, "UNI.MI")
    assert pd.Timestamp(row["From"]) >= pd.Timestamp("2002-01-01") and not is_stale(row)
    assert has_note(at, "UNI.MI")


def test_readme_tab_has_guide_and_backward_adjustment_formula(app):
    assert ":material/menu_book: README" in [t.label for t in app.tabs]
    open_tab(app, "README")
    text = " ".join(m.value for m in app.markdown)
    assert "Catalog" in text and "backward adjustment" in text
    formulas = " ".join(l.value for l in app.latex)
    assert r"AP'_t \;=\; P_t \cdot \prod_{\tau=t}^{T}\left(1 - \frac{D_{\tau+1}}{P_\tau}\right)" in formulas
    assert r"\frac{P_t}{P_{t-1} - D_t} - 1" in formulas
    assert "Catalog — how it works" in text


def test_single_box_for_one_or_many_tickers(app):
    labels = [t.label for t in app.tabs]
    assert labels[:2] == [":material/search: Catalog", ":material/database: Cache"]
    assert not any("Ticker CSV" in l for l in labels)
    assert len(app.radio) == 0 or all(r.key != "single_mode" for r in app.radio)
    assert not app.text_area(key="multi_text").value          # empty by default
    open_tab(app, "README")
    text = " ".join(m.value for m in app.markdown)
    assert "CSV with one ticker per row" in text            # README


def test_ticker_with_blank_volume_does_not_crash(yahoo):
    """Regression: an imported history with NaN volume crashed the page."""
    df = yahoo.data["AAPL"].drop(columns=["Stock Splits"]).tail(30).copy()
    df["Volume"] = float("nan")
    df.index.name = "Date"
    df.to_parquet(cs.CACHE_DIR / "NANVOL.parquet")
    (cs.CACHE_DIR / "NANVOL.json").write_text(json.dumps({"schema": 3, "imported": True}))
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    load(at, "NANVOL")
    assert not at.exception


def test_readme_has_cache_section(app):
    open_tab(app, "README")
    text = " ".join(m.value for m in app.markdown)
    assert "Cache — how it works" in text and "Clear my cache" in text and "Stale" in text


def test_readme_order_adj_close_then_divider_then_cache():
    readme = src_of("tab_readme")
    a = readme.index('anchor="readme-adj-close"')
    d = readme.index("st.divider()", a)          # the one after the Adj Close section
    c = readme.index('anchor="readme-cache"')
    assert a < d < c


def test_readme_has_markowitz_section(app):
    open_tab(app, "README")
    text = " ".join(m.value for m in app.markdown)
    formulas = " ".join(l.value for l in app.latex)
    assert "Markowitz optimization — how it works" in text
    assert r"\Sigma = 252\cdot\frac{Y^\top Y}{T-1}" in formulas
    assert r"\sigma_p = \sqrt{w^\top\Sigma w}" in formulas
    assert r"\min_w\ w^\top\Sigma w" in formulas
    assert r"(\mu - r_f 1)^\top y = 1" in formulas                 # max Sharpe, convex form
    assert "backtest" not in text.lower().split("saved portfolios")[0]


def test_readme_documents_fx_conversion(app):
    open_tab(app, "README")
    formulas = " ".join(l.value for l in app.latex)
    assert r"1 + r^{base}_{i,t} = (1 + r_{i,t})(1 + r^{X}_{t})" in formulas
    assert chr(12) not in formulas                      # no mangled \f escapes


@pytest.mark.parametrize("details", [False, True])
def test_manual_info_editor_in_download_and_cache_tabs(app, details):
    labels = [e.label for e in app.expander]
    assert not any("My labels of the loaded instruments" in l for l in labels)
    load(app, "AAPL", details=details)                 # after loading, in both views
    labels = [e.label for e in app.expander]
    assert any("My labels of the loaded instruments: name, type, currency, country, "
               "sector, industry" in l for l in labels)
    open_tab(app, "Cache")
    labels = [e.label for e in app.expander]
    assert any("My labels: name, type, currency, country, sector and industry" in l
               for l in labels)
    assert not app.exception


def test_cache_table_columns_are_autofitted():
    """autofit_columns gives each column the width of its longest value."""
    import ast
    src = src_of("ui")
    fn = next(n for n in ast.parse(src).body
              if isinstance(n, ast.FunctionDef) and n.name == "autofit_columns")
    ns = {"pd": pd, "st": __import__("streamlit")}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "autofit", "exec"), ns)
    df = pd.DataFrame({"Ticker": ["PIMCO-INCOME-WITH-ADJ-DIV", "KO"], "Rows": [771.0, 5.0]})
    cfg = ns["autofit_columns"](df, {"Rows": {"type_config": {"format": "%d"}}}, index=False)
    assert cfg["Ticker"]["width"] >= 25 * 8                       # whole name visible
    assert cfg["Rows"]["width"] < cfg["Ticker"]["width"]
    assert cfg["Rows"]["type_config"]["format"] == "%d"           # format kept


def test_ticker_column_is_locked_in_info_editor():
    """Regression: the Ticker (editor index) could be edited."""
    src = src_of("ui")
    body = src[src.index("def info_editor("):src.index("def show_ticker(")]
    assert 'disabled=["Ticker", "Index (official)", "Yahoo Finance says"]' in body
    assert "hide_index=True" in body and 'set_index("Ticker")' not in body
    assert 'tk = src.at[i, "Ticker"]' in body


def test_info_editor_autosave_off_by_default(app):
    load(app, "AAPL")
    open_tab(app, "Cache")
    app.session_state["cache_labels_open"] = True
    app.run()
    boxes = [c for c in app.checkbox if c.key and c.key.startswith("info_autosave_")]
    assert boxes and all(c.value is False for c in boxes)
    assert any(b.key == "btn_save_info_cache" for b in app.button)
    box = next(c for c in boxes if c.key == "info_autosave_cache")
    box.check().run()
    assert not app.exception
    assert not any(b.key == "btn_save_info_cache" for b in app.button)   # no button needed


def test_readme_has_table_of_contents(app):
    open_tab(app, "README")
    toc = next(m.value for m in app.markdown if m.value.lstrip().startswith("**Contents**"))
    for anchor in ("readme-download", "readme-adj-close", "readme-cache", "readme-markowitz"):
        assert f"(#{anchor})" in toc
    src = src_of("tab_readme")
    for anchor in ("readme-download", "readme-adj-close", "readme-cache", "readme-markowitz"):
        assert f'anchor="{anchor}"' in src          # each section heading has its anchor


def test_cache_download_includes_adj_close_by_default(app):
    """Adj Close is exported with its own visible button (no hidden option), and
    the full export includes OHLCV, Adj Close and Dividends."""
    load(app, "AAPL")
    open_tab(app, "Cache")
    labels = [b.label for b in app.button]
    for prefix in (":material/download: Download Close", ":material/download: Download Adj Close",
                   ":material/download: Download OHLCV + Adj + Div"):
        assert any(lab.startswith(prefix) for lab in labels), prefix


def test_cache_message_shown_below_actions_box():
    tab = src_of("tab_cache")
    shown = tab.index("    if cache_msg:\n        ui.show_outcome(cache_msg)\n    _market_data_monitor")
    assert tab.index("    _actions(selected, overview)") < shown


def test_force_refresh_is_off_and_next_to_the_extras_checkbox(app):
    box = app.checkbox(key="single_force")
    assert box.value is False and box.label == "Force refresh (ignore cache)"
    src = src_of("tab_download")
    assert "c_txt, c_csv = st.columns(2" in src                 # tickers left, CSV right
    assert "force = ck.checkbox(" in src and "want_ext = ck.checkbox(" in src  # one flow row


def _cache_table(at):
    """The Cache-tab table (a data editor with a Select column)."""
    return next(d.value for d in at.dataframe if "Freshness" in d.value.columns)


def test_cache_toolbar_filters_and_sort(app, yahoo):
    load(app, "AAPL, MSFT, ENI.MI, ^892400-USD-STRD")
    open_tab(app, "Cache")
    assert set(_cache_table(app)["Ticker"]) >= {"AAPL", "MSFT", "ENI.MI"}
    # search (ticker or name), applied at once
    app.text_input(key="cache_search").set_value("ms").run()       # ticker or name
    assert set(_cache_table(app)["Ticker"]) == {"MSFT", "^892400-USD-STRD"}  # MSCI ACWI
    app.text_input(key="cache_search").set_value("msft").run()
    assert list(_cache_table(app)["Ticker"]) == ["MSFT"]
    app.text_input(key="cache_search").set_value("").run()
    app.session_state["cache_filters_open"] = True
    app.run()
    # type pills
    app.session_state["cache_f0_Type"] = ["Index"]             # Excel-style column filter
    app.run()
    assert list(_cache_table(app)["Ticker"]) == ["^892400-USD-STRD"]
    assert "Type: Index" in " ".join(c.value for c in app.caption)
    assert any("1 active" in e.label for e in app.expander)
    # sort descending by ticker
    app.session_state["cache_f0_Type"] = []
    app.session_state["cache_sort"] = ["Ticker ↓"]
    app.run()
    t = list(_cache_table(app)["Ticker"])
    assert t == sorted(t, key=str.upper, reverse=True)
    cap = " ".join(c.value for c in app.caption)
    assert "sorted by Ticker ↓" in cap
    # quick filter: not up to date only (none here) and reset
    app.session_state["cache_quick"] = ["stale"]
    app.run()
    assert all(is_stale(r) for _, r in _cache_table(app).iterrows())
    assert "filters: Not up to date" in " ".join(c.value for c in app.caption)
    app.button(key="btn_cache_reset").click().run()
    assert app.session_state["cache_quick"] == [] and app.session_state["cache_sort"] == ["Ticker ↑"]
    assert app.session_state["cache_ver"] == 1                  # column filters recreated
    assert len(_cache_table(app)) >= 4



def test_cache_multiple_sort(app, yahoo):
    load(app, "AAPL, MSFT, ENI.MI, UNI.MI, ^892400-USD-STRD")
    open_tab(app, "Cache")
    app.session_state["cache_sort"] = ["Currency ↓", "Ticker ↑"]
    app.run()
    t = _cache_table(app)
    pairs = list(zip(t["Currency"], t["Ticker"]))
    ccys = [c for c, _ in pairs if isinstance(c, str) and c]
    assert ccys == sorted(ccys, key=str.upper, reverse=True)         # first key: Currency ↓
    usd = [tk for c, tk in pairs if c == "USD"]
    assert usd == sorted(usd, key=str.upper)                       # tie broken by ticker
    assert "sorted by Currency ↓, then Ticker ↑" in " ".join(c.value for c in app.caption)


def test_parse_sort_keys_flips_in_place():
    from app import table_tools as tt
    cols = ["Ticker", "Rows"]
    assert tt.parse_sort(["Ticker ↑", "Rows ↓", "Ticker ↓"], cols) == \
        [("Ticker", False), ("Rows", False)]
    assert tt.parse_sort([], cols) == []


def test_excel_style_column_filters_unit():
    """Filters on several columns combine (AND); values within a column combine (OR);
    number and date ranges; yes/no."""
    df = pd.DataFrame({"T": ["A", "B", "C", "D"], "Cur": ["USD", "EUR", "USD", None],
                       "N": [1, 5, 10, 20], "Ok": [True, False, True, True],
                       "D": pd.to_datetime(["2024-01-01", "2024-06-01", "2025-01-01",
                                            "2025-06-01"])})
    at = AppTest.from_string(
        "import streamlit as st, pandas as pd\n"
        "from app import table_tools as tt\n"
        "df = st.session_state['df']\n"
        "out, act = tt.column_filters(df, 'x', ['Cur', 'N', 'Ok', 'D'])\n"
        "st.session_state['out'] = list(out['T']); st.session_state['act'] = act\n")
    at.session_state["df"] = df
    at.run()
    assert at.session_state["out"] == ["A", "B", "C", "D"] and at.session_state["act"] == []
    at.session_state["x_f0_Cur"] = ["USD", "(blank)"]             # OR within a column
    at.run()
    assert at.session_state["out"] == ["A", "C", "D"]
    at.session_state["x_f0_Ok"] = "Yes"                           # AND across columns
    at.session_state["x_f0_N_1_20"] = (2, 20)
    at.run()
    assert at.session_state["out"] == ["C", "D"] and len(at.session_state["act"]) == 3
    dates = [k for k in at.session_state if str(k).startswith("x_f0_D_")]
    at.session_state[dates[0]] = (pd.Timestamp("2025-03-01").date(),
                                  pd.Timestamp("2025-06-01").date())
    at.run()
    assert at.session_state["out"] == ["D"]


def test_readme_has_a_map_of_all_tabs(app):
    open_tab(app, "README")
    code = " ".join(c.value for c in app.code)
    for tab in ("CATALOG", "CACHE", "MARKOWITZ OPTIMIZATION", "SAVED PORTFOLIOS",
                "README", "Calculate frontier", "Efficient frontier", "Data and method",
                "Filter by column"):
        assert tab in code, tab
    toc = next(m.value for m in app.markdown if m.value.lstrip().startswith("**Contents**"))
    assert "(#readme-map)" in toc
    labels = [t.label.split(" ", 1)[1].upper() for t in app.tabs]
    for lbl in labels:                                   # every real tab is in the map
        assert lbl in code, lbl


def test_cache_ticker_list_download_and_round_trip(app):
    load(app, "AAPL, MSFT, ENI.MI")
    open_tab(app, "Cache")
    btn = next(b for b in app.get("download_button") if b.proto.label.startswith(":material/download: Ticker list"))
    assert "(3)" in btn.proto.label     # nothing else downloaded: other tabs did not run
    src = src_of("tab_cache")
    ns = {}
    exec(src[src.index("def ticker_list_csv("):src.index("def _reset_cache_filters(")], ns)
    data = ns["ticker_list_csv"](["AAPL", "ENI.MI", "MSFT"])
    assert data.decode().splitlines() == ["Ticker", "AAPL", "ENI.MI", "MSFT"]   # 1 column
    # the same file is accepted by the Download tab's CSV list
    from data.csv_import import parse_ticker_list
    tickers, invalid = parse_ticker_list(data)
    assert tickers == ["AAPL", "ENI.MI", "MSFT"] and not invalid



def test_risk_free_rates_are_cache_histories(app):
    """No separate rates section: ESTR is a history of the cache, type Risk-free."""
    assert "### Risk-free rates" not in [m.value for m in app.markdown]
    cs.get_data("ESTR")
    open_tab(app, "Cache")
    assert not app.exception
    assert cs.cache_overview().set_index("Ticker").loc["ESTR", "Type"] == "Risk-free"


# --- fast downloads: charts and details are optional (off by default) ---------------
def _count_charts(monkeypatch):
    import streamlit
    calls = {"chart": 0}
    for name in ("line_chart", "plotly_chart", "altair_chart", "vega_lite_chart", "bar_chart",
                 "area_chart"):
        monkeypatch.setattr(streamlit, name, lambda *a, **k: calls.__setitem__(
            "chart", calls["chart"] + 1))
    return calls


def test_download_without_details_builds_no_chart_and_reads_no_history(app, monkeypatch):
    assert app.checkbox(key="cat_show_details").value is False          # default: off
    calls = _count_charts(monkeypatch)
    calls.update(read=0, info=0)
    monkeypatch.setattr(cs, "fetch_info", lambda t: {"currency": "USD", "name": t,
                                                     "type": "Stock"})  # complete, as Yahoo
    load(app, "AAPL, MSFT, XXXNOTREAL")
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Successfully downloaded"] == "2" and metrics["Failed downloads"] == "1"
    assert metrics["Already available"] == "0" and metrics["Total execution time"].endswith(" s")
    assert calls["chart"] == 0                                          # no chart
    assert not any("Status" in d.value.columns for d in app.dataframe)  # no OHLCV table
    real_load = cs.load_cache
    monkeypatch.setattr(cs, "load_cache", lambda *a, **k: (calls.__setitem__(
        "read", calls["read"] + 1), real_load(*a, **k))[1])
    monkeypatch.setattr(cs, "fetch_info", lambda t: calls.__setitem__(
        "info", calls["info"] + 1) or {})
    load(app, "AAPL, MSFT")                                             # already in the cache
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Already available"] == "2" and metrics["Successfully downloaded"] == "0"
    assert calls["chart"] == 0 and calls["info"] == 0                   # no company info
    assert calls["read"] == 2                                           # one per instrument


def test_download_with_details_builds_charts_only_when_opened(app, monkeypatch):
    calls = _count_charts(monkeypatch)
    real_load = cs.load_cache
    reads = []
    monkeypatch.setattr(cs, "load_cache", lambda t, *a, **k: (reads.append(t),
                                                              real_load(t, *a, **k))[1])
    load(app, "AAPL, MSFT", details=True)
    reads.clear()
    app.run()                                                           # a rerun: nothing read
    det = [e for e in app.expander if e.label.startswith("Detail ")]
    assert len(det) == 2 and calls["chart"] == 0 and reads == []        # closed: not built
    assert not any("Status" in d.value.columns for d in app.dataframe)
    app.session_state["single_lastday"] = True                          # last-day table
    app.run()
    assert any("Status" in d.value.columns for d in app.dataframe)
    assert sorted(reads) == ["AAPL", "MSFT"] and calls["chart"] == 0
    app.session_state["single_lastday"] = False
    reads.clear()
    app.session_state["single_det_AAPL"] = True
    app.run()
    assert calls["chart"] >= 1 and not app.exception                    # built when opened
    assert reads == ["AAPL"]                                            # only the one opened


def test_cache_sections_only_build_open_content(app, monkeypatch):
    from unittest.mock import Mock

    from app import table_tools as tt
    from app import ui

    load(app, "AAPL, MSFT, ENI.MI")
    editor = Mock(wraps=ui.info_editor)
    filters = Mock(wraps=tt.column_filters)
    monkeypatch.setattr(ui, "info_editor", editor)
    monkeypatch.setattr(tt, "column_filters", filters)
    open_tab(app, "Cache")
    editor.assert_not_called()
    filters.assert_not_called()
    app.session_state["cache_filters_open"] = True
    app.run()
    filters.assert_called()
    editor.assert_not_called()
    app.multiselect(key="cache_f0_Currency").set_value(["EUR"]).run()
    expected = list(_cache_table(app)["Ticker"])
    assert "ENI.MI" in expected and "AAPL" not in expected
    filters.reset_mock()
    app.session_state["cache_filters_open"] = False
    app.session_state["cache_labels_open"] = True
    app.run()
    editor.assert_called()
    assert app.button(key="btn_save_info_cache")
    app.run()
    filters.assert_not_called()
    assert list(_cache_table(app)["Ticker"]) == expected
    app.session_state["cache_filters_open"] = True
    app.run()
    assert app.multiselect(key="cache_f0_Currency").value == ["EUR"]
    app.session_state["cache_filters_open"] = False
    app.run()
    app.button(key="btn_cache_reset").click().run()
    assert "AAPL" in set(_cache_table(app)["Ticker"])


def test_range_filter_keeps_filtering_while_its_section_is_closed(app):
    """A range filter (slider) set, then its section closed: the rows stay
    filtered, and reopening shows the same range without a Streamlit warning."""
    import pytest

    load(app, "AAPL, MSFT, ENI.MI")
    open_tab(app, "Cache")
    app.session_state["cache_filters_open"] = True
    app.run()
    # not the market cap: it goes when the shipped share counts are 400 days old
    rows = [s for s in app.slider if s.key and s.key.startswith("cache_f0_Last close")]
    assert rows, [s.key for s in app.slider]
    s = rows[0]
    lo, hi = s.value
    mid = lo + (hi - lo) / 2
    s.set_value((lo, mid)).run()
    shown = list(_cache_table(app)["Ticker"])
    app.session_state["cache_filters_open"] = False
    app.run(); app.run()
    assert list(_cache_table(app)["Ticker"]) == shown
    app.session_state["cache_filters_open"] = True
    app.run()
    assert not app.exception and not app.warning
    assert [x for x in app.slider if x.key == s.key][0].value[1] == pytest.approx(mid, rel=0.02)
    assert list(_cache_table(app)["Ticker"]) == shown
