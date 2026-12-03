import datetime
import io
import json
import os
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st


from types import SimpleNamespace

import optimizer_tab
import replay
import table_tools as tt

TUTORIAL_MD = """
# 📘 Portfolio Optimizer

Build portfolios from market data: download prices from Yahoo Finance (or
import CSV histories), keep them in a local cache and compute the long-only
Markowitz efficient frontier of the titles you choose. See the **README** tab
for details and formulas.

**Tabs**
- **Download ticker(s)** — one or more tickers from Yahoo Finance, typed or
  from a CSV list (summary of the wrong ones); last-day OHLCV, chart and history. *Import CSV* fallback for
  instruments not on Yahoo Finance (OHLCV or Close only, optional Adj Close / Dividends).
- **Cache** — saved histories: filter, sort, update, download, delete; the
  risk-free rates (€STR for EUR, ^IRX for USD) used as r_f for the analysis currency.
- **Markowitz optimization** — choose titles, period, currency and risk-free rate, press
  *Calculate frontier*: the long-only efficient frontier, the global minimum-variance
  portfolio and the optimal (maximum Sharpe ratio) portfolio with the capital market line;
  one target selector shows return, volatility, Sharpe ratio and weights of each point.
- **Saved portfolios** — analyses saved by earlier versions: reopen the results, export,
  replay offline, load their titles and period into the Markowitz tab.
- **README** — how the app works, the backward adjustment and the Markowitz formulas.

**Cache** (`cache/<TICKER>.parquet`): base data is OHLCV; *Adj Close* and
*Dividends* are optional (checkbox in Download ticker(s)) and kept up to date
afterwards. Euro-area tickers (.MI, .PA, .DE, ...) are requested from Yahoo from
2002. Only missing, already closed sessions are downloaded (NYSE calendar for US
tickers); if Yahoo re-adjusted the history (split/dividend) it is downloaded again.
The Markowitz optimization tab uses Adj Close (total return).
**Shipped with the app** (`seed/`): the S&P 100, DAX 40 and FTSE MIB 40
constituents (list in `indices.py`), EURUSD=X / USDEUR=X, ^IRX and €STR. When
the app starts they are copied into the cache where missing, so they are there
even after a restart that empties it; *Update* in the Cache tab brings them up
to date.
*Force refresh* (Download ticker(s) tab, off by default) downloads the whole history
again, ignoring the cache (except imported CSVs).
"""

st.set_page_config(
    page_title="Portfolio Optimizer",
    page_icon="📊",
    menu_items={"About": TUTORIAL_MD},
)

# --- Cache (logic lives in cache_store.py) ----------------------------------
from csv_import import (  # noqa: E402
    detect_csv_extras, import_history_csv, parse_ticker_list, ticker_from_filename,
)
from cache_store import (  # noqa: E402
    ASSET_TYPES, CACHE_DIR, CURRENCY_CHOICES, EURO_START, YF_SECTORS, asset_info,
    cache_overview, display_name, validate_info,
    refresh_info, set_display_name, set_user_info, ticker_currency, cached_tickers, delete_cached_ticker,
    export_csv_bytes, export_frame, get_data, has_extras, is_valid_ticker,
    data_notes, fetch_error, load_cache, normalize_tickers, save_imported, seed_cache,
)


@st.cache_resource(show_spinner=False)
def _seed_once():
    """Once per server start: the shipped S&P 100, DAX 40 and FTSE MIB 40
    histories go into the cache if missing (Streamlit Cloud empties it)."""
    return seed_cache()


if os.environ.get("OHLCV_NO_SEED") != "1":
    _seed_once()

# --- Saved analyses (analyses.py) --------------------------------------------
from analyses import (  # noqa: E402
    delete_allocation, list_allocations, load_allocation, portfolios_dir, save_allocation,
)

FAIL_REASONS = {
    "invalid": "invalid symbol (use letters, digits and . - ^ = &)",
    "not_found": "not found on Yahoo Finance — wrong or delisted ticker",
    "rate_limited": "Yahoo rate limit reached — retry in a few minutes",
    "no_data": "no data returned by Yahoo Finance",
    "pre_euro": "no data since 2002-01-01 (euro-area tickers are downloaded from 2002)",
}


def fail_reason(ticker: str) -> str:
    """Human-readable reason why `ticker` could not be downloaded."""
    kind, detail = fetch_error(ticker)
    if kind == "error":
        return f"download error: {detail}" if detail else "download error"
    return FAIL_REASONS.get(kind, kind)


def euro_tickers(tickers) -> list:
    """Euro-area tickers (among `tickers`) downloaded from Yahoo from 2002."""
    return [t for t in tickers if data_notes(t)["euro_start"]]


def euro_note_text(tickers):
    """The euro-history note for `tickers`, or None if none is euro-area."""
    euro = euro_tickers(tickers)
    if not euro:
        return None
    return (f"🇪🇺 Euro-area history for **{', '.join(euro)}**: downloaded from "
            f"{EURO_START.date()} (euro cash). Earlier Yahoo data mixes old-currency "
            "dividends (e.g. lire) with euro prices, which corrupts Adj Close, so it "
            "is not requested.")


def show_euro_note(tickers, compact: bool = False):
    """Show the pre-euro note (st.info, or a caption when `compact`)."""
    msg = euro_note_text(tickers)
    if msg:
        (st.caption if compact else st.info)(msg)


def render_download_summary(loaded: list, failed: list, extended: bool, key: str,
                            imported: bool = False):
    """Summary of a multi-ticker download (or of a multi-file CSV import).
    loaded: [(ticker, df, source)], failed: [(ticker or file, reason)]."""
    st.write("#### Import summary" if imported else "#### Download summary")
    c_ok, c_ko = st.columns(2)
    with c_ok:
        st.success(f"✅ Imported: {len(loaded)}" if imported
                   else f"✅ Downloaded / in cache: {len(loaded)}")
        if loaded:
            st.write(", ".join(t for t, _, _ in loaded))
    with c_ko:
        if failed:
            st.error(f"❌ Not imported: {len(failed)}" if imported
                     else f"❌ Not downloaded: {len(failed)}")
            for t, why in failed:
                st.write(f"- **{t}** — {why}")
        else:
            st.info("No failed tickers 🎉")
    show_euro_note([t for t, _, _ in loaded])
    if not loaded:
        return
    rows = []
    for t, df, src in loaded:
        last = df.iloc[-1]
        row = {"Ticker": t, "From": df.index[0].strftime("%Y-%m-%d"),
               "Date": df.index[-1].strftime("%Y-%m-%d"),
               "Open": last["Open"], "High": last["High"], "Low": last["Low"],
               "Close": last["Close"]}
        if extended:
            row["Adj Close"] = last["Adj Close"] if "Adj Close" in df else None
        row["Volume"] = int(last["Volume"]) if pd.notna(last["Volume"]) else 0
        row["Status"] = LABELS.get(src, src)
        rows.append(row)
    st.write("#### Last trading day")
    show_df(
        pd.DataFrame(rows).set_index("Ticker"), use_container_width=True,
        column_config={c: st.column_config.NumberColumn(format="%.2f")
                       for c in ("Open", "High", "Low", "Close", "Adj Close")},
    )
    for t, df, src in loaded:
        with st.expander(f"Detail {t}"):
            show_ticker(t, df, src, extended=extended, key=key)


LABELS = {
    "cache": "📁 From cache (memory)",
    "imported": "📥 Imported from CSV (not on Yahoo Finance)",
    "updated": "🔄 Cache updated with new data",
    "downloaded": "⬇️ Downloaded from scratch",
    "redownloaded": "♻️ Re-downloaded in full: Yahoo re-adjusted the history "
                    "(split or dividend)",
    "extended": "➕ Re-downloaded to add Adj Close & Dividends",
}


def parse_tickers_csv(uploaded_file) -> tuple:
    """Ticker-list file -> (valid tickers, invalid entries). Never raises."""
    return parse_ticker_list(uploaded_file.getvalue())


def fmt_volume(v) -> str:
    """Volume for display (missing -> 0)."""
    return f"{int(v):,}" if pd.notna(v) else "0"


def _reset_portfolio_state():
    """Drop computed portfolio data so it is not built on deleted tickers."""
    for k in [k for k in st.session_state if k.startswith("pf_")]:
        del st.session_state[k]


CACHE_SORT_FIELDS = ["Ticker", "Name", "Type", "Sector", "Currency", "Source", "From", "To",
                     "Rows", "Last close", "Last checked"]
CACHE_QUICK = {"stale": "Stale", "no_adj": "No Adj Close", "errors": "With errors",
               "imported": "Imported"}
CACHE_SORT_DEFAULT = ["Ticker ↑"]
CACHE_FILTER_COLUMNS = ["Ticker", "Name", "Type", "Sector", "Currency", "Source", "From",
                        "To", "Rows", "Last close", "Adj Close", "Dividends", "Stale",
                        "Last checked"]


def parse_sort_keys(keys) -> list:
    return tt.parse_sort(keys, CACHE_SORT_FIELDS)


def ticker_list_csv(tickers) -> bytes:
    """CSV with a single column: 'Ticker' on row 1, then one ticker per row."""
    return ("\n".join(["Ticker"] + [str(t) for t in tickers]) + "\n").encode("utf-8")


def _reset_cache_filters():
    """Callback: search, quick filters, column filters and sort back to defaults."""
    st.session_state["cache_search"] = ""
    st.session_state["cache_quick"] = []
    st.session_state["cache_sort"] = list(CACHE_SORT_DEFAULT)
    tt.reset_filters("cache")


def cache_base_mask(overview: pd.DataFrame) -> pd.Series:
    """Search box and quick filters ('Show only')."""
    ss = st.session_state
    m = pd.Series(True, index=overview.index)
    q = (ss.get("cache_search") or "").strip().upper()
    if q:
        m &= (overview["Ticker"].str.upper().str.contains(q, regex=False)
              | overview["Name"].fillna("").str.upper().str.contains(q, regex=False))
    quick = ss.get("cache_quick") or []
    if "stale" in quick:
        m &= overview["Stale"].astype(bool)
    if "no_adj" in quick:
        m &= ~overview["Adj Close"].astype(bool)
    if "errors" in quick:
        m &= overview["Error"] != ""
    if "imported" in quick:
        m &= overview["Source"].str.contains("import", case=False, na=False)
    return m


def _cache_export_payload(selected: list, extended: bool, fmt: str):
    """(bytes, file name, mime, button label) for the Cache-tab download."""
    if len(selected) == 1:
        tk = selected[0]
        return export_csv_bytes(tk, extended), f"{tk}.csv", "text/csv", f"⬇️ {tk}.csv"
    if fmt.startswith("ZIP"):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for tk in selected:
                zf.writestr(f"{tk}.csv", export_csv_bytes(tk, extended))
        return (buf.getvalue(), "cache_tickers.zip", "application/zip",
                f"⬇️ ZIP ({len(selected)} files)")
    price_col = "Adj Close" if extended else "Close"
    prices = {}
    for tk in selected:
        f = export_frame(tk, True)
        prices[tk] = f[price_col] if price_col in f else f["Close"]
    prices = pd.DataFrame(prices).sort_index()
    prices.index.name = "Date"
    return (prices.to_csv(date_format="%Y-%m-%d").encode("utf-8"),
            f"cache_{price_col.lower().replace(' ', '_')}_prices.csv", "text/csv",
            f"⬇️ CSV ({len(selected)} tickers)")


def _update_cached(selected: list, imported: set, full: bool, add_ext: bool) -> str:
    """Refresh the selected tickers from Yahoo; returns a summary message."""
    done, skipped, failed = [], [], []
    bar = st.progress(0.0, text="Updating...")
    for n, tk in enumerate(selected, start=1):
        if tk in imported:
            skipped.append(tk)
        else:
            try:
                _df, src = get_data(tk, force=full, extras=add_ext)
                refresh_info(tk)                 # name, type, currency, sector from Yahoo
                if _df is None:
                    failed.append(tk)
                else:
                    done.append(f"{tk} ({src})")
            except Exception as e:
                failed.append(f"{tk}: {e}")
        bar.progress(n / len(selected), text=f"Updating... {tk}")
    msg = []
    if done:
        msg.append("Updated: " + ", ".join(done))
    if skipped:
        msg.append("Skipped (CSV import, not on Yahoo): " + ", ".join(skipped))
    if failed:
        msg.append("Failed: " + ", ".join(failed))
    return " · ".join(msg) or "Nothing to update."


@st.dialog("Confirm deletion")
def confirm_delete_dialog(tickers: list):
    n = len(tickers)
    st.write(
        f"Delete **{n}** ticker{'s' if n != 1 else ''} from the cache? "
        "Yahoo tickers can be downloaded again; **CSV-imported histories are lost** "
        "unless you still have the file."
    )
    st.code(", ".join(tickers), language=None)
    c1, c2 = st.columns(2)
    if c1.button("🗑️ Delete", type="primary", use_container_width=True):
        for tk in tickers:
            delete_cached_ticker(tk)
        _reset_portfolio_state()
        st.session_state["cache_msg"] = f"Deleted {n} ticker(s): {', '.join(tickers)}"
        st.session_state.pop("cache_table", None)
        tt.reset_filters("cache")
        st.rerun()
    if c2.button("Cancel", use_container_width=True):
        st.rerun()


def autofit_columns(df: pd.DataFrame, config: dict | None = None, index: bool = True) -> dict:
    """column_config with each column as wide as its longest value or header
    (so nothing is cut), keeping the formats already in `config`. The index is
    configured under Streamlit's "_index" key."""
    config = dict(config or {})
    cols = (["_index"] if index else []) + list(df.columns)
    for c in cols:
        if c == "_index":
            values, header = df.index, (df.index.name or "")
        else:
            values, header = df[c], c
            if isinstance(values, pd.DataFrame):          # duplicated column names
                values = values.iloc[:, 0]
        if pd.api.types.is_bool_dtype(values):
            n = 3
        elif pd.api.types.is_datetime64_any_dtype(values):
            has_time = len(values) and any(getattr(v, "hour", 0) or getattr(v, "minute", 0)
                                           for v in list(values)[:50])
            n = 19 if has_time else 10
        elif pd.api.types.is_float_dtype(values):
            vals = pd.Series(values).dropna()
            n = max([len(f"{v:,.2f}") for v in vals] or [4])
        else:
            n = max([len(str(v)) for v in values if v is not None and v == v] or [0])
        px = int(min(max(n, len(str(header))) * 8 + 32, 420))
        base = config.get(c)
        if base is None:
            config[c] = st.column_config.Column(width=px)
        elif isinstance(base, dict) or hasattr(base, "__setitem__"):
            base = dict(base); base["width"] = px; config[c] = base
    return config


def _autofit_kwargs(data, kw: dict) -> dict:
    """Add column autofit to the keyword arguments of a table call."""
    from pandas.io.formats.style import Styler
    df = data.data if isinstance(data, Styler) else data
    if isinstance(df, pd.Series):
        df = df.to_frame()
    if isinstance(df, pd.DataFrame):
        kw["column_config"] = autofit_columns(df, kw.get("column_config"),
                                              index=not kw.get("hide_index", False))
    return kw


def show_df(data, **kw):
    """st.dataframe with every column autofitted to its content."""
    return st.dataframe(data, **_autofit_kwargs(data, kw))


def edit_df(data, **kw):
    """st.data_editor with every column autofitted to its content."""
    return st.data_editor(data, **_autofit_kwargs(data, kw))


def info_editor(tickers: list, key: str):
    """Editable Name / Type / Currency / Sector for `tickers` (user values over
    Yahoo's, kept by updates). Values are checked against Yahoo Finance before
    being saved: types and sectors from Yahoo's lists, currencies Yahoo quotes."""
    if not tickers:
        return
    rows = []
    for t in tickers:
        eff, auto = asset_info(t), asset_info(t, auto_only=True)
        rows.append({"Ticker": t, "Name": eff["name"] or "", "Type": eff["type"],
                     "Currency": eff["currency"], "Sector": eff["sector"],
                     "Yahoo Finance says": " · ".join(
                         x for x in (auto["type"], auto["currency"], auto["sector"]) if x)
                     or "—"})
    # Ticker is a plain, locked column (an editor's index can be edited)
    src = pd.DataFrame(rows)
    autosave = st.checkbox(
        "Save automatically", value=False, key=f"info_autosave_{key}",
        help="On: every change is checked against Yahoo Finance and saved as soon as you "
             "leave the cell. Off: changes are saved only with 💾 Save changes.")
    edited = edit_df(
        src, use_container_width=True, key=f"info_editor_{key}", hide_index=True,
        num_rows="fixed", disabled=["Ticker", "Yahoo Finance says"],
        column_config=autofit_columns(src, index=False, config={
            "Ticker": st.column_config.TextColumn("Ticker", disabled=True),
            "Name": st.column_config.TextColumn("Name"),
            "Type": st.column_config.SelectboxColumn("Type", options=ASSET_TYPES),
            "Currency": st.column_config.SelectboxColumn(
                "Currency", options=CURRENCY_CHOICES,
                help="Currencies quoted by Yahoo Finance (GBp = pence)."),
            "Sector": st.column_config.SelectboxColumn(
                "Sector", options=YF_SECTORS, help="Yahoo Finance sectors (stocks)."),
        }))
    edit_cols = ["Name", "Type", "Currency", "Sector"]
    changed = not edited[edit_cols].fillna("").astype(str).equals(
        src[edit_cols].fillna("").astype(str))
    clicked = False if autosave else st.button("💾 Save changes", key=f"btn_save_info_{key}")
    if clicked or (autosave and changed):
        saved, notes, errors = [], [], []
        for i, row in edited.iterrows():
            tk = src.at[i, "Ticker"]          # from the original table, never the edited one
            eff, auto = asset_info(tk), asset_info(tk, auto_only=True)
            upd = {}
            for f, col in (("name", "Name"), ("type", "Type"),
                           ("currency", "Currency"), ("sector", "Sector")):
                new = row[col] if isinstance(row[col], str) else ""
                new = new.strip()
                if new == (eff[f] or ""):
                    continue                           # unchanged
                ok, msg = validate_info(tk, f, new)
                if not ok:
                    errors.append(f"{tk}: {msg}")
                    continue
                if msg:
                    notes.append(msg)
                # cleared or equal to Yahoo's value -> drop the override
                upd[f] = "" if (not new or new == (auto[f] or "")) else new
            if upd:
                set_user_info(tk, **upd)
                saved.append(tk)
        st.session_state[f"info_msgs_{key}"] = (saved, notes, errors)
        st.session_state.pop(f"info_editor_{key}", None)
        st.rerun()
    saved, notes, errors = st.session_state.pop(f"info_msgs_{key}", ([], [], []))
    if saved:
        st.success("Saved: " + ", ".join(saved) + ". Kept when the tickers are updated.")
    for n in notes:
        st.warning("Different from Yahoo Finance — " + n)
    for e in errors:
        st.error("Not saved — " + e)


def show_ticker(ticker: str, df: pd.DataFrame, source: str,
                extended: bool = False, key: str = ""):
    """Show last-day OHLCV + full history for a single ticker.
    `extended`: also show Adj Close (2-line chart) and Dividends, if cached."""
    st.caption(LABELS.get(source, source))
    show_ext = extended and has_extras(df)
    if extended and not show_ext:
        st.info("Adj Close & Dividends are not in the cache for this ticker"
                + (" (the imported file does not have them)."
                   if source == "imported" else ": press **Load** to download them."))
    last_row = df.iloc[-1]
    last_date = df.index[-1]
    st.subheader(f"{ticker} — last trading day: {last_date.strftime('%Y-%m-%d')}")
    _ai = asset_info(ticker)
    _desc = [x for x in (_ai["name"], _ai["type"], _ai["sector"], _ai["industry"],
                         _ai["currency"]) if x]
    if _desc:
        st.caption(" · ".join(_desc))
    show_euro_note([ticker])

    c1, c2, c3 = st.columns(3)
    c1.metric("Open", f"{last_row['Open']:.2f}")
    c2.metric("High", f"{last_row['High']:.2f}")
    c3.metric("Low", f"{last_row['Low']:.2f}")
    c4, c5, c6 = st.columns(3)
    c4.metric("Close", f"{last_row['Close']:.2f}")
    c5.metric("Volume", fmt_volume(last_row["Volume"]))
    if show_ext:
        c6.metric("Adj Close", f"{last_row['Adj Close']:.2f}",
                  help="Close adjusted for splits and dividends (total return).")
        last_year = df.loc[df.index > last_date - pd.DateOffset(years=1), "Dividends"]
        st.caption(
            f"Dividends in the last 12 months: **{last_year.sum():.2f}** "
            f"({int((last_year > 0).sum())} payments) · "
            f"total payments in history: {int((df['Dividends'] > 0).sum())}"
        )
        ign = data_notes(ticker)["ignored_dividends"]
        if ign:
            with st.expander(f"⚠️ {len(ign)} Yahoo dividends ignored — Adj Close recomputed"):
                st.write("These dividends are worth half the share price or more, "
                         "so they are treated as data errors (they would make Adj "
                         "Close negative).")
                show_df(pd.DataFrame(ign).rename(columns={
                    "date": "Date", "dividend": "Yahoo dividend",
                    "close_before": "Close before"}).set_index("Date"),
                    use_container_width=True)

    cols = ["Open", "High", "Low", "Close", "Volume"]
    if show_ext:
        cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends"]
    st.write(f"### Full history ({len(df)} rows)")
    if show_ext:
        st.line_chart(df[["Close", "Adj Close"]], color=["#4c78a8", "#f58518"])
    else:
        st.line_chart(df["Close"])
    st.caption("The cache stores completed sessions only: today's bar appears "
               "after the market closes.")
    table = df[cols].sort_index(ascending=False)
    show_df(table, use_container_width=True)
    st.download_button(
        f"⬇️ Download {ticker}.csv" + (" (OHLCV + Adj Close + Dividends)" if show_ext
                                       else " (OHLCV)"),
        data=df[cols].to_csv(date_format="%Y-%m-%d").encode("utf-8"),
        file_name=f"{ticker}.csv", mime="text/csv", key=f"dl_{key}_{ticker}",
    )


# --- UI ---------------------------------------------------------------------
# hide Streamlit's "200MB per file • CSV" hint under every file uploader (the
# Upload button and drag-and-drop still work)
st.markdown("<style>[data-testid='stFileUploaderDropzoneInstructions']"
            "{display:none}</style>", unsafe_allow_html=True)
st.title("📊 Portfolio Optimizer")
st.write(
    "Build and test investment portfolios from market data. Download prices from Yahoo "
    "Finance (or import your own CSV histories): they are kept in a local cache and "
    "updated only when a new trading day is available. Then compute the **Markowitz "
    "efficient frontier** of the titles you choose: the least risky portfolio, how much "
    "more risk a higher estimated return requires, and the optimal (maximum Sharpe ratio) "
    "portfolio for the risk-free rate."
)


TAB_LABELS = ["🔎 Download ticker(s)", "🗂️ Cache", f"📊 {optimizer_tab.TAB_TITLE}",
              "💼 Saved portfolios", "📖 README"]
_goto = st.session_state.pop("_goto_tab", None)          # e.g. after "Load" in Saved portfolios
if _goto in TAB_LABELS:
    st.session_state["main_tab"] = _goto
tab_single, tab_cache, tab_portfolio, tab_saved, tab_readme = st.tabs(
    TAB_LABELS, key="main_tab", on_change="rerun")

# --- Tab: single ticker ---
with tab_single:
    # Left: tickers typed · right: a CSV list of tickers; options and Load below
    with st.container(border=True):
        c_txt, c_csv = st.columns(2, gap="medium")
        ticker_text = c_txt.text_area(
            "Ticker(s)", value="", key="multi_text", height=128,
            placeholder="AAPL, MSFT, ENI.MI\nRACE.MI ISP.MI\n...",
            help="Separate tickers with commas, spaces or new lines. Each one is "
                 "downloaded from Yahoo Finance (or taken from the cache).",
        )
        list_file = c_csv.file_uploader(
            "…and/or upload a CSV list (one ticker per row)", type=["csv"],
            key="multi_file",
            help="First column = tickers (a header such as Ticker / Symbol is "
                 "skipped). Merged with the tickers typed on the left, duplicates removed.")
        if list_file is not None:
            file_tickers, file_invalid = parse_tickers_csv(list_file)
            c_csv.caption(f"From the file: **{len(file_tickers)}** tickers"
                          + (f" ({', '.join(file_tickers[:15])}"
                             + (", …" if len(file_tickers) > 15 else "") + ")"
                             if file_tickers else "")
                          + (f" · {len(file_invalid)} not valid" if file_invalid else ""))
            # the file's tickers are simply appended to the typed text
            ticker_text = "\n".join([ticker_text] + file_tickers + file_invalid)
        ck1, ck2, ck3 = st.columns([1.3, 1.1, 0.6], vertical_alignment="center")
        want_ext = ck1.checkbox(
            "Also download Adj Close & Dividends", value=True, key="single_ext",
            help="Base data are OHLCV. With this ticked, Adj Close (adjusted for "
                 "splits and dividends) and the Dividends paid are downloaded too, "
                 "and kept in the cache and updated from then on.",
        )
        force = ck2.checkbox(
            "Force refresh (ignore cache)", value=False, key="single_force",
            help="Off (default): the cache is used and only missing days are downloaded. "
                 "On: the whole history of these tickers is downloaded again (imported "
                 "CSVs excepted).")
        load_clicked = ck3.button("Load", key="btn_single", type="primary",
                                  use_container_width=True)
    if load_clicked and ticker_text.strip():
        tickers_in, invalid = normalize_tickers(ticker_text)
        results = []                                      # (ticker, source)
        failed = [(t, FAIL_REASONS["invalid"]) for t in invalid]   # (ticker, why)
        bar = st.progress(0.0) if len(tickers_in) > 1 else None
        for n, ticker in enumerate(tickers_in, start=1):
            with st.spinner(f"Fetching data for {ticker}..."):
                try:
                    df, source = get_data(ticker, force=force, extras=want_ext)
                except Exception as e:
                    failed.append((ticker, f"download error: {e}"))
                    df = None
                    source = None
            if df is not None:
                results.append((ticker, source))
            elif source is not None:
                failed.append((ticker, fail_reason(ticker)))
            if bar is not None:
                bar.progress(n / len(tickers_in), text=f"{n}/{len(tickers_in)} {ticker}")
        if bar is not None:
            bar.empty()
        # kept across reruns, so ticking boxes or downloading keeps the view
        st.session_state["single_results"] = results
        st.session_state["single_failed"] = failed

    _results = [(t, s_) for t, s_ in st.session_state.get("single_results", [])]
    _failed = st.session_state.get("single_failed", [])
    _loaded = []                              # (ticker, df, source) still cached
    for ticker, source in _results:
        df, _meta = load_cache(ticker)
        if df is not None:                    # may have been deleted meanwhile
            _loaded.append((ticker, df, "imported" if _meta.get("imported") else source))

    if len(_loaded) + len(_failed) > 1:
        render_download_summary(_loaded, _failed, want_ext, key="single")
    else:
        for t, why in _failed:
            st.error(f"**{t}**: {why}")
        for t, df, src in _loaded:
            show_ticker(t, df, src, extended=want_ext, key="single")
    if _loaded:
        with st.expander("✏️ Set name, type, currency or sector by hand (optional)"):
            st.caption("By default they come from Yahoo Finance. Values you set here are "
                       "checked against Yahoo Finance, override Yahoo's and are never "
                       "overwritten by updates (also editable later in the Cache tab).")
            info_editor([t for t, _, _ in _loaded], "dl")

    # Fallback: import histories from CSV for instruments not on Yahoo Finance
    with st.expander("📥 Instrument not on Yahoo Finance? Import CSV histories"):
        st.caption(
            "Upload one or more CSV histories: a date column plus OHLCV columns or "
            "a single price column (treated as Close), optionally with Adj Close "
            "and/or Dividends. Each file is stored in the cache under the ticker "
            "you choose below and becomes usable everywhere, like a downloaded "
            "ticker. See the README for the accepted column names."
        )
        imp_files = st.file_uploader("History CSV file(s)", type=["csv"],
                                     accept_multiple_files=True, key="imp_files")
        if imp_files:
            # One row per file: ticker (from the file name) + optional columns
            # (pre-ticked when found in the header). Editable before importing.
            rows = []
            for fobj in imp_files:
                has_a, has_d = detect_csv_extras(fobj.getvalue())
                rows.append({"File": fobj.name, "Ticker": ticker_from_filename(fobj.name),
                             "Adj Close": has_a, "Dividends": has_d})
            plan = edit_df(
                pd.DataFrame(rows), hide_index=True, use_container_width=True,
                disabled=["File"],
                key="imp_plan_" + "_".join(f.file_id for f in imp_files),
                column_config={
                    "Ticker": st.column_config.TextColumn(
                        help="Name to save it as (letters, digits and . - ^ = &). "
                             "An existing ticker with the same name is replaced."),
                    "Adj Close": st.column_config.CheckboxColumn(
                        help="The file has an Adj Close column (Adj Close / Adj Price)"),
                    "Dividends": st.column_config.CheckboxColumn(
                        help="The file has a Dividends column"),
                },
            )
            st.caption("Ticked = the file has that column (pre-ticked when found in "
                       "the header); unticked = the column, if any, is ignored.")
            if st.button(f"Import {len(imp_files)} file(s) into cache", key="btn_import",
                         type="primary"):
                loaded, failed = [], []
                by_name = {f.name: f for f in imp_files}
                seen = set()
                for _, row in plan.iterrows():
                    tk = str(row["Ticker"] or "").strip().upper()
                    fname = row["File"]
                    if not tk or not is_valid_ticker(tk):
                        failed.append((fname, f"invalid ticker name '{tk}' (use letters, "
                                              "digits and . - ^ = &)"))
                        continue
                    if tk in seen:
                        failed.append((fname, f"ticker '{tk}' used twice in this import"))
                        continue
                    seen.add(tk)
                    try:
                        fobj = by_name[fname]
                        fobj.seek(0)
                        hist = import_history_csv(fobj, has_adj=bool(row["Adj Close"]),
                                                  has_div=bool(row["Dividends"]))
                        if hist.empty:
                            failed.append((fname, "no valid rows found"))
                            continue
                        save_imported(tk, hist)
                        loaded.append(tk)
                    except ValueError as e:
                        failed.append((fname, str(e)))
                    except Exception as e:
                        failed.append((fname, f"unexpected error: {e}"))
                # kept across reruns, like the Yahoo download summary
                st.session_state["imp_results"] = loaded
                st.session_state["imp_failed"] = failed

        imp_loaded = [(t, df, "imported") for t in st.session_state.get("imp_results", [])
                      for df in [load_cache(t)[0]] if df is not None]
        imp_failed = st.session_state.get("imp_failed", [])
        if len(imp_loaded) + len(imp_failed) > 1:
            render_download_summary(imp_loaded, imp_failed, want_ext, key="imp",
                                    imported=True)
        else:
            for fname, why in imp_failed:
                st.error(f"**{fname}**: {why}")
            for t, df, src in imp_loaded:
                st.success(f"Imported '{t}' — {len(df)} rows, "
                           f"{df.index.min().date()} → {df.index.max().date()}.")
                show_ticker(t, df, src, extended=want_ext, key="imp")
        if imp_loaded:
            st.write("**Name, type, currency and sector of the imported files**")
            st.caption("Not on Yahoo Finance, so set them here (the currency is needed for "
                       "the currency conversion in the Markowitz tab).")
            info_editor([t for t, _, _ in imp_loaded], "imp")

# --- Tab: Markowitz optimization (optimizer_tab.py) ---
with tab_portfolio:
    optimizer_tab.render(SimpleNamespace(show_df=show_df, edit_df=edit_df,
                                         fail_reason=fail_reason,
                                         show_euro_note=show_euro_note, force=False))

# --- Tab: cache ---
with tab_cache:
    st.write("### Histories saved in cache")
    # result of the last update / delete: shown below the actions box
    cache_msg = st.session_state.pop("cache_msg", None)
    overview = cache_overview()
    if cache_msg and overview.empty:          # e.g. cache just cleared: no actions box
        st.success(cache_msg)
    if overview.empty:
        st.info("No history saved in cache yet.")
    else:
        st.write(f"There are **{len(overview)}** histories in `{CACHE_DIR}`.")

        # --- Search, sort levels and Excel-style filters, applied at once ----------
        with st.container(border=True):
            t1, t2 = st.columns([4, 1], vertical_alignment="bottom")
            t1.text_input("Search", key="cache_search", label_visibility="collapsed",
                          placeholder="🔍 Search ticker or name…")
            t2.button("↺ Reset", key="btn_cache_reset", on_click=_reset_cache_filters,
                      use_container_width=True, help="Clear search, filters and sort.")
            levels = tt.sort_widget("cache", CACHE_SORT_FIELDS, CACHE_SORT_DEFAULT)
            counts = {"stale": int(overview["Stale"].sum()),
                      "no_adj": int((~overview["Adj Close"].astype(bool)).sum()),
                      "errors": int((overview["Error"] != "").sum()),
                      "imported": int(overview["Source"].str.contains(
                          "import", case=False, na=False).sum())}
            st.pills("Show only", list(CACHE_QUICK), key="cache_quick", selection_mode="multi",
                     format_func=lambda k: f"{CACHE_QUICK[k]} · {counts[k]}",
                     help="Stale: not up to date with the last completed session of its "
                          "exchange (updated with 🔄 Update).")
            n_cf = tt.n_active("cache")
            with st.expander("🔽 Filter by column (as in Excel)"
                             + (f" — {n_cf} active" if n_cf else ""), expanded=bool(n_cf)):
                st.caption("One filter per column, combined (AND): choose values for text "
                           "columns (any of them), a range for numbers and dates, Yes / No "
                           "for the ticks. Empty = no filter.")
                filt_cols = CACHE_FILTER_COLUMNS + (
                    ["Error"] if (overview["Error"] != "").any() else [])
                by_col, col_active = tt.column_filters(overview, "cache", filt_cols)
        view = overview[cache_base_mask(overview) & overview.index.isin(by_col.index)]
        view = tt.apply_sort(view, levels)
        if not (view["Error"] != "").any():
            view = view.drop(columns="Error")

        active = []
        if (st.session_state.get("cache_search") or "").strip():
            active.append(f"“{st.session_state['cache_search'].strip()}”")
        active += [CACHE_QUICK[k] for k in st.session_state.get("cache_quick") or []]
        active += col_active
        cap_col, list_col = st.columns([3, 1], vertical_alignment="center")
        cap_col.caption(
            f"Showing **{len(view)}** of {len(overview)}"
            + (" · filters: " + ", ".join(active) if active else "")
            + " · sorted by " + ", then ".join(f"{c} {'↑' if a else '↓'}"
                                                for c, a in levels)
            + ". Tick the boxes on the left to select rows."
        )
        # the tickers shown, one per row under a "Ticker" header: the same format the
        # Download ticker(s) tab accepts as a CSV list
        list_col.download_button(
            f"⬇️ Ticker list ({len(view)})", data=ticker_list_csv(view["Ticker"]),
            file_name="cache_tickers.csv", mime="text/csv", key="dl_ticker_list",
            use_container_width=True, disabled=view.empty,
            help="CSV with one column: 'Ticker' on the first row, then one ticker per "
                 "row — the tickers shown (search and filters applied), in this order. "
                 "It can be uploaded again in Download ticker(s).")
        event = show_df(
            view, hide_index=True, use_container_width=True,
            on_select="rerun", selection_mode="multi-row", key="cache_table",
            column_config=autofit_columns(view, index=False, config={
                "From": st.column_config.DateColumn(format="YYYY-MM-DD"),
                "To": st.column_config.DateColumn(format="YYYY-MM-DD"),
                "Last checked": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm"),
                "Adj Close": st.column_config.CheckboxColumn(
                    help="Adj Close (split + dividend adjusted) stored for this ticker"),
                "Dividends": st.column_config.CheckboxColumn(
                    help="Dividend history stored for this ticker"),
                "Stale": st.column_config.CheckboxColumn(
                    help="Not up to date with the last completed session, or a "
                         "euro-area history saved by an older version with pre-2002 "
                         "data (it is re-downloaded from 2002 on Update)"),
                "Last close": st.column_config.NumberColumn(format="%.2f"),
                "Rows": st.column_config.NumberColumn(format="%d"),
            }),
        )
        selected_rows = event.selection.rows if event is not None else []
        selected = [view.loc[i, "Ticker"] for i in selected_rows if i < len(view)]

        with st.expander("✏️ Edit name, type, currency and sector"):
            st.caption("Your values override Yahoo's and are **never overwritten by "
                       "updates**. Clear a cell to go back to Yahoo's value. Tick *Save "
                       "automatically* to save each change at once. Types, "
                       "currencies and sectors are checked against Yahoo Finance. Only "
                       "labels: the ticker never changes, so the history keeps updating. "
                       "The rows follow the filters above.")
            info_editor(list(view["Ticker"]), "cache")
        show_euro_note(list(view["Ticker"]), compact=True)

        # --- Actions on the selected rows ------------------------------------
        n_sel = len(selected)
        has_sel = n_sel > 0
        with st.container(border=True):
            if has_sel:
                st.markdown(f"**Selected ({n_sel}):** " + ", ".join(selected))
            else:
                st.markdown("**No ticker selected** — tick the rows in the table "
                            "to update, download or delete them.")

            # Row 1: options of each action; row 2: the buttons, aligned
            o_upd, o_dl, o_del = st.columns(3, gap="medium")
            with o_upd:
                st.markdown("**🔄 Update from Yahoo**")
                full = st.checkbox(
                    "Full re-download", key="cache_upd_full", disabled=not has_sel,
                    help="Ignore the cached history and download it again.")
                add_ext = st.checkbox(
                    "Add Adj Close & Dividends", value=True, key="cache_upd_ext",
                    disabled=not has_sel,
                    help="Also download Adj Close and Dividends for the selected "
                         "tickers that do not have them yet.")
            with o_dl:
                st.markdown("**⬇️ Download CSV**")
                extended = st.checkbox(
                    "Include Adj Close & Dividends", value=True, key="cache_dl_ext",
                    disabled=not has_sel,
                    help="Off: plain OHLCV. On: also Adj Close and Dividends, "
                         "for the tickers that have them in the cache.")
                price_col = "Adj Close" if extended else "Close"
                fmt = st.radio(
                    "Format (2+ tickers)",
                    ["ZIP (one CSV each)", f"Single CSV ({price_col})"],
                    key="cache_dl_fmt", disabled=n_sel < 2,
                    help="ZIP: full history of each ticker in its own file. "
                         "Single CSV: one price column per ticker, side by side.")
            with o_del:
                st.markdown("**🗑️ Delete**")
                st.caption("Removes the selected histories from the cache. Yahoo "
                           "tickers can be downloaded again; CSV imports are lost.")

            b_upd, b_dl, b_del = st.columns(3, gap="medium")
            upd_clicked = b_upd.button(
                f"🔄 Update ({n_sel})", disabled=not has_sel,
                use_container_width=True, key="btn_cache_update")
            if has_sel:
                data, fname, mime, label = _cache_export_payload(selected, extended, fmt)
            else:
                data, fname, mime, label = b"", "cache.csv", "text/csv", "⬇️ Download"
            b_dl.download_button(
                label, data=data, file_name=fname, mime=mime, disabled=not has_sel,
                use_container_width=True, key="btn_cache_dl")
            if b_del.button(f"🗑️ Delete ({n_sel})", disabled=not has_sel,
                            use_container_width=True, key="btn_cache_del_sel"):
                confirm_delete_dialog(selected)

            no_ext = [tk for tk in selected
                      if not overview.set_index("Ticker").at[tk, "Adj Close"]]
            if extended and no_ext:
                st.caption("ℹ️ Without Adj Close & Dividends in the cache (exported as "
                           "OHLCV" + (", Close in the single CSV" if n_sel > 1 else "")
                           + "): " + ", ".join(no_ext))

            if has_sel:
                show_euro_note(selected, compact=True)

            if upd_clicked:
                imported = set(overview.loc[overview["Source"] == "CSV import", "Ticker"])
                _msg = _update_cached(selected, imported, full, add_ext)
                _note = euro_note_text(selected)
                st.session_state["cache_msg"] = _msg + (f"  \n{_note}" if _note else "")
                st.rerun()
        if cache_msg:
            st.success(cache_msg)

        # --- Whole cache (kept apart from the per-selection actions) ----------
        _, c_clear = st.columns([3, 1])
        if c_clear.button("🧨 Clear entire cache", use_container_width=True,
                          key="btn_cache_clear",
                          help="Delete every history in the cache (asks for confirmation)."):
            confirm_delete_dialog(list(overview["Ticker"]))

    # --- Risk-free rates (one per analysis currency) ---------------------------
    import rates
    st.write("### Risk-free rates")
    st.caption("The Markowitz tab uses as r_f the rate of the **analysis currency**: €STR "
               "(ECB) for EUR, the 13-week US Treasury bill ^IRX (Yahoo Finance) for USD — "
               "its latest value up to the end date, converted to an annual effective rate "
               "and then to the scale of μ. Other currencies: manual rate.")
    show_df(rates.overview(), hide_index=True, use_container_width=True,
            column_config={c: st.column_config.NumberColumn(c, format="%.3f")
                           for c in ("Latest quote (% p.a.)", "Effective (% p.a.)",
                                     "r_f (% p.a., scale of μ)")})
    if st.button("🔄 Update rates", key="btn_update_rates",
                 help="Download the latest €STR from the ECB and ^IRX from Yahoo Finance."):
        _, how = rates.load_estr(force=True)
        try:
            get_data("^IRX", extras=True)
            irx = "^IRX updated"
        except Exception as e:                                       # noqa: BLE001
            irx = f"^IRX not updated ({e})"
        st.session_state["rates_msg"] = f"€STR {how}; {irx}."
        st.rerun()
    if (rates_msg := st.session_state.pop("rates_msg", None)):
        st.success(rates_msg)

# --- Tab: saved portfolios ---
with tab_saved:
    st.write("### Saved analyses")
    saved_pf = list_allocations()
    if not saved_pf:
        st.info("No saved analyses. Analyses saved by earlier versions of the "
                f"{optimizer_tab.TAB_TITLE} tab are listed here; the current tab computes the "
                "frontier without saving it.")
    else:
        st.write(f"**{len(saved_pf)}** saved in `{portfolios_dir()}`.")
        for stem in saved_pf:
            data = load_allocation(stem)
            title = data.get("name", stem)
            with st.expander(f"💼 {title} — saved {data.get('saved_at', '-')}"):
                st.markdown(f"**Portfolio:** {data.get('objective', '-')}")
                m = st.columns(3)

                def _num(key, fmt):          # files from older versions may lack a field
                    v = data.get(key)
                    return fmt.format(v) if isinstance(v, (int, float)) else "-"
                m[0].metric("Expected return", _num("expected_return", "{:.2%}"))
                m[1].metric("Volatility", _num("volatility", "{:.2%}"))
                m[2].metric("Sharpe", _num("sharpe", "{:.2f}"))
                per = data.get("effective_period")
                st.caption(
                    (f"Period {per[0]} → {per[1]} · " if per else "")
                    + f"risk-free {data.get('risk_free_rate', 0) * 100:.2f}%"
                    + (f" · cash {data.get('cash_share', 0) * 100:.0f}%"
                       if data.get("cash_share") else "")
                    + (f" · data fingerprint {data['data_fingerprint']} · calculation "
                       f"version {data.get('calc_version', '?')}"
                       if data.get("data_fingerprint") else " · saved by an older version"))
                tab_saved_pf = optimizer_tab.saved_table(data)
                show_df(tab_saved_pf, hide_index=True, use_container_width=True,
                        column_config=optimizer_tab.table_config(
                            tab_saved_pf, data.get("whole_shares", True)))
                if data.get("constraints"):
                    st.caption(" ".join(c.lstrip("- ") for c in data["constraints"]))
                if data.get("allocation"):
                    a = data["allocation"]
                    st.caption(f"Capital {a['capital']:,.2f} · invested {a['invested']:,.2f} · "
                               f"costs {a['costs']:,.2f} · remaining cash "
                               f"{a['remaining_cash']:,.2f} ({a['mode']} shares)")
                miss = replay.missing_inputs(data)
                if data.get("kind") == "frontier":
                    st.caption("Saved from the Markowitz optimization tab: *Load* opens it "
                               "there and recomputes its frontier on the current data.")
                elif miss:
                    st.caption("Offline replay not possible — not saved: " + "; ".join(miss)
                               + ". The original results are shown as saved.")
                else:
                    snap = data["snapshot"]
                    st.caption(f"Data snapshot: {snap['rows']:,} observations (prices, FX, "
                               f"risk-free quotes) · schema {snap['schema']} · fingerprint "
                               f"{snap['fingerprint']}.")
                    if st.button("▶ Replay offline from the snapshot", key=f"replay_{stem}",
                                 help="Recomputes estimation, optimisation and backtest from the "
                                      "snapshot only (no cache, no network) and compares them "
                                      "with the saved results."):
                        try:
                            with st.spinner("Replaying from the snapshot..."):
                                out = replay.replay(data, replay.load_source(data, stem))
                            st.session_state[f"_replay_{stem}"] = replay.compare(data, out)
                        except Exception as e:                           # noqa: BLE001
                            st.error(f"Replay failed: {e}")
                    chk = st.session_state.get(f"_replay_{stem}")
                    if chk is not None:
                        show_df(chk.astype({"Value": str, "Tolerance": str}), hide_index=True,
                                use_container_width=True)
                c_dl, c_load, c_del = st.columns(3)
                c_dl.download_button("⬇️ Table (CSV)",
                                     data=tab_saved_pf.to_csv(index=False).encode("utf-8"),
                                     file_name=f"{stem}.csv", mime="text/csv",
                                     key=f"dl_{stem}", use_container_width=True)
                if c_load.button("🔁 Load", key=f"load_{stem}",
                                 disabled=not data.get("settings"), use_container_width=True,
                                 help="Opens the Markowitz optimization tab with the saved "
                                      "titles, period, currency and risk-free choice, "
                                      "recalculates the frontier on the current data and, "
                                      "for portfolios saved there, selects the saved point "
                                      "again. This file is not changed."):
                    st.session_state["_mk_load"] = {
                        "settings": data["settings"], "name": title,
                        "target": ({"alpha": data.get("alpha"),
                                    "ret": data.get("expected_return")}
                                   if data.get("kind") == "frontier" else {})}
                    st.session_state["_goto_tab"] = TAB_LABELS[2]      # show the result
                    st.rerun()
                if c_del.button("🗑️ Delete", key=f"del_{stem}", use_container_width=True):
                    delete_allocation(stem)
                    st.rerun()

# Map of the app shown in the README: keep it in step with the tabs
APP_MAP = """\
PORTFOLIO OPTIMIZER
│
├── 🔎 DOWNLOAD TICKER(S)
│   ├── Tickers: typed and/or a CSV list (one per row)
│   ├── Also download Adj Close & Dividends (on)
│   ├── Force refresh — ignore cache (off)
│   ├── Load
│   │   ├── One ticker: last day, chart, dividends, history
│   │   └── Several: loaded / NOT loaded, with the reason
│   ├── Name, type, currency, sector (checked vs Yahoo)
│   └── Not on Yahoo Finance? Import CSV histories
│       └── Ticker from the file name; extras detected
│
├── 🗂️ CACHE
│   ├── Search (ticker or name) · Reset
│   ├── Sort by: several levels (column ↑ / ↓), as in Excel
│   ├── Show only: Stale · No Adj Close · Errors · Imported
│   ├── Filter by column, as in Excel (combined)
│   ├── Table of the histories (tick rows to select)
│   ├── ⬇️ Ticker list: CSV, one column (tickers shown)
│   ├── Edit name, type, currency and sector
│   └── Actions on the selected rows
│       ├── 🔄 Update from Yahoo
│       ├── ⬇️ Download CSV (one file, ZIP or combined)
│       └── 🗑️ Delete · 🧨 Clear entire cache
│
├── 📊 MARKOWITZ OPTIMIZATION
│   ├── Data
│   │   ├── Titles from the cache
│   │   ├── Start date · end date
│   │   ├── Analysis currency
│   │   ├── Risk-free rate: series (€STR / ^IRX, downloaded if missing) or manual
│   │   └── ▶ Calculate frontier (reason shown here if it fails)
│   ├── Data and method (collapsible)
│   │   ├── Effective period · common returns · r_f
│   │   ├── Estimated return, volatility, Sharpe per title
│   │   └── Annualised covariance matrix
│   ├── Efficient frontier
│   │   ├── Zoom: volatility range · return range
│   │   ├── Risk–return chart: titles · efficient branch · r_f
│   │   │   · capital market line · global minimum variance
│   │   │   · max Sharpe (optimal) · selected portfolio
│   │   ├── Target annual return: bar + typed value (on the CML, starts at max Sharpe)
│   │   ├── Target annual volatility: bar + typed value (all four in step)
│   │   └── ↺ Optimal portfolio (max Sharpe)
│   ├── Selected portfolio
│   │   ├── Estimated annual return · volatility · Sharpe ratio
│   │   ├── Capital (default 10,000) · whole / fractional shares
│   │   ├── Table: title | weight | amount | price | shares
│   │   │   | actual amount | actual weight (titles held only, total)
│   │   └── ⬇️ Download this table (CSV)
│   ├── VaR and CVaR of the selected portfolio
│   └── Save portfolio (name · 💾 Save) → Saved portfolios
│       ├── Historical / parametric normal · confidence · horizon (days)
│       └── In % and in the analysis currency · loss distribution
│
├── 💼 SAVED PORTFOLIOS
│   └── For each saved analysis
│       ├── Portfolio · expected return · volatility · Sharpe · period
│       ├── Table as saved: title | weight | amount | price | shares
│       │   | actual amount | actual weight
│       ├── Data snapshot → ▶ Replay offline (older analyses)
│       ├── ⬇️ Table (CSV)
│       ├── 🔁 Load (opens it in the Markowitz tab)
│       └── 🗑️ Delete
│
└── 📖 README
    ├── 1. Map of the app (this tree)
    ├── 2. Download ticker(s) — how it works
    ├── 3. Adj Close — backward adjustment
    ├── 4. Cache — how it works
    └── 5. Markowitz optimization — how it works
"""

# --- Tab: README ---
with tab_readme:
    st.write("## 📖 README")
    st.markdown(
        """
**Contents**
1. [🗺️ Map of the app](#readme-map) — every tab and its sections, as a tree
2. [🔎 Download ticker(s) — how it works](#readme-download) — downloading one or
   more tickers, what you see, columns, euro-area tickers, CSV import
3. [🧮 Adj Close — backward adjustment](#readme-adj-close) — notation, construction,
   returns, data check
4. [🗂️ Cache — how it works](#readme-cache) — storage, when data is downloaded again,
   the Cache tab (filters, update, download, delete, editing name / type / currency /
   sector)
5. [📊 Markowitz optimization — how it works](#readme-markowitz) — the four
   blocks, returns and currency, estimates, the long-only frontier, checks, caveats
"""
    )
    st.subheader("🗺️ Map of the app", anchor="readme-map")
    st.caption("Every tab and its sections, top to bottom. Details in the sections below.")
    st.code(APP_MAP, language=None)
    st.divider()

    st.subheader("🔎 Download ticker(s) — how it works", anchor="readme-download")
    st.markdown(
        """
**Downloading data**
- Type one or more Yahoo tickers (e.g. `AAPL`, `ENI.MI`, `^GSPC`) separated by
  commas, spaces or new lines, and/or upload a **CSV with one ticker per row** (first column; a header such as
  `Ticker` or `Symbol` is skipped): both lists are merged, duplicates removed.
  Press **Load**. With one ticker its detail is shown directly; with several, the summary lists the tickers downloaded and those **not downloaded, with the
  reason**: invalid symbol, unknown/delisted ticker, Yahoo rate limit, network
  error, no data since 2002 (euro-area tickers).
- **Also download Adj Close & Dividends** (ticked by default): besides OHLCV it
  downloads *Adj Close* and *Dividends*. Once there, they stay in the cache and
  are kept up to date. Unticked, only the base **OHLCV** data is downloaded/shown.

**What you see**
- Metrics of the last completed session: Open, High, Low, Close, Volume (+ Adj Close).
- Dividends of the last 12 months and number of payments in the history.
- Chart: **Close** only, or **Close and Adj Close** (2 lines) when ticked.
- Full history table and a **Download CSV** button.

**Columns**
| Column | Meaning |
|---|---|
| Open / High / Low / Close | daily prices, **adjusted for splits only** |
| Volume | traded quantity |
| Adj Close | Close also adjusted for **dividends** (total return) |
| Dividends | dividend paid on the ex-date, 0 on the other days |

Everything downloaded or imported is kept in the **cache** (see the next section),
so loading a ticker again is instant unless new sessions are available.

**Euro-area tickers** (`.MI`, `.PA`, `.DE`, `.AS`, `.MC`, …)
- Their history is requested from Yahoo **from 2002-01-01**: before the euro,
  Yahoo mixes old-currency dividends (e.g. lire) with euro prices, and Adj Close
  would turn negative.

**CSV import** (instruments not on Yahoo Finance)

Upload **one or more** files at once. A table lists them: the **Ticker** to save
each one as (proposed from the file name, editable) and whether the file has
**Adj Close** / **Dividends** (pre-ticked when found in the header). After
**Import**, a summary lists the imported files and those that failed, with the reason.

Columns are read **by name first**, so with recognised names the **order does not
matter**. Names are case-insensitive:

| Column | Accepted names |
|---|---|
| Date | `Date`, `Datetime`, `Time`, `Timestamp` (otherwise the first column) |
| Close | `Close`, `Price` |
| Open / High / Low / Volume | `Open`, `High`, `Low`, `Volume` |
| Adj Close | `Adj Close`, `Adj_Close`, `AdjClose`, `Adj Price`, `Adjusted Close` |
| Dividends | `Dividends`, `Dividend`, `Div` |

- Only the date and **Close** (or `Price`) are required. Missing Open/High/Low are
  set equal to Close, a missing Volume to 0. Columns with other names are ignored.
- **No recognised names** (e.g. a header `A,B,C,...`): the **order** is used
  (Yahoo order) and the number of columns must match the ticked boxes:
  5 → Open, High, Low, Close, Volume · 6 → Open, High, Low, Close, **Adj Close**,
  Volume · 7 → Open, High, Low, Close, Adj Close, Volume, **Dividends**.
- **A single price column**, whatever its name, is treated as Close.
- **Adj Close / Dividends ticks** in the import table: pre-ticked when the header contains
  one of the names above. Ticked but missing → error; unticked → the column is ignored.
- ⚠️ **Mixed headers**: if some columns have recognised names but Close does not
  (e.g. `Date,Close_EUR,Adj Close`), the order is **not** used as a fallback and the
  import fails with *"Could not find a 'Close' column"*: rename that column to `Close`.
"""
    )

    st.subheader("🧮 Adj Close — backward adjustment", anchor="readme-adj-close")
    st.markdown(
        "Notation: $P_t$ is the **closing price** (the *Close* column), $D_t$ the "
        "**dividend** paid to the holder of one share at $t$ (the *Dividends* "
        "column), $T$ the **last date** of the sample, and $AP'_t$ the "
        "**backward-adjusted closing price** (the *Adj Close* column). Splits and "
        "other mechanical corporate actions are already applied to both $P_t$ and "
        "$AP'_t$, so the two series differ only in the treatment of dividends."
    )
    st.markdown("**1. Construction.** The series is built backward from $T$, "
                "where it equals the closing price, $AP'_T = P_T$. For "
                "$t = T-1, \\dots, 0$:")
    st.latex(r"AP'_t \;=\; P_t \cdot \prod_{\tau=t}^{T}\left(1 - \frac{D_{\tau+1}}{P_\tau}\right),"
             r"\qquad D_{T+1} = 0")
    st.markdown("Each dividend multiplies **all earlier prices** by a factor "
                "$\\left(1 - D_{\\tau+1}/P_\\tau\\right) < 1$, hence")
    st.latex(r"AP'_t \;\le\; P_t \quad \forall t, \qquad AP'_t = P_t "
             r"\;\text{ after the last dividend date}")
    st.markdown("**2. Returns.** With $r^P_t = P_t / P_{t-1} - 1$ the linear "
                "return on the closing price, the linear return on the "
                "backward-adjusted price includes the dividend:")
    st.latex(r"r^{AP'}_t \;=\; \frac{AP'_t}{AP'_{t-1}} - 1 "
             r"\;=\; \frac{P_t}{P_{t-1} - D_t} - 1 "
             r"\;=\; \frac{P_t - P_{t-1} + D_t}{P_{t-1} - D_t}")
    st.markdown("which is very close to the return on the **forward-adjusted** "
                "price $AP_t = P_t \\prod_{\\tau=0}^{t}\\left(1 + D_\\tau / P_\\tau\\right)$, "
                "i.e. the closing-price return plus the dividend yield $D_t / P_{t-1}$:")
    st.latex(r"r^{AP}_t \;=\; r^P_t + \frac{D_t}{P_{t-1}} \;=\; \frac{P_t - P_{t-1} + D_t}{P_{t-1}}")
    st.markdown(
        r"""
**In practice**
- Today $AP'_T = P_T$; going back in time, Adj Close falls below Close at every dividend.
- The **Markowitz** tab uses Adj Close (total return); a title without Adj Close in the
  cache is reported by name, never replaced by Close.
- **Data check**: a dividend worth half the previous close or more
  ($D_{\tau+1} \ge 0.5\,P_\tau$) would make the factor $\le 0.5$ (or negative): it is
  treated as a Yahoo data error, ignored, and Adj Close is rebuilt with the formula
  above (a warning is shown in the ticker view).
"""
    )

    st.divider()
    st.subheader("🗂️ Cache — how it works", anchor="readme-cache")
    st.markdown(
        """
**Storage**
- Each ticker is one file `cache/<TICKER>.parquet` (the data) plus
  `cache/<TICKER>.json` (metadata: rows, first/last date, currency, last check,
  whether it was imported, data corrections).
- Base columns are OHLCV; *Adj Close* and *Dividends* only when requested (or
  present in an imported file), then always kept up to date.

**When data is downloaded again** (any tab, also the Portfolio)
- **Up to date** (holds the last *completed* session of its exchange) → read from
  disk, no download. Exchange close times are taken into account; US tickers
  also skip NYSE holidays.
- **Missing sessions** → only those days are downloaded and appended.
- **Yahoo re-adjusted the history** (a split, or a dividend for Adj Close): one
  overlapping day is compared and, if it changed, the whole history is
  downloaded again.
- **Force refresh** (Download ticker(s) tab, next to *Also download Adj Close & Dividends*, off by default) → the whole history of the tickers being loaded is downloaded again.
- **Never refreshed**: CSV-imported histories (they are not on Yahoo).
- A file that cannot be read (corrupt) is rebuilt with a fresh download.
- If Yahoo has nothing new for a session (e.g. an unlisted holiday), it is not
  asked again for an hour.

**The Cache tab**
| Column | Meaning |
|---|---|
| Ticker / Name | symbol; name (from Yahoo, editable) |
| Type / Sector | Stock, ETF, Fund, Index, Currency, Crypto, …; sector for stocks (from Yahoo, editable) |
| Source | *Yahoo* or *CSV import* |
| Currency | trading currency (from Yahoo or the symbol, editable) |
| From / To / Rows | first and last date, number of daily rows |
| Last close | last Close in the cache |
| Adj Close / Dividends | ✓ if those optional columns are stored |
| Stale | ✓ if not up to date with the last completed session, or a euro-area history saved by an older version with pre-2002 data |
| Last checked | last time the ticker was checked against Yahoo |

- **Filter & sort**: text search, source, last-date range, only stale; sort by
  any column (or click a header). **Reset filters** restores the defaults.
- Tick rows in the table to select them, then:
  - **🔄 Update from Yahoo** — refresh the selected tickers (*Full re-download*
    to rebuild them; *Add Adj Close & Dividends*, ticked by default, to add the
    optional columns). CSV imports are skipped.
  - **⬇️ Download CSV** — one ticker → its CSV; several → a ZIP with one CSV
    each, or a single CSV with one price column per ticker. *Include Adj Close &
    Dividends* adds those columns (Adj Close prices in the single CSV).
  - **🗑️ Delete** — remove the selected histories (asks for confirmation).
- **✏️ Edit name, type, currency and sector** (expander below the table, for the
  rows shown by the filters; save with *💾 Save changes*, or tick *Save
  automatically*, off by default): your values override Yahoo's and are kept when the
  ticker is updated; clear a cell to go back to Yahoo's value. Use it e.g. to give
  `^892400-USD-STRD` a name, or to set the currency of an imported fund (needed for
  the currency conversion). Only labels: the ticker does not change, so the history
  keeps updating from Yahoo.
- Name, type, currency and sector are downloaded from Yahoo with the history
  (sector and industry for stocks); **Update** downloads them again.
- **🧨 Clear entire cache** deletes everything (asks for confirmation).
- Euro-area tickers are flagged with a note (history from 2002-01-01).
"""
    )

    st.divider()
    st.subheader("📊 Markowitz optimization — how it works", anchor="readme-markowitz")
    st.markdown(
        r"""
**The question.** Given the titles you choose, which fully invested, long-only
portfolio has the lowest estimated risk, and how much more risk must you accept
for a higher estimated return?

**One page, four blocks**
1. **Data** — titles from the cache (exchange rates and indices are not titles),
   start and end date (default: the last 5 years), analysis currency (default
   EUR), **risk-free rate** (the latest value up to the end date of the rate
   series — €STR from the ECB for EUR, ^IRX from Yahoo for USD, downloaded when
   missing and kept in the cache — or a manual rate) and
   **Calculate frontier**, which estimates the parameters and computes the whole
   frontier and the optimal portfolio in one step. If the data cannot be used,
   the title and the problem are shown right there.
2. **Efficient frontier** — risk–return chart (x = estimated annual volatility,
   y = estimated annual return, both in %): the single titles (name on hover),
   the efficient branch, $r_f$ and the **capital market line**, the global
   minimum-variance portfolio, the **optimal (maximum Sharpe ratio)** portfolio
   and the selected one. Two bars move the selected portfolio **along the
   capital market line** — **target annual return** and **target annual
   volatility** — and next to each a box takes an exact value (4 decimals); the
   four stay in step, and the point for a typed value is exact. They start at the
   optimal portfolio (↺ goes back to it);
   to its left part of the capital is lent at $r_f$, to its right it is borrowed
   at $r_f$. A title with an estimated
   volatility below 1% (e.g. a money-market ETF) is flagged: it behaves almost
   like a risk-free asset, so the low end of the frontier looks like a straight
   line from it rather than a curve.
3. **Selected portfolio** — estimated annual return, volatility and Sharpe
   ratio; table of the titles held (zero weights are not listed) and of the
   part at $r_f$, largest first, with the total: weight, amount for the capital
   (default 10,000 in the analysis currency), end-date price, shares (whole by
   default) and the actual amounts and weights they give; download it as CSV.
5. **VaR and CVaR** — of the selected portfolio, on the daily
   returns of the sample: historical simulation or parametric normal,
   confidence 90 / 95 / 99%, horizon in days (overlapping h-day returns or
   1-day × √h), in % and as an amount of the capital, with the loss
   distribution. VaR = loss not exceeded at that confidence; CVaR = average
   loss beyond it. **Save portfolio** (at the end) stores the selected
   portfolio in *Saved portfolios*.
4. **Data and method** (collapsible) — effective period and number of common
   returns, estimated return and volatility of each title, annualised covariance
   matrix, formulas and assumptions.

Changing titles, period, currency or risk-free rate discards the frontier
(press *Calculate frontier* again); moving the target only picks a point
already computed.
"""
    )
    st.markdown("**Formulas and assumptions** (summary; details below)")
    st.markdown("The expected return of each title is **estimated** from the historical "
                "(arithmetic) mean of its daily returns: an estimate from the past, not a "
                "forecast. Variance and volatility are estimated from the same returns; "
                "volatility is the square root of the variance.")
    st.latex(r"r_{i,t} = \frac{P_{i,t}}{P_{i,t-1}} - 1")
    st.latex(r"\mu_i = 252\cdot\frac{1}{T}\sum_{t=1}^{T} r_{i,t}")
    st.latex(r"\Sigma_{ij} = 252\cdot\frac{1}{T-1}\sum_{t=1}^{T}"
             r"(r_{i,t}-\bar r_i)(r_{j,t}-\bar r_j)")
    st.latex(r"\mu_p = w^\top\mu \qquad \sigma_p^2 = w^\top\Sigma w \qquad "
             r"\sigma_p = \sqrt{w^\top\Sigma w}")
    st.latex(r"SR_p = \frac{\mu_p - r_f}{\sigma_p}")
    st.latex(r"\text{GMV:}\quad \min_w\ w^\top\Sigma w \quad \text{s.t.}\quad "
             r"\sum_i w_i = 1,\ w_i \ge 0")
    st.latex(r"\text{Target } m:\quad \text{the same and } w^\top\mu = m,"
             r"\qquad m \in [\mu_{GMV},\ \max_i \mu_i]")
    st.latex(r"\text{Max Sharpe:}\quad \max_w \frac{w^\top\mu - r_f}{\sqrt{w^\top\Sigma w}}"
             r"\quad \text{s.t.}\quad \sum_i w_i = 1,\ w_i \ge 0")
    st.latex(r"\iff\quad \min_y\ y^\top\Sigma y \quad \text{s.t.}\quad "
             r"(\mu - r_f 1)^\top y = 1,\ y \ge 0, \qquad w = \frac{y}{1^\top y}")
    st.latex(r"\text{Capital market line:}\quad \mu = r_f + SR^{*}\,\sigma")
    st.latex(r"\text{On it:}\quad w = \alpha\,w^{*},\quad \text{cash} = 1 - \alpha,\quad "
             r"\mu_p = r_f + \alpha\,(\mu^{*} - r_f),\quad \sigma_p = \alpha\,\sigma^{*}")
    st.markdown(
        """
- **Selected portfolio**: it moves along the capital market line — α in the
  max-Sharpe portfolio w* and 1 − α at r_f: lending for α < 1, borrowing at r_f
  for α > 1, up to the highest estimated return of the titles. Without a
  max-Sharpe portfolio it moves along the efficient frontier instead.
- **Prices**: Adjusted Close (total return) from the local cache, converted to the
  analysis currency with the exchange rate of each date (latest past value, at most
  7 days old); only the dates on which every title has a price are used, so every
  return compares the same two dates for all titles. Nothing is filled or replaced
  by Close.
- **Frontier**: 51 points from the global minimum-variance portfolio to the highest
  estimated return, plus the max-Sharpe portfolio; the last point is the
  minimum-variance combination of the titles sharing max μ.
- **Max Sharpe**: exists only if some title has an estimated return above r_f; it is
  solved exactly through the convex problem in y above.
- **Checks on every point**: finite weights, |Σw − 1| ≤ 1e-9, wᵢ ≥ −1e-12,
  |wᵀμ − m| ≤ 1e-9; return and volatility recomputed from the weights. Σ is used as
  estimated, never modified.
- **Not modelled**: short selling, transaction costs, other constraints. The capital
  market line assumes lending and borrowing at r_f. μ and Σ are noisy estimates: the
  frontier describes the past sample.
"""
    )
    st.markdown("**Returns.** Adjusted Close prices $P_{i,t}$ (total return) from the local "
                "cache are converted into the analysis currency and aligned on the dates on "
                "which **every** title has a price, so each return compares the same two dates "
                "for all titles. Nothing is filled, and Close is never used in place of a "
                "missing Adjusted Close:")
    st.latex(r"r_{i,t} = \frac{P_{i,t}}{P_{i,t-1}} - 1")
    st.markdown(r"**Currency conversion.** A price in currency $c$ is converted with the "
                r"daily rate $X_t$ (units of the analysis currency per 1 $c$, Yahoo symbol "
                r"`cBASE=X`, e.g. `USDEUR=X`; else the inverse or a cross through USD), taken "
                r"from the cache as of each date (latest past value, at most 7 days old), so "
                r"the return includes the exchange-rate return:")
    st.latex(r"P^{base}_{i,t} = P_{i,t}\,X_t \quad\Longrightarrow\quad "
             r"1 + r^{base}_{i,t} = (1 + r_{i,t})(1 + r^{X}_{t})")
    st.markdown("A title with an unknown currency or without the exchange rate in the cache "
                "stops the calculation, with the symbol to download.")
    st.markdown(r"**Estimates.** With the $T \times n$ panel $R$ of daily returns, "
                r"annualised once (×252), as decimals:")
    st.latex(r"\mu = 252\cdot\frac{R^\top 1_T}{T}, \qquad "
             r"\Sigma = 252\cdot\frac{Y^\top Y}{T-1},\quad Y = R - 1_T\,\bar r^\top")
    st.markdown("The expected return $\\mu_i$ is **estimated** from the historical mean of "
                "daily returns — an estimate from the past, not a forecast. For weights $w$:")
    st.latex(r"\mu_p = w^\top\mu \quad\text{(estimated return)}, \qquad "
             r"\sigma_p^2 = w^\top\Sigma w \quad\text{(variance)}, \qquad "
             r"\sigma_p = \sqrt{w^\top\Sigma w} \quad\text{(volatility)}")
    st.markdown("**The frontier.** First the global minimum-variance portfolio (GMV); then, "
                r"for targets $m$ from $\mu_{GMV}$ to $\max_i \mu_i$ (the highest return a "
                "long-only, fully invested portfolio can reach):")
    st.latex(r"\min_w\ w^\top\Sigma w \quad\text{s.t.}\quad \sum_i w_i = 1,\quad w_i \ge 0"
             r"\qquad\text{and, for a target, }\ w^\top\mu = m")
    st.markdown(r"**The optimal portfolio.** With the risk-free rate $r_f$ (converted to "
                r"the scale of $\mu$: $((1 + r_{eff})^{1/252} - 1)\times 252$) the optimal "
                "portfolio maximises the Sharpe ratio. It is computed exactly through an "
                "equivalent convex problem, and the capital market line joins $r_f$ to it:")
    st.latex(r"\max_w \frac{w^\top\mu - r_f}{\sqrt{w^\top\Sigma w}}\ \text{s.t.}\ "
             r"\sum_i w_i = 1,\ w_i \ge 0 \iff \min_y\ y^\top\Sigma y\ \text{s.t.}\ "
             r"(\mu - r_f 1)^\top y = 1,\ y \ge 0,\quad w = \frac{y}{1^\top y}")
    st.latex(r"\mu = r_f + SR^{*}\,\sigma \qquad SR^{*} = "
             r"\frac{\mu_{p^*} - r_f}{\sigma_{p^*}}")
    st.markdown("It exists only when some title has an estimated return above $r_f$; "
                "otherwise the page says so and shows the frontier alone.")
    st.markdown(
        r"""
Only the efficient branch (targets above the GMV return) is drawn. With the
long-only constraint the titles held change along the frontier, so every point
is solved as its own constrained problem (51 points). At the top end, if several
titles share the highest return, the point is their minimum-variance combination.

**Checks.** Each point is solved with SciPy SLSQP or, along the frontier, from
the titles held at the previous point, and polished by solving the optimality
(KKT) conditions exactly; it is accepted only if the weights are finite, sum to 1
within $10^{-9}$, are $\ge 0$ and meet the target within $10^{-9}$. Return and
volatility are recomputed from the weights. A point that fails is reported and
the line is interrupted there. If all titles have the same estimated return the
frontier is the GMV alone (the selector has a single value). Perfectly
correlated or identical titles make $\Sigma$ singular: it is not modified, and
the weights are flagged as one of several equivalent solutions.

**Caveats**
- $\mu$ and $\Sigma$ are noisy estimates from the sample: the frontier describes
  the past, not the future, and the weights of high-return points are usually
  concentrated in few titles.
- No short selling, costs or other constraints are modelled; the capital market
  line assumes lending and borrowing at $r_f$.
- Euro-area histories start in 2002, so does the common sample if one is included.

**Saved portfolios.** Analyses saved by earlier versions of this tab stay
readable: results, export, offline replay from their data snapshot (when they
have one), and *Load* to recompute their frontier here.
"""
    )
