"""
Helpers shared by the tabs: tables with autofitted columns, the reason of a
failed download, the euro-history note, the ticker view and the editor of
name / type / currency / sector.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

import cache_store as cs

FAIL_REASONS = {
    "invalid": "invalid symbol (use letters, digits and . - ^ = &)",
    "not_found": "not found on Yahoo Finance — wrong or delisted ticker",
    "rate_limited": "Yahoo rate limit reached — retry in a few minutes",
    "no_data": "no data returned by Yahoo Finance",
    "pre_euro": "no data since 2002-01-01 (euro-area tickers are downloaded from 2002)",
}


def fail_reason(ticker: str) -> str:
    """Human-readable reason why `ticker` could not be downloaded."""
    kind, detail = cs.fetch_error(ticker)
    if kind == "error":
        return f"download error: {detail}" if detail else "download error"
    return FAIL_REASONS.get(kind, kind)


def euro_tickers(tickers) -> list:
    """Euro-area tickers (among `tickers`) downloaded from Yahoo from 2002."""
    return [t for t in tickers if cs.data_notes(t)["euro_start"]]


def euro_note_text(tickers):
    """The euro-history note for `tickers`, or None if none is euro-area."""
    euro = euro_tickers(tickers)
    if not euro:
        return None
    return (f"🇪🇺 Euro-area history for **{', '.join(euro)}**: downloaded from "
            f"{cs.EURO_START.date()} (euro cash). Earlier Yahoo data mixes old-currency "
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
        pd.DataFrame(rows).set_index("Ticker"), width="stretch",
        column_config={c: st.column_config.NumberColumn(format="%.2f")
                       for c in ("Open", "High", "Low", "Close", "Adj Close")},
    )
    for t, df, src in loaded:                  # charts built only when opened
        exp = st.expander(f"Detail {t}", key=f"{key}_det_{t}", on_change="rerun")
        if exp.open:
            with exp:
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


def fmt_volume(v) -> str:
    """Volume for display (missing -> 0)."""
    return f"{int(v):,}" if pd.notna(v) else "0"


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
            # the longest formatted value is the largest or the smallest one
            n = max(len(f"{vals.max():,.2f}"), len(f"{vals.min():,.2f}")) if len(vals) else 4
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
        eff, auto = cs.asset_info(t), cs.asset_info(t, auto_only=True)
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
        src, width="stretch", key=f"info_editor_{key}", hide_index=True,
        num_rows="fixed", disabled=["Ticker", "Yahoo Finance says"],
        column_config=autofit_columns(src, index=False, config={
            "Ticker": st.column_config.TextColumn("Ticker", disabled=True),
            "Name": st.column_config.TextColumn("Name"),
            "Type": st.column_config.SelectboxColumn("Type", options=cs.ASSET_TYPES),
            "Currency": st.column_config.SelectboxColumn(
                "Currency", options=cs.CURRENCY_CHOICES,
                help="Currencies quoted by Yahoo Finance (GBp = pence)."),
            "Sector": st.column_config.SelectboxColumn(
                "Sector", options=cs.YF_SECTORS, help="Yahoo Finance sectors (stocks)."),
        }))
    edit_cols = ["Name", "Type", "Currency", "Sector"]
    changed = not edited[edit_cols].fillna("").astype(str).equals(
        src[edit_cols].fillna("").astype(str))
    clicked = False if autosave else st.button("💾 Save changes", key=f"btn_save_info_{key}")
    if clicked or (autosave and changed):
        saved, notes, errors = [], [], []
        for i, row in edited.iterrows():
            tk = src.at[i, "Ticker"]          # from the original table, never the edited one
            eff, auto = cs.asset_info(tk), cs.asset_info(tk, auto_only=True)
            upd = {}
            for f, col in (("name", "Name"), ("type", "Type"),
                           ("currency", "Currency"), ("sector", "Sector")):
                new = row[col] if isinstance(row[col], str) else ""
                new = new.strip()
                if new == (eff[f] or ""):
                    continue                           # unchanged
                ok, msg = cs.validate_info(tk, f, new)
                if not ok:
                    errors.append(f"{tk}: {msg}")
                    continue
                if msg:
                    notes.append(msg)
                # cleared or equal to Yahoo's value -> drop the override
                upd[f] = "" if (not new or new == (auto[f] or "")) else new
            if upd:
                cs.set_user_info(tk, **upd)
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


CHART_POINTS = 1500


def thin(data, n: int = CHART_POINTS):
    """At most about n evenly spaced rows (first and last kept), for DRAWING a
    chart only: tables and every calculation use the full data."""
    if len(data) <= n:
        return data
    step = -(-len(data) // n)
    keep = list(range(0, len(data), step))
    if keep[-1] != len(data) - 1:
        keep.append(len(data) - 1)
    return data.iloc[keep]


def show_ticker(ticker: str, df: pd.DataFrame, source: str,
                extended: bool = False, key: str = ""):
    """Show last-day OHLCV + full history for a single ticker.
    `extended`: also show Adj Close (2-line chart) and Dividends, if cached."""
    st.caption(LABELS.get(source, source))
    show_ext = extended and cs.has_extras(df)
    if extended and not show_ext:
        st.info("Adj Close & Dividends are not in the cache for this ticker"
                + (" (the imported file does not have them)."
                   if source == "imported" else ": press **Load** to download them."))
    last_row = df.iloc[-1]
    last_date = df.index[-1]
    st.subheader(f"{ticker} — last trading day: {last_date.strftime('%Y-%m-%d')}")
    _ai = cs.asset_info(ticker)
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
        ign = cs.data_notes(ticker)["ignored_dividends"]
        if ign:
            with st.expander(f"⚠️ {len(ign)} Yahoo dividends ignored — Adj Close recomputed"):
                st.write("These dividends are worth half the share price or more, "
                         "so they are treated as data errors (they would make Adj "
                         "Close negative).")
                show_df(pd.DataFrame(ign).rename(columns={
                    "date": "Date", "dividend": "Yahoo dividend",
                    "close_before": "Close before"}).set_index("Date"),
                    width="stretch")

    cols = ["Open", "High", "Low", "Close", "Volume"]
    if show_ext:
        cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends"]
    st.write(f"### Full history ({len(df)} rows)")
    if show_ext:
        st.line_chart(thin(df[["Close", "Adj Close"]]), color=["#4c78a8", "#f58518"])
    else:
        st.line_chart(thin(df["Close"]))
    st.caption("The cache stores completed sessions only: today's bar appears "
               "after the market closes.")
    table = df[cols].sort_index(ascending=False)
    show_df(table, width="stretch")
    st.download_button(
        f"⬇️ Download {ticker}.csv" + (" (OHLCV + Adj Close + Dividends)" if show_ext
                                       else " (OHLCV)"),
        data=df[cols].to_csv(date_format="%Y-%m-%d").encode("utf-8"),
        file_name=f"{ticker}.csv", mime="text/csv", key=f"dl_{key}_{ticker}",
    )




PICK_FILTERS = ("Index", "Country", "Sector", "Currency", "Type", "Cache")


# --- selection: one implementation for Catalog, Cache, Watchlists and Markowitz ------
# The selection is APPLICATION state: a set in st.session_state[key + "_sel"]. The
# table that shows it is a widget whose key changes (key + "_ver") whenever the
# selection is replaced, so the widget is rebuilt from the set and never written
# after it exists. Every button changes the set in an on_click callback (run before
# the script), never after the widgets were drawn.
def selection(key: str) -> set:
    return st.session_state.setdefault(key + "_sel", set())


def set_selection(key: str, tickers):
    """Replace the selection (callbacks, or before the table is drawn)."""
    ss = st.session_state
    ss[key + "_sel"] = set(tickers)
    ss[key + "_ver"] = ss.get(key + "_ver", 0) + 1


def _add_selection(key: str, tickers):
    set_selection(key, selection(key) | set(tickers))


def pick(df: pd.DataFrame, key: str, filters=PICK_FILTERS, initial=None,
         height: int = 300, label: str = "selected", columns=None) -> list:
    """The asset selection table: search (ticker or name), multiselect filters
    on the given columns, a Select tick per row, *Select all filtered* (the
    rows matching the filters only) and *Clear selection*. Changing a filter
    keeps the selection. Returns the selection in table order. Works on
    metadata only: nothing is read or downloaded here. `columns`: the columns
    shown (default: all)."""
    import catalog
    ss = st.session_state
    if key + "_sel" not in ss:
        set_selection(key, initial or [])
    cols = [c for c in filters if c in df.columns]
    widths = [1.6] + [1] * min(len(cols), 3)
    row = st.columns(widths)
    text = row[0].text_input("Search ticker or name", key=key + "_text")
    chosen = {}
    rest = st.columns(max(len(cols) - 3, 1)) if len(cols) > 3 else []
    for i, c in enumerate(cols):
        place = row[i + 1] if i < 3 else rest[i - 3]
        opts = (sorted({x.strip() for v in df[c] for x in str(v).split(",")} - {""})
                if c == "Index" else sorted(set(df[c].astype(str)) - {""}))
        chosen[c] = place.multiselect(c, opts, key=f"{key}_f_{c}")
    view = catalog.filter_frame(df, text, **chosen)
    return pick_table(view, df, key, height=height, label=label, columns=columns)


def pick_table(view: pd.DataFrame, df: pd.DataFrame, key: str, height: int = 300,
               label: str = "selected", columns=None, column_config=None) -> list:
    """The selectable table of `view` (rows already filtered / sorted by the
    caller; `df` = every row, for the order of the result): Select ticks,
    *Select all filtered*, *Clear selection*."""
    ss = st.session_state
    sel = selection(key)
    sel &= set(df["Ticker"])                             # rows that no longer exist
    b1, b2, b3 = st.columns([1.2, 1, 2.4], vertical_alignment="center")
    b1.button(f"Select all filtered ({len(view)})", key=f"btn_{key}_all",
              disabled=view.empty, on_click=_add_selection,
              args=(key, list(view["Ticker"])))
    b2.button("Clear selection", key=f"btn_{key}_clear", disabled=not sel,
              on_click=set_selection, args=(key, []))
    shown = view if columns is None else view[[c for c in columns if c in view.columns]]
    shown = shown.assign(Select=view["Ticker"].isin(sel))
    shown = shown[["Select"] + [c for c in shown.columns if c != "Select"]]
    ver = ss.get(key + "_ver", 0)
    cfg = {**(column_config or {}), "Select": st.column_config.CheckboxColumn(width="small")}
    ed = st.data_editor(shown, key=f"ed_{key}_{ver}_{hash(tuple(view['Ticker']))}",
                        hide_index=True, height=height, width="stretch",
                        disabled=[c for c in shown.columns if c != "Select"],
                        column_config=autofit_columns(shown, index=False, config=cfg))
    for t, on in zip(ed["Ticker"], ed["Select"]):        # edits of the visible rows only
        (sel.add if on else sel.discard)(t)
    b3.caption(f"**{len(sel)}** {label} · {len(view)} of {len(df)} shown")
    order = {t: i for i, t in enumerate(df["Ticker"])}
    return sorted(sel, key=lambda t: order.get(t, len(order)))


NEW_WATCHLIST = "➕ New watchlist…"


def add_to_watchlist(tickers: list, key: str):
    """⭐ Add to watchlist: an existing watchlist or a new one, in one popover."""
    import watchlists as wl
    with st.popover(f"⭐ Add to watchlist ({len(tickers)})", disabled=not tickers,
                    width="stretch"):
        names = wl.names()
        target = st.selectbox("Watchlist", [NEW_WATCHLIST] + names, key=f"{key}_wl_target")
        new = (st.text_input("Name of the new watchlist", key=f"{key}_wl_new")
               if target == NEW_WATCHLIST else "")
        name = new.strip() if target == NEW_WATCHLIST else target
        if st.button("Add", key=f"btn_{key}_wl_add", type="primary", disabled=not name):
            try:
                w = wl.add(name, tickers)
                st.success(f"'{w['name']}': {len(w['tickers'])} assets.")
            except ValueError as e:
                st.error(str(e))


def coverage_input(key: str):
    """Historical coverage of a download: (label, start, end) for
    cache_store.get_data. Custom date range shows Start date and End date."""
    import datetime
    ss = st.session_state
    ss.setdefault(key, cs.DEFAULT_PERIOD)
    choice = st.selectbox("Historical coverage", cs.COVERAGE_CHOICES, key=key,
                          help="Stored history of new downloads (default 10 years). An "
                               "earlier start, or Full history, extends a stored history; "
                               "a shorter one never truncates it. This is not the period of "
                               "an analysis (chosen in the Markowitz tab).")
    if choice != cs.CUSTOM_RANGE:
        return choice, cs.history_start(choice), None
    today = datetime.date.today()
    ss.setdefault(key + "_start",                                         # set before the
                  (pd.Timestamp(today) - pd.DateOffset(years=10)).date())
    ss.setdefault(key + "_end", today)                                   # widgets: no value=
    c1, c2 = st.columns(2)
    s = c1.date_input("Start date", key=key + "_start", min_value=datetime.date(1950, 1, 1),
                      max_value=today)
    e = c2.date_input("End date", key=key + "_end", min_value=datetime.date(1950, 1, 1),
                      max_value=today)
    if s >= e:
        st.error("The start date must be before the end date.")
        return choice, None, None
    return f"{s} → {e}", pd.Timestamp(s), (None if e >= today else pd.Timestamp(e))
