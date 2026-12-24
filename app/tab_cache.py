"""Cache tab: MY cache — core data, the shared histories I added, my CSV imports
(search, sort, Excel-style filters), editing of my labels, update, extend,
export, remove, automatic-update preference, add to a watchlist, and the
workspace backup."""
from __future__ import annotations

import io
import zipfile

import pandas as pd
import streamlit as st

from app import table_tools as tt
from app import ui
from app.ui import count, show_euro_note
from data import cache_store as cs

CACHE_SORT_FIELDS = ["Ticker", "Category", "Name", "Type", "Sector", "Index", "Currency",
                     "Source", "From", "To", "Rows", "Coverage (years)", "Size (KB)",
                     "Freshness", "Missing sessions", "Last close", "Market cap (bn)",
                     "Last update", "Last checked"]
CACHE_QUICK = {"stale": "Not up to date", "no_adj": "No Adj Close", "errors": "With errors",
               "imported": "Imported"}
CACHE_SORT_DEFAULT = ["Ticker ↑"]
CACHE_FILTER_COLUMNS = ["Ticker", "Category", "Name", "Type", "Sector", "Exchange", "Country",
                        "Index", "Currency", "Source", "From",
                        "To", "Rows", "Last close", "Market cap (bn)", "Market cap currency",
                        "Adj Close", "Dividends", "Freshness",
                        "Stored range", "Last checked", "Coverage (years)", "Size (KB)",
                        "Auto update"]
CACHE_COLUMNS = ["Ticker", "Category", "Name", "Type", "Sector", "Index", "Currency",
                 "Source", "From", "To", "Coverage (years)", "Stored range", "Freshness",
                 "Missing sessions", "Last update", "Auto update", "Size (KB)", "Rows", "Last close",
                 "Market cap (bn)", "Market cap currency", "Market cap date", "Adj Close",
                 "Dividends", "Exchange", "Country", "Last checked", "Error"]
IF_ANY = ("Missing sessions", "Error")          # columns shown when a row has a value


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
        m &= overview["Freshness"].isin(cs.NOT_CURRENT)
    if "no_adj" in quick:
        m &= ~overview["Adj Close"].astype(bool)
    if "errors" in quick:
        m &= overview["Error"] != ""
    if "imported" in quick:
        m &= overview["Source"].str.contains("import", case=False, na=False)
    return m


EXPORT_KINDS = {
    "close": ("Close", ":material/download: Download Close"),
    "adj": ("Adj Close", ":material/download: Download Adj Close"),
    "full": ("OHLCV + Adj Close + Dividends", ":material/download: Download OHLCV + Adj + Div"),
}
EXPORT_FORMATS = ("Wide CSV (one column per ticker)", "ZIP (one CSV per ticker)")


def data_version(selected) -> tuple:
    """The version of each selected history (the file actually read, its
    modification time in ns and size, its currency: cache_store.fingerprint):
    any rewrite of the prices, a switch between the shared, seed and private
    copy or a currency change makes an export built before it stale."""
    return tuple(selected), cs.fingerprint(selected)


def export_payload(selected: list, kind: str, fmt: str, today=None) -> dict:
    """The file of one export of the Cache tab, built on request.

    kind: close | adj | full. fmt: one of EXPORT_FORMATS (the full kind is
    always one CSV per ticker). Adj Close is never replaced by Close: a ticker
    without a stored Adj Close is left out of an Adj Close export and listed in
    "missing" (use Fetch / repair Adj Close). Returns {data, name, mime, label,
    included, missing} (data None when nothing can be exported)."""
    stamp = pd.Timestamp(today or pd.Timestamp.today()).strftime("%Y%m%d")
    col = {"close": "Close", "adj": "Adj Close"}.get(kind)
    # Close / Adj Close: only that column is read from each Parquet file; the
    # full kind is checked by its dates and read one ticker at a time below
    series, missing = {}, []
    for tk in selected:
        if col:
            s = cs.load_column(tk, col)
            ok = s is not None and len(s) > 0
        else:
            d = cs.load_dates(tk)
            s, ok = None, d is not None and len(d) > 0
        if ok:
            series[tk] = s
        else:
            missing.append(tk)
    out = {"included": list(series), "missing": missing, "data": None, "name": "",
           "mime": "", "label": ""}
    if not series:
        return out
    slug = {"close": "close", "adj": "adj_close", "full": "ohlcv_adj_div"}[kind]

    def frame(tk):                    # the CSV content of one ticker, built when written
        return cs.export_frame(tk, extended=True) if kind == "full" else series[tk].to_frame(col)

    if len(series) == 1:
        tk = next(iter(series))
        out.update(data=frame(tk).to_csv(date_format="%Y-%m-%d").encode("utf-8"),
                   name=f"{tk}_{slug}_{stamp}.csv", mime="text/csv", label=f":material/save: {tk} CSV")
    elif kind == "full" or fmt == EXPORT_FORMATS[1]:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for tk in series:         # one instrument in memory at a time
                zf.writestr(f"{tk}_{slug}.csv", frame(tk).to_csv(date_format="%Y-%m-%d"))
        out.update(data=buf.getvalue(), name=f"{slug}_{len(series)}_tickers_{stamp}.zip",
                   mime="application/zip", label=f":material/save: ZIP ({count(len(series), 'file')})")
    else:
        wide = pd.DataFrame(series).sort_index()
        wide.index.name = "Date"
        out.update(data=wide.to_csv(date_format="%Y-%m-%d").encode("utf-8"),
                   name=f"{slug}_{len(series)}_tickers_{stamp}.csv", mime="text/csv",
                   label=f":material/save: Wide CSV ({count(len(series), 'ticker')})")
    return out


def repair_plan(selected: list, overview: pd.DataFrame) -> dict:
    """What Fetch / repair Adj Close does with each selected ticker:
    fetch (missing, refetched from Yahoo), present (already stored),
    imported (a CSV import: never touched), not_applicable (exchange and
    risk-free rates: no adjusted series)."""
    from data import indices
    o = overview.set_index("Ticker")
    plan = {"fetch": [], "present": [], "imported": [], "not_applicable": []}
    for tk in selected:
        row = o.loc[tk] if tk in o.index else None
        if row is not None and (row.get("Category") == "Imported"
                                or "import" in str(row.get("Source", "")).lower()):
            plan["imported"].append(tk)
        elif tk in indices.FX or tk in indices.RATES or tk in cs.CB_SERIES \
                or (row is not None and row.get("Type") in ("Currency", "Risk-free")):
            plan["not_applicable"].append(tk)
        elif row is not None and bool(row.get("Adj Close")):
            plan["present"].append(tk)
        else:
            plan["fetch"].append(tk)
    return plan


def _repair_adj_close(selected: list, overview: pd.DataFrame) -> str:
    plan = repair_plan(selected, overview)
    done, failed = [], []
    bar = st.progress(0.0, text="Fetching Adj Close...") if plan["fetch"] else None
    fetched, _job = cs.fetch_many(
        plan["fetch"], extras=True,
        progress=lambda n, total, tk: bar.progress(n / total, text=f"{n}/{total} {tk}"))
    for r in fetched:
        df = cs.load_cache(r.ticker)[0] if r.rows else None
        ok = df is not None and "Adj Close" in df.columns and df["Adj Close"].notna().any()
        if ok:
            done.append(r.ticker)
        else:                                      # with the reason when the request failed
            failed.append(r.ticker + ("" if r.ok else f" ({ui.fail_reason(r.ticker, r.error)})"))
    if bar is not None:
        bar.empty()
    parts = []
    if done:
        parts.append(f"Adj Close fetched: {', '.join(done)}")
    if failed:
        parts.append(f"not available from Yahoo: {', '.join(failed)}")
    if plan["present"]:
        parts.append(f"already present: {', '.join(plan['present'])}")
    if plan["imported"]:
        parts.append(f"CSV imports left untouched: {', '.join(plan['imported'])}")
    if plan["not_applicable"]:
        parts.append(f"not applicable (exchange / risk-free rates): "
                     f"{', '.join(plan['not_applicable'])}")
    return "Fetch / repair Adj Close — " + "; ".join(parts) + "."


def _export_block(selected: list, overview: pd.DataFrame):
    """Visible export buttons; the file is built when a button is clicked and
    offered only while the selection, kind, format and data are unchanged."""
    ss = st.session_state
    n_sel = len(selected)
    x = ui.flow_row()
    fmt = x.radio("Format (2+ assets)", EXPORT_FORMATS, key="cache_dl_fmt",
                  horizontal=True, disabled=n_sel < 2,
                  help="Wide: one Date column and one price column per ticker. ZIP: "
                       "one CSV per ticker. OHLCV + Adj + Div is always one CSV per ticker.")
    clicked = None
    for kind, (what, label) in EXPORT_KINDS.items():
        if x.button(f"{label} ({n_sel})", key=f"btn_cache_dl_{kind}", disabled=not n_sel,
                    width="content", help=f"Prepare a file with {what} of the selection."):
            clicked = kind
    no_adj = repair_plan(selected, overview)["fetch"] if n_sel else []
    if x.button(f":material/build: Fetch / repair Adj Close ({len(no_adj)})", key="btn_cache_repair_adj",
                disabled=not no_adj, width="content",
                help="Downloads Adj Close & Dividends from Yahoo for the selected histories "
                     "without them. CSV imports are never touched; exchange and risk-free "
                     "rates have no adjusted series (not applicable)."):
        ss["cache_msg"] = _repair_adj_close(selected, overview)
        ss.pop("_cache_export", None)
        st.rerun()
    sig = (tuple(selected), fmt, data_version(selected))
    if clicked:
        ss["_cache_export"] = (sig, clicked, export_payload(selected, clicked, fmt))
    prep = ss.get("_cache_export")
    if not prep:
        return
    if prep[0] != sig:                       # selection, format or data changed
        ss.pop("_cache_export", None)
        return
    kind, p = prep[1], prep[2]
    if p["missing"]:
        what = "Adj Close" if kind != "close" else "a history"
        st.warning(f"Left out — no stored {what}: {', '.join(p['missing'])}. "
                   + ("Use *Fetch / repair Adj Close* (CSV imports and rates excepted)."
                      if kind != "close" else "")
                   + ("" if p["data"] is not None else " Nothing to export."))
    if p["data"] is not None:
        st.download_button(p["label"] + f" · {EXPORT_KINDS[kind][0]}", data=p["data"],
                           file_name=p["name"], mime=p["mime"], key="dl_cache_export")


def _update_cached(selected: list, imported: set, full: bool, add_ext: bool,
                   start=None) -> str:
    """Refresh the selected tickers from Yahoo (`start`: extend the coverage);
    returns a summary message."""
    done, again, current, waiting, failed = [], [], [], [], {}
    skipped = [tk for tk in selected if tk in imported]
    bar = st.progress(0.0, text="Updating...")
    fetched, _job = cs.fetch_many(
        [tk for tk in selected if tk not in imported], force=full, extras=add_ext, start=start,
        progress=lambda n, total, tk: bar.progress(n / total, text=f"Updating... {tk}"))
    for r in fetched:
        tk = r.ticker
        if not r.ok:                                  # also with its stored prices kept
            kind, why = r.error or ("no_data", "")
            failed.setdefault(ui.fail_reason(tk, (kind, why)).rstrip(". "), []).append(tk)
            if kind != "not_attempted":
                cs.note_failure(tk, why or kind.replace("_", " "))
            continue
        cs.note_failure(tk, None)
        info = cs._read_meta(tk).get("info") or {}
        if full or not all(info.get(k) for k in ("name", "type", "currency")):
            cs.refresh_info(tk)             # name, type, currency, sector from Yahoo
        if r.source == "cache":                       # nothing new: there already, or not yet
            late = cs.freshness(tk, cs._read_meta_ro(tk)) in cs.NOT_CURRENT
            (waiting if late else current).append(tk)
        else:
            (again if r.source == "redownloaded" else done).append(tk)
    said = (("Updated", done), ("Downloaded again (the source changed past prices)", again),
            ("Already up to date", current),
            ("The source has no price yet for the last session", waiting),
            ("Skipped (CSV import, not on Yahoo)", skipped),
            *((f"Failed ({why})", tks) for why, tks in failed.items()))
    return " · ".join(f"{k}: {', '.join(v)}" for k, v in said if v) or "Nothing to update."


def usage(tickers) -> dict:
    """{ticker: ["watchlist 'x'", "saved portfolio 'y'", ...]} for the tickers
    used in one of MY watchlists or saved portfolios (removing their history
    keeps them there: they are downloaded again when needed)."""
    from data import watchlists as wl
    from data.saved_portfolios import list_allocations, load_allocation
    out = {t: [f"watchlist '{n}'" for n in ns] for t, ns in wl.using(tickers).items()}
    want = set(tickers)
    for stem in list_allocations():
        try:
            d = load_allocation(stem)
        except Exception:                                            # noqa: BLE001
            continue
        used = set((d.get("settings") or {}).get("mk_assets") or []) | set(d.get("weights") or {})
        for t in used & want:
            out.setdefault(t, []).append(f"saved portfolio '{d.get('name', stem)}'")
    return out


@st.dialog("Remove from my cache")
def confirm_delete_dialog(tickers: list):
    from data import indices
    core = [t for t in tickers if t in set(indices.core_tickers()) | cs.seed_tickers()]
    tickers = [t for t in tickers if t not in core]
    if core:
        st.info("Core data are protected and kept: " + ", ".join(core))
    n = len(tickers)
    imports = [t for t in tickers if cs.is_private(t)]
    if not n:
        if st.button("Close", width="stretch"):
            st.rerun()
        return
    used = usage(tickers)
    if used:
        st.warning("Still used (they stay in the catalog and in these lists; their data "
                   "would have to be downloaded again):  \n" + "  \n".join(
                       f"**{t}** — {', '.join(w)}" for t, w in used.items()))
    st.write(
        f"Remove **{count(n, 'instrument')}** from your cache? Public histories can be added "
        "again at any time from the Catalog."
        + (f" **{count(len(imports), 'CSV import')}** ({', '.join(imports[:10])}"
           + (", …" if len(imports) > 10 else "") + ") "
           + ("is" if len(imports) == 1 else "are") + " **deleted for good**: only your own "
           f"file{'s' if len(imports) != 1 else ''} can bring "
           f"{'them' if len(imports) != 1 else 'it'} back." if imports else "")
        + " Watchlists and saved portfolios are not changed."
    )
    st.code(", ".join(tickers), language=None)
    c1, c2 = st.columns(2)
    if c1.button(":material/delete: Remove", type="primary", width="stretch", key="btn_cache_del_ok"):
        for tk in tickers:
            cs.delete_cached_ticker(tk)
        ui.set_selection("cache", [])
        st.session_state["cache_msg"] = f"Removed {n}: {', '.join(tickers)}"
        st.rerun()
    if c2.button("Cancel", width="stretch", key="btn_cache_del_no"):
        st.rerun()



def _market_data_monitor(overview):
    """Automatic daily update (GitHub Actions, 18:15 and 22:45 Europe/Rome) of the core
    data: last run, next run, outcome, freshness; and "Update my cache now"."""
    from data import market_update as mu
    exp = st.expander(":material/schedule: Market data updates", key="cache_mon_open", on_change="rerun")
    if not exp.open:                    # built only when opened
        return
    with exp:
        s = mu.latest_status()
        stale = int(overview["Stale"].sum()) if "Stale" in overview else 0
        ui.metric_row([
            ("Last successful update (Rome)", ui.fmt_time((s or {}).get("last_success")),
             "Last run with every history updated or already up to date. Last attempt: "
             + ui.fmt_time((s or {}).get("last_attempt")) + " (Europe/Rome)."),
            ("Next scheduled update (Rome)", mu.next_scheduled().strftime(ui.TIME_FMT),
             "The earliest time. GitHub starts the job when it has room, usually within a "
             "few hours."),
            ("Last run status", (s or {}).get("status", "never run")),
            ("Stale histories", f"{stale} of {len(overview)}",
             "Late, or their last update failed: the ones without the session of the last "
             "hours (Update due) or for which the source has no price yet are not counted.")])
        if s:
            failed = s.get("failed") or {}
            st.caption(f"{s.get('origin', '')} · finished {ui.fmt_time(s.get('finished'))} "
                       f"(Rome) · "
                       f"{s.get('duration_s', '—')} s · " + ", ".join(
                           f"{label.lower()} {len(s.get(k) or [])}"
                           for k, label in mu.OUTCOMES.items()))
            if s.get("awaiting"):
                st.caption("Awaiting publication (the source had no price yet for the last "
                           "session): " + ", ".join(s["awaiting"]))
            if failed:
                st.warning("Failed (last valid data kept): " + "; ".join(
                    f"{t} ({why})" for t, why in failed.items()))
        st.caption("**Core data** (exchange rates, risk-free rates, index ETFs): updated twice "
                   "a day by a scheduled GitHub Actions job, independent of this app: once "
                   "after the European close (from 18:15 Europe/Rome) and once after the New "
                   "York close (from 22:45). GitHub starts it when it has room, usually within "
                   "a few hours: until then a core series is *Update due*. Closed markets are "
                   "not requested. **Your "
                   "instruments**: this server has no scheduler and no private persistent "
                   "storage, so they are updated when you press the button below (only those "
                   "with *Auto update* ticked) or *Update* on a selection. On your own "
                   "computer, `tools/update_cache.py` can do it every day with the system "
                   "scheduler. Opening the app never downloads anything.")
        if st.button(":material/sync: Update my cache now", key="btn_market_update",
                     help="Downloads the missing sessions of the core data and of your "
                          "instruments with Auto update ticked (incremental; today's "
                          "incomplete session is never stored; CSV imports are skipped)."):
            bar = st.progress(0.0, text="Updating market data...")
            status = mu.update(mu.tickers_to_update(),
                               progress=lambda f, t: bar.progress(f, text=f"Updating... {t}"))
            mu.write_status(status)
            st.session_state["cache_msg"] = "Update: " + ", ".join(
                f"{label.lower()} {len(status[k])}" for k, label in mu.OUTCOMES.items())
            st.rerun()


def _metrics(overview: pd.DataFrame):
    """My cache in numbers: assets, coverage, last observation, last update,
    freshness, automatic updates, storage (mine vs the server's)."""
    from data import workspace as ws
    cat = overview["Category"]
    personal = overview[cat != "Core"]
    fresh = overview["Freshness"].value_counts()
    ui.metric_row([
        ("Active assets", len(personal),
         (f"Personal {int((cat == 'Personal').sum())} · imported "
          f"{int((cat == 'Imported').sum())}; plus {int((cat == 'Core').sum())} "
          "core series (exchange rates, risk-free rates).")),
        ("Historical coverage",
         f"{personal['Coverage (years)'].median():.1f} y" if len(personal) else "—",
         ("Median years stored per asset (min "
          f"{personal['Coverage (years)'].min() if len(personal) else 0:.1f}, max "
          f"{personal['Coverage (years)'].max() if len(personal) else 0:.1f}).")),
        ("Up to date", f"{int(fresh.get('Up to date', 0))} of {len(overview)}",
         " · ".join(f"{k}: {v}" for k, v in fresh.items())),
        ("Auto update", f"{int(personal['Auto update'].sum())} of {len(personal)}",
         ("Your instruments included in *Update my cache now* (and in "
          "tools/update_cache.py where a scheduler runs it). Not updated in the "
          "background on Streamlit Community Cloud.")),
        ("Last observation",
         pd.Timestamp(overview["To"].max()).strftime(ui.DATE_FMT) if len(overview) else "—"),
        ("Last update",
         ui.fmt_time(overview["Last update"].max())
         if overview["Last update"].notna().any() else "—",
         ("Last time one of these histories was saved (server clock: UTC on "
          "Streamlit Community Cloud).")),
        ("My data", f"{personal['Size (KB)'].sum() / 1024:.1f} MB",
         ("Logical size of your histories (shared ones counted once per user). "
          f"Your private files on the server: {ws.usage_bytes() / 2**20:.2f} MB "
          "(imports, watchlists, portfolios, settings).")),
        ("Server storage", f"{cs.shared_bytes() / 2**20:.1f} MB",
         ("Physical size of the shared public histories, all users together "
          "(one copy per instrument)."))], width=230)


def render():
    st.write("## My cache")
    cache_msg = st.session_state.pop("cache_msg", None)
    overview = cs.cache_overview()
    if cache_msg and overview.empty:
        ui.show_outcome(cache_msg)
    if overview.empty:
        st.info("No history in your cache yet.")
        _backup_block()
        return
    st.caption("Core data (shipped with the app) + the public histories you added (stored "
               "once on the server, shared with other users) + your CSV imports (private). "
               "Your list, labels and preferences are private to you.")
    _metrics(overview)

    # --- Search, sort levels and Excel-style filters, applied at once ----------
    with st.container(border=True):
        t1, t2 = st.columns([4, 1], vertical_alignment="bottom")
        t1.text_input("Search", key="cache_search", label_visibility="collapsed",
                      placeholder="Search ticker or name…")
        t2.button(":material/restart_alt: Reset", key="btn_cache_reset", on_click=_reset_cache_filters,
                  width="stretch", help="Clear search, filters and sort.")
        levels = tt.sort_widget("cache", CACHE_SORT_FIELDS, CACHE_SORT_DEFAULT)
        counts = {"stale": int(overview["Freshness"].isin(cs.NOT_CURRENT).sum()),
                  "no_adj": int((~overview["Adj Close"].astype(bool)).sum()),
                  "errors": int((overview["Error"] != "").sum()),
                  "imported": int(overview["Source"].str.contains(
                      "import", case=False, na=False).sum())}
        st.pills("Show only", list(CACHE_QUICK), key="cache_quick", selection_mode="multi",
                 format_func=lambda k: f"{CACHE_QUICK[k]} · {counts[k]}",
                 help="Not up to date: without the last completed session of its exchange "
                      "(Freshness: Update due, No data yet, Stale or Update failed).")
        n_cf = tt.n_active("cache")
        filt_cols = CACHE_FILTER_COLUMNS + [c for c in IF_ANY if (overview[c] != "").any()]
        with st.expander(":material/filter_alt: Filter by column (as in Excel)"
                         + (f" — {n_cf} active" if n_cf else ""),
                         key="cache_filters_open", on_change="rerun") as section:
            if section.open:
                st.caption("One filter per column, combined (AND): choose values for text "
                           "columns (any of them), a range for numbers and dates, Yes / No "
                           "for the ticks. Empty = no filter.")
                by_col, col_active = tt.column_filters(overview, "cache", filt_cols)
            else:
                by_col, col_active = tt.active_column_filters(overview, "cache", filt_cols)
    view = overview[cache_base_mask(overview) & overview.index.isin(by_col.index)]
    view = tt.apply_sort(view, levels)
    cols = [c for c in CACHE_COLUMNS if c in view.columns
            and (c not in IF_ANY or (view[c] != "").any())]
    active = []
    if (st.session_state.get("cache_search") or "").strip():
        active.append(f"“{st.session_state['cache_search'].strip()}”")
    active += [CACHE_QUICK[k] for k in st.session_state.get("cache_quick") or []]
    active += col_active
    cap_col, list_col = st.columns([3, 1], vertical_alignment="center")
    cap_col.caption(
        f"Showing **{len(view)}** of {len(overview)}"
        + (" · filters: " + ", ".join(active) if active else "")
        + " · sorted by " + ", then ".join(f"{c} {'↑' if a else '↓'}" for c, a in levels))
    list_col.download_button(
        f":material/download: Ticker list ({len(view)})", data=ticker_list_csv(view["Ticker"]),
        file_name="cache_tickers.csv", mime="text/csv", key="dl_ticker_list",
        width="stretch", disabled=view.empty,
        help="CSV with one column: 'Ticker' on the first row, then one ticker per row — "
             "the tickers shown, in this order. It can be uploaded again in Catalog.")
    selected = ui.pick_table(view, overview, "cache", height=360, columns=cols,
                             column_config={
        "From": st.column_config.DateColumn(format="YYYY-MM-DD"),
        "To": st.column_config.DateColumn("To", format="YYYY-MM-DD",
                                          help="Last observation"),
        "Last checked": st.column_config.DatetimeColumn(
            format="YYYY-MM-DD HH:mm", help="Server clock (UTC on Streamlit Community Cloud)"),
        "Last update": st.column_config.DatetimeColumn(
            format="YYYY-MM-DD HH:mm", help="Last time the data were saved (server clock: "
                                            "UTC on Streamlit Community Cloud)"),
        "Auto update": st.column_config.CheckboxColumn(
            help="Included in 'Update my cache now' (core data: the daily job; CSV "
                 "imports: never)"),
        "Size (KB)": st.column_config.NumberColumn(format="%.1f"),
        "Coverage (years)": st.column_config.NumberColumn(format="%.1f"),
        "Stored range": st.column_config.TextColumn(
            help="Coverage requested when the history was downloaded; analyses can use "
                 "any period inside it"),
        "Freshness": st.column_config.TextColumn(
            help="Up to date · Update due (the last session closed less than "
                 f"{cs.AWAIT_HOURS} hours ago) · No data yet (the source was asked and has no "
                 "price for the last session) · Stale (an update is late) · Update failed · "
                 "Range end (custom date range, not updated after it) · Imported"),
        "Missing sessions": st.column_config.TextColumn(
            help=f"Sessions of the last {cs.GAP_DAYS} days for which the source had no price. "
                 f"The updates of the next {cs.OVERLAP_DAYS} days ask for them again."),
        "Adj Close": st.column_config.CheckboxColumn(),
        "Dividends": st.column_config.CheckboxColumn(),
        "Last close": ui.money_col(),
        "Market cap (bn)": st.column_config.NumberColumn(
            format="%.1f", help="Stocks: shares outstanding × last Close, in billions of the "
                                "quote currency (major unit: pence in pounds). Stored with "
                                "the prices; shares of catalog stocks ship with the app"),
        "Market cap date": st.column_config.DateColumn(help="Date of the last Close used"),
        "Rows": st.column_config.NumberColumn(format="%d")})

    with st.expander(":material/edit: My labels: name, type, currency, country, sector and industry",
                     key="cache_labels_open", on_change="rerun") as section:
        if section.open:
            st.caption("Your values override Yahoo's for you only (other users keep Yahoo's) and "
                       "are **never overwritten by updates**. Clear a cell to go back to Yahoo's "
                       "value. Types, currencies and sectors are checked against Yahoo Finance. "
                       "The rows follow the filters above.")
            from data import catalog
            query = st.text_input("Search within filtered labels", key="cache_label_search")
            label_view = catalog.filter_frame(view, query)
            st.caption(f"{count(len(label_view), 'instrument')} in the label editor")
            ui.info_editor(label_view["Ticker"].tolist(), "cache")
    show_euro_note(list(view["Ticker"]), compact=True)
    _actions(selected, overview)
    if cache_msg:
        ui.show_outcome(cache_msg)
    _market_data_monitor(overview)
    _backup_block()
    _, c_clear = st.columns([3, 1])
    if c_clear.button(":material/delete_sweep: Clear my cache", width="stretch", key="btn_cache_wipe",
                      help="Remove every personal and imported history from your cache "
                           "(asks for confirmation); core data are kept."):
        confirm_delete_dialog(list(overview.loc[overview["Category"] != "Core", "Ticker"]))


def _actions(selected: list, overview: pd.DataFrame):
    """Actions on the selected rows."""
    from data import market_update as mu
    n_sel, has_sel = len(selected), bool(selected)
    cat = overview.set_index("Ticker")["Category"]
    personal = [t for t in selected if cat.get(t) == "Personal"]
    imported = set(overview.loc[overview["Category"] == "Imported", "Ticker"])
    with st.container(border=True):
        st.markdown(f"**Selected ({n_sel}):** " + ", ".join(selected) if has_sel else
                    "**No asset selected** — tick the rows in the table.")
        r = ui.flow_row()
        upd = r.button(f":material/sync: Update selected ({n_sel})", disabled=not has_sel,
                          width="content", key="btn_cache_update",
                          help="Missing sessions only (incremental); CSV imports skipped.")
        full_hist = r.button(f":material/history: Download full history ({len(personal)})",
                                disabled=not personal, width="content",
                                key="btn_cache_full",
                                help="Extends the selected personal histories to everything "
                                     "the provider has (euro-area stocks: from 2002).")
        if r.button(f":material/delete: Remove from my cache ({n_sel})", disabled=not has_sel,
                       width="content", key="btn_cache_del_sel"):
            confirm_delete_dialog(selected)
        with r:
            ui.add_to_watchlist(selected, "cache", width="content")

        add_ext = r.checkbox(
            "Download Adj Close & Dividends", value=True, key="cache_upd_ext",
            help="On (default): Update, Download full history and Extend history also "
                 "download Adj Close and Dividends (kept and updated from then on).")
        e = ui.flow_row()
        period = e.selectbox("Extend history to", [p for p in cs.HISTORY_PERIODS
                                                     if p != "1 year"],
                              index=3, key="cache_ext_period", disabled=not personal,
                              width=200,
                              help="Downloads the history again from the earlier start "
                                   "(Adjusted Close stays on one adjustment basis); never "
                                   "truncates. Core data and CSV imports are skipped.")
        ext = e.button(f":material/date_range: Extend history ({len(personal)})", key="btn_cache_extend",
                       disabled=not personal, width="content")
        for on, label in ((True, "Enable auto update"), (False, "Disable auto update")):
            if e.button(f"{label} ({len(personal)})", key=f"btn_cache_auto_{on}",
                        disabled=not personal, width="content",
                            help="Whether 'Update my cache now' includes them (core data "
                                 "are always updated; CSV imports never)."):
                for t in personal:
                    cs.set_auto_update(t, on)
                st.session_state["cache_msg"] = (
                    f"Auto update {'enabled' if on else 'disabled'} for "
                    f"{count(len(personal), 'personal history', 'personal histories')}.")
                st.rerun()
        if ext or full_hist:
            start = cs.FULL if full_hist else cs.history_start(period)
            stt = mu.update(personal, start=start, extras=add_ext)
            st.session_state["cache_msg"] = (
                f"History {'extended to the full history' if full_hist else f'extended to {period}'}"
                f": {len(personal) - len(stt['failed'])} of {len(personal)}"
                + (" (core data and CSV imports skipped)" if len(personal) < n_sel else "")
                + ("; failed: " + ui.failed_text(stt["failed"]) if stt["failed"] else ""))
            st.rerun()

        _export_block(selected, overview)
        with st.expander(":material/settings: Update options"):
            full = st.checkbox("Full re-download on Update", key="cache_upd_full",
                               help="Ignore the stored history and download it again.")
        if upd:
            st.session_state["cache_msg"] = _update_cached(selected, imported, full, add_ext)
            st.rerun()


def _backup_block():
    from data import backup
    exp = st.expander(":material/save: Workspace Backup & Restore", key="cache_bk_open", on_change="rerun")
    if exp.open:
        with exp:
            backup.render()
