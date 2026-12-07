"""Cache tab: MY cache — core data, the shared histories I added, my CSV imports
(search, sort, Excel-style filters), editing of my labels, update, extend,
export, remove, automatic-update preference, add to a watchlist, and the
workspace backup."""
from __future__ import annotations

import io
import zipfile

import pandas as pd
import streamlit as st

import cache_store as cs
import table_tools as tt
import ui
from ui import euro_note_text, info_editor, show_euro_note

CACHE_SORT_FIELDS = ["Ticker", "Category", "Name", "Type", "Sector", "Index", "Currency",
                     "Source", "From", "To", "Rows", "Coverage (years)", "Size (KB)",
                     "Freshness", "Last close", "Last update", "Last checked"]
CACHE_QUICK = {"stale": "Stale", "no_adj": "No Adj Close", "errors": "With errors",
               "imported": "Imported"}
CACHE_SORT_DEFAULT = ["Ticker ↑"]
CACHE_FILTER_COLUMNS = ["Ticker", "Category", "Name", "Type", "Sector", "Exchange", "Country",
                        "Index", "Currency", "Source", "From",
                        "To", "Rows", "Last close", "Adj Close", "Dividends", "Freshness",
                        "Stored range", "Last checked", "Coverage (years)", "Size (KB)",
                        "Auto update"]
CACHE_COLUMNS = ["Ticker", "Category", "Name", "Type", "Sector", "Index", "Currency",
                 "Source", "From", "To", "Coverage (years)", "Stored range", "Freshness",
                 "Last update", "Auto update", "Size (KB)", "Rows", "Last close", "Adj Close",
                 "Dividends", "Exchange", "Country", "Last checked", "Error"]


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
        return cs.export_csv_bytes(tk, extended), f"{tk}.csv", "text/csv", f"⬇️ {tk}.csv"
    if fmt.startswith("ZIP"):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for tk in selected:
                zf.writestr(f"{tk}.csv", cs.export_csv_bytes(tk, extended))
        return (buf.getvalue(), "cache_tickers.zip", "application/zip",
                f"⬇️ ZIP ({len(selected)} files)")
    price_col = "Adj Close" if extended else "Close"
    prices = {}
    for tk in selected:
        f = cs.export_frame(tk, True)
        prices[tk] = f[price_col] if price_col in f else f["Close"]
    prices = pd.DataFrame(prices).sort_index()
    prices.index.name = "Date"
    return (prices.to_csv(date_format="%Y-%m-%d").encode("utf-8"),
            f"cache_{price_col.lower().replace(' ', '_')}_prices.csv", "text/csv",
            f"⬇️ CSV ({len(selected)} tickers)")


def _update_cached(selected: list, imported: set, full: bool, add_ext: bool,
                   start=None) -> str:
    """Refresh the selected tickers from Yahoo (`start`: extend the coverage);
    returns a summary message."""
    done, skipped, failed = [], [], []
    bar = st.progress(0.0, text="Updating...")
    for n, tk in enumerate(selected, start=1):
        if tk in imported:
            skipped.append(tk)
        else:
            try:
                _df, src = cs.get_data(tk, force=full, extras=add_ext, start=start)
                cs.note_failure(tk, None if _df is not None else cs.fetch_error(tk)[1]
                                or cs.fetch_error(tk)[0])
                info = cs._read_meta(tk).get("info") or {}
                if full or not all(info.get(k) for k in ("name", "type", "currency")):
                    cs.refresh_info(tk)             # name, type, currency, sector from Yahoo
                if _df is None:
                    failed.append(tk)
                    if cs.fetch_error(tk)[0] == "rate_limited":
                        failed += [f"{t} (not attempted: Yahoo rate limit, retry later)"
                                   for t in selected[n:]]
                        break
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


def usage(tickers) -> dict:
    """{ticker: ["watchlist 'x'", "saved portfolio 'y'", ...]} for the tickers
    used in one of MY watchlists or saved portfolios (removing their history
    keeps them there: they are downloaded again when needed)."""
    import watchlists as wl
    from analyses import list_allocations, load_allocation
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
    import indices
    core = [t for t in tickers if t in set(indices.core_tickers()) | cs.seed_tickers()]
    tickers = [t for t in tickers if t not in core]
    if core:
        st.info("Core data are protected and kept: " + ", ".join(core))
    n = len(tickers)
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
        f"Remove **{n}** instrument{'s' if n != 1 else ''} from your cache? Public "
        "histories stay on the server for other users and can be added again; **your "
        "CSV imports are deleted** unless you still have the file. Watchlists and saved "
        "portfolios are not changed."
    )
    st.code(", ".join(tickers), language=None)
    c1, c2 = st.columns(2)
    if c1.button("🗑️ Remove", type="primary", width="stretch", key="btn_cache_del_ok"):
        for tk in tickers:
            cs.delete_cached_ticker(tk)
        ui.set_selection("cache", [])
        st.session_state["cache_msg"] = f"Removed {n}: {', '.join(tickers)}"
        st.rerun()
    if c2.button("Cancel", width="stretch", key="btn_cache_del_no"):
        st.rerun()



def _market_data_monitor(overview):
    """Automatic daily update (GitHub Actions, 16:00 and 22:45 Europe/Rome) of the core
    data: last run, next run, outcome, freshness; and "Update my cache now"."""
    import market_update as mu
    exp = st.expander("🕓 Market data updates", key="cache_mon_open", on_change="rerun")
    if not exp.open:                    # built only when opened
        return
    with exp:
        s = mu.latest_status()
        stale = int(overview["Stale"].sum()) if "Stale" in overview else 0
        ui.metric_row([
            ("Last successful update (Rome)", ui.fmt_time((s or {}).get("last_success")),
             "Last run with every history updated or already up to date. Last attempt: "
             + ui.fmt_time((s or {}).get("last_attempt")) + " (Europe/Rome)."),
            ("Next scheduled update (Rome)", mu.next_scheduled().strftime(ui.TIME_FMT)),
            ("Last run status", (s or {}).get("status", "never run")),
            ("Stale histories", f"{stale} of {len(overview)}")])
        if s:
            failed = s.get("failed") or {}
            st.caption(f"{s.get('origin', '')} · finished {ui.fmt_time(s.get('finished'))} "
                       f"(Rome) · "
                       f"{s.get('duration_s', '—')} s · " + ", ".join(
                           f"{label.lower()} {len(s.get(k) or [])}"
                           for k, label in mu.OUTCOMES.items()))
            if s.get("awaiting"):
                st.caption("Awaiting publication (due less than "
                           f"{mu.AWAIT_HOURS} h ago): " + ", ".join(s["awaiting"]))
            if failed:
                st.warning("Failed (last valid data kept): " + "; ".join(
                    f"{t} ({why})" for t, why in failed.items()))
        st.caption("**Core data** (exchange rates, risk-free rates): updated "
                   "every day at 16:00 and 22:45 Europe/Rome (after the European and the New "
                   "York close) by a scheduled GitHub Actions job, "
                   "independent of this app; closed markets are not requested. **Your "
                   "instruments**: this server has no scheduler and no private persistent "
                   "storage, so they are updated when you press the button below (only those "
                   "with *Auto update* ticked) or *Update* on a selection. On your own "
                   "computer, `tools/update_cache.py` can do it every day with the system "
                   "scheduler. Opening the app never downloads anything.")
        if st.button("🔄 Update my cache now", key="btn_market_update",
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
    import workspace as ws
    cat = overview["Category"]
    personal = overview[cat != "Core"]
    shared_mb = sum(p.stat().st_size for p in cs.CACHE_DIR.glob("*.parquet")) / 2**20
    fresh = overview["Freshness"].value_counts()
    ui.metric_row([                                    # counts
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
          "background on Streamlit Community Cloud."))])
    ui.metric_row([                                    # dates and storage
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
        ("Server storage", f"{shared_mb:.1f} MB",
         ("Physical size of the shared public histories, all users together "
          "(one copy per instrument)."))])


def render():
    st.write("### My cache")
    cache_msg = st.session_state.pop("cache_msg", None)
    overview = cs.cache_overview()
    if cache_msg and overview.empty:
        st.success(cache_msg)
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
                      placeholder="🔍 Search ticker or name…")
        t2.button("↺ Reset", key="btn_cache_reset", on_click=_reset_cache_filters,
                  width="stretch", help="Clear search, filters and sort.")
        levels = tt.sort_widget("cache", CACHE_SORT_FIELDS, CACHE_SORT_DEFAULT)
        counts = {"stale": int(overview["Stale"].sum()),
                  "no_adj": int((~overview["Adj Close"].astype(bool)).sum()),
                  "errors": int((overview["Error"] != "").sum()),
                  "imported": int(overview["Source"].str.contains(
                      "import", case=False, na=False).sum())}
        st.pills("Show only", list(CACHE_QUICK), key="cache_quick", selection_mode="multi",
                 format_func=lambda k: f"{CACHE_QUICK[k]} · {counts[k]}",
                 help="Stale: not up to date with the last completed session of its "
                      "exchange (or the last update failed).")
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
    cols = [c for c in CACHE_COLUMNS if c in view.columns
            and (c != "Error" or (view["Error"] != "").any())]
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
        f"⬇️ Ticker list ({len(view)})", data=ticker_list_csv(view["Ticker"]),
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
            help="Up to date · Stale · Update failed · Range end (custom date range, not "
                 "updated after it) · Imported"),
        "Adj Close": st.column_config.CheckboxColumn(),
        "Dividends": st.column_config.CheckboxColumn(),
        "Last close": ui.money_col(),
        "Rows": st.column_config.NumberColumn(format="%d")})

    with st.expander("✏️ My labels: name, type, currency, country, sector and industry"):
        st.caption("Your values override Yahoo's for you only (other users keep Yahoo's) and "
                   "are **never overwritten by updates**. Clear a cell to go back to Yahoo's "
                   "value. Types, currencies and sectors are checked against Yahoo Finance. "
                   "The rows follow the filters above.")
        import catalog
        query = st.text_input("Search within filtered labels", key="cache_label_search")
        label_view = catalog.filter_frame(view, query)
        st.caption(f"{len(label_view)} instruments in the label editor")
        info_editor(label_view["Ticker"].tolist(), "cache")
    show_euro_note(list(view["Ticker"]), compact=True)
    _actions(selected, overview)
    if cache_msg:
        st.success(cache_msg)
    _market_data_monitor(overview)
    _backup_block()
    _, c_clear = st.columns([3, 1])
    if c_clear.button("🧨 Clear my cache", width="stretch", key="btn_cache_wipe",
                      help="Remove every personal and imported history from your cache "
                           "(asks for confirmation); core data are kept."):
        confirm_delete_dialog(list(overview.loc[overview["Category"] != "Core", "Ticker"]))


def _actions(selected: list, overview: pd.DataFrame):
    """Actions on the selected rows."""
    import market_update as mu
    n_sel, has_sel = len(selected), bool(selected)
    cat = overview.set_index("Ticker")["Category"]
    personal = [t for t in selected if cat.get(t) == "Personal"]
    imported = set(overview.loc[overview["Category"] == "Imported", "Ticker"])
    with st.container(border=True):
        st.markdown(f"**Selected ({n_sel}):** " + ", ".join(selected) if has_sel else
                    "**No asset selected** — tick the rows in the table.")
        r = ui.flow_row()
        upd = r.button(f"🔄 Update selected ({n_sel})", disabled=not has_sel,
                          width="content", key="btn_cache_update",
                          help="Missing sessions only (incremental); CSV imports skipped.")
        full_hist = r.button(f"📜 Download full history ({len(personal)})",
                                disabled=not personal, width="content",
                                key="btn_cache_full",
                                help="Extends the selected personal histories to everything "
                                     "the provider has (euro-area stocks: from 2002).")
        if r.button(f"🗑️ Remove from my cache ({n_sel})", disabled=not has_sel,
                       width="content", key="btn_cache_del_sel"):
            confirm_delete_dialog(selected)
        with r:
            ui.add_to_watchlist(selected, "cache", width="content")

        e = ui.flow_row()
        period = e.selectbox("Extend history to", [p for p in cs.HISTORY_PERIODS
                                                     if p != "1 year"],
                              index=3, key="cache_ext_period", disabled=not personal,
                              width=200,
                              help="Downloads the history again from the earlier start "
                                   "(Adjusted Close stays on one adjustment basis); never "
                                   "truncates. Core data and CSV imports are skipped.")
        ext = e.button(f"📏 Extend history ({len(personal)})", key="btn_cache_extend",
                       disabled=not personal, width="content")
        for on, label in ((True, "Enable auto update"), (False, "Disable auto update")):
            if e.button(f"{label} ({len(personal)})", key=f"btn_cache_auto_{on}",
                        disabled=not personal, width="content",
                            help="Whether 'Update my cache now' includes them (core data "
                                 "are always updated; CSV imports never)."):
                for t in personal:
                    cs.set_auto_update(t, on)
                st.session_state["cache_msg"] = (
                    f"Auto update {'enabled' if on else 'disabled'} for {len(personal)} "
                    "personal histories.")
                st.rerun()
        if ext or full_hist:
            start = cs.FULL if full_hist else cs.history_start(period)
            stt = mu.update(personal, start=start)
            st.session_state["cache_msg"] = (
                f"History {'extended to the full history' if full_hist else f'extended to {period}'}"
                f": {len(personal) - len(stt['failed'])} of {len(personal)}"
                + (" (core data and CSV imports skipped)" if len(personal) < n_sel else "")
                + ("; failed: " + "; ".join(f"{t} ({w})" for t, w in stt["failed"].items())
                   if stt["failed"] else ""))
            st.rerun()

        with st.expander("⬇️ Export data / update options"):
            o1, o2 = st.columns(2)
            full = o1.checkbox("Full re-download on Update", key="cache_upd_full",
                               help="Ignore the stored history and download it again.")
            add_ext = o1.checkbox("Add Adj Close & Dividends on Update", value=True,
                                  key="cache_upd_ext")
            extended = o2.checkbox("Export Adj Close & Dividends", value=True,
                                   key="cache_dl_ext")
            price_col = "Adj Close" if extended else "Close"
            fmt = o2.radio("Format (2+ assets)", ["ZIP (one CSV each)",
                                                  f"Single CSV ({price_col})"],
                           key="cache_dl_fmt", disabled=n_sel < 2)
            if has_sel and st.button(f"Prepare export ({n_sel})", key="btn_cache_prep"):
                st.session_state["_cache_export"] = (tuple(selected),) + \
                    _cache_export_payload(selected, extended, fmt)
            prep = st.session_state.get("_cache_export")
            if prep and prep[0] == tuple(selected):          # built on request, not per rerun
                st.download_button(prep[4], data=prep[1], file_name=prep[2], mime=prep[3],
                                   key="dl_cache_export")
        if upd:
            msg = _update_cached(selected, imported, full, add_ext)
            note = euro_note_text(selected)
            st.session_state["cache_msg"] = msg + (f"  \n{note}" if note else "")
            st.rerun()


def _backup_block():
    import backup
    exp = st.expander("💾 Workspace Backup & Restore", key="cache_bk_open", on_change="rerun")
    if exp.open:
        with exp:
            backup.render()
