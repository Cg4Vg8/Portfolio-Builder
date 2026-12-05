"""Cache tab: the stored histories (search, sort, Excel-style filters), editing of
name / type / currency / sector, update, export and delete."""
from __future__ import annotations

import io
import zipfile

import pandas as pd
import streamlit as st

import cache_store as cs
import table_tools as tt
from ui import autofit_columns, euro_note_text, info_editor, show_df, show_euro_note


def _reset_portfolio_state():
    """Drop computed portfolio data so it is not built on deleted tickers."""
    for k in [k for k in st.session_state if k.startswith("pf_")]:
        del st.session_state[k]


CACHE_SORT_FIELDS = ["Ticker", "Category", "Name", "Type", "Sector", "Index", "Currency",
                     "Source", "From", "To", "Rows", "Coverage (years)", "Size (KB)",
                     "Last close", "Last update", "Last checked"]
CACHE_QUICK = {"stale": "Stale", "no_adj": "No Adj Close", "errors": "With errors",
               "imported": "Imported"}
CACHE_SORT_DEFAULT = ["Ticker ↑"]
CACHE_FILTER_COLUMNS = ["Ticker", "Category", "Name", "Type", "Sector", "Exchange", "Country",
                        "Index", "Currency", "Source", "From",
                        "To", "Rows", "Last close", "Adj Close", "Dividends", "Stale",
                        "Last checked", "Coverage (years)", "Size (KB)", "Auto update"]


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


def _update_cached(selected: list, imported: set, full: bool, add_ext: bool) -> str:
    """Refresh the selected tickers from Yahoo; returns a summary message."""
    done, skipped, failed = [], [], []
    bar = st.progress(0.0, text="Updating...")
    for n, tk in enumerate(selected, start=1):
        if tk in imported:
            skipped.append(tk)
        else:
            try:
                _df, src = cs.get_data(tk, force=full, extras=add_ext)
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
    used in a watchlist or a saved analysis (deleting their history keeps them
    there: they are downloaded again when needed)."""
    import watchlists as wl
    from analyses import list_allocations, load_allocation
    out = {t: [f"watchlist '{n}'" for n in ns] for t, ns in wl.using(tickers).items()}
    want = set(tickers)
    for stem in list_allocations():
        d = load_allocation(stem)
        used = set((d.get("settings") or {}).get("mk_assets") or []) | set(d.get("weights") or {})
        for t in used & want:
            out.setdefault(t, []).append(f"saved portfolio '{d.get('name', stem)}'")
    return out


@st.dialog("Confirm deletion")
def confirm_delete_dialog(tickers: list):
    import indices
    core = [t for t in tickers if t in set(indices.core_tickers())]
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
        f"Delete **{n}** ticker{'s' if n != 1 else ''} from the cache? "
        "Yahoo tickers can be downloaded again; **CSV-imported histories are lost** "
        "unless you still have the file."
    )
    st.code(", ".join(tickers), language=None)
    c1, c2 = st.columns(2)
    if c1.button("🗑️ Delete", type="primary", width="stretch"):
        for tk in tickers:
            cs.delete_cached_ticker(tk)
        _reset_portfolio_state()
        st.session_state["cache_msg"] = f"Deleted {n} ticker(s): {', '.join(tickers)}"
        st.session_state.pop("cache_table", None)
        tt.reset_filters("cache")
        st.rerun()
    if c2.button("Cancel", width="stretch"):
        st.rerun()



def _market_data_monitor(overview):
    """Automatic daily update (GitHub Actions, 16:00 Europe/Rome): last run,
    next run, outcome, freshness; and the manual "Update market data now"."""
    import market_update as mu
    exp = st.expander("🕓 Market data updates", key="cache_mon_open", on_change="rerun")
    if not exp.open:                    # built only when opened
        return
    with exp:
        s = mu.latest_status()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Last successful update",
                  ((s or {}).get("last_success") or "—")[:16].replace("T", " "),
                  help="Last run with every history updated or already up to date. "
                       "Last attempt: " + ((s or {}).get("last_attempt") or "—")[:16])
        c2.metric("Next scheduled update",
                  mu.next_scheduled().strftime("%Y-%m-%d %H:%M") + " (Rome)")
        c3.metric("Last run status", (s or {}).get("status", "never run"))
        stale = int(overview["Stale"].sum()) if "Stale" in overview else 0
        c4.metric("Stale histories", f"{stale} of {len(overview)}")
        if s:
            failed = s.get("failed") or {}
            st.caption(f"{s.get('origin', '')} · finished {s.get('finished', '—')} · "
                       f"{s.get('duration_s', '—')} s · updated {len(s.get('updated', []))}, "
                       f"up to date {len(s.get('unchanged', []))}, "
                       f"stale {len(s.get('stale', []))}, failed {len(failed)}")
            if failed:
                st.warning("Failed (last valid data kept): " + "; ".join(
                    f"{t} ({why})" for t, why in failed.items()))
        st.caption("Every day at 16:00 Europe/Rome a scheduled job brings the shipped "
                   "histories (indices, exchange rates, risk-free rates, and the symbols of "
                   "seed/extra_tickers.txt) up to the last completed session; markets that "
                   "are closed are not requested. Opening the app never downloads anything.")
        if st.button("🔄 Update market data now", key="btn_market_update",
                     help="Download the missing sessions of the shipped histories and of "
                          "the instruments you added now (incremental; today's incomplete "
                          "session is never stored; CSV imports are left as they are)."):
            bar = st.progress(0.0, text="Updating market data...")
            status = mu.update(mu.tickers_to_update(),
                               progress=lambda f, t: bar.progress(f, text=f"Updating... {t}"))
            mu.write_status(status)
            st.session_state["cache_msg"] = (
                f"Market data: {len(status['updated'])} updated, "
                f"{len(status['unchanged'])} unchanged, {len(status['failed'])} failed.")
            st.rerun()


def render():
    st.write("### Histories saved in cache")
    # result of the last update / delete: shown below the actions box
    cache_msg = st.session_state.pop("cache_msg", None)
    overview = cs.cache_overview()
    if cache_msg and overview.empty:          # e.g. cache just cleared: no actions box
        st.success(cache_msg)
    if overview.empty:
        st.info("No history saved in cache yet.")
    else:
        st.write(f"There are **{len(overview)}** histories in `{cs.CACHE_DIR}` and the "
                 "read-only `seed/` (core data).")
        cat = overview["Category"]
        m = st.columns(7)
        for col, (lbl, val) in zip(m, [
                ("Total cached", len(overview)), ("Core", int((cat == "Core").sum())),
                ("Downloaded", int((cat == "Downloaded").sum())),
                ("Imported", int((cat == "Imported").sum())),
                ("Total size", f"{overview['Size (KB)'].sum() / 1024:.1f} MB"),
                ("Stale", int(overview["Stale"].sum())),
                ("Auto-updated", f"{overview['Auto update'].mean():.0%}")]):
            col.metric(lbl, val)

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
        # Catalog tab accepts as a CSV list
        list_col.download_button(
            f"⬇️ Ticker list ({len(view)})", data=ticker_list_csv(view["Ticker"]),
            file_name="cache_tickers.csv", mime="text/csv", key="dl_ticker_list",
            width="stretch", disabled=view.empty,
            help="CSV with one column: 'Ticker' on the first row, then one ticker per "
                 "row — the tickers shown (search and filters applied), in this order. "
                 "It can be uploaded again in Catalog.")
        event = show_df(
            view, hide_index=True, width="stretch",
            on_select="rerun", selection_mode="multi-row", key="cache_table",
            column_config=autofit_columns(view, index=False, config={
                "From": st.column_config.DateColumn(format="YYYY-MM-DD"),
                "To": st.column_config.DateColumn(format="YYYY-MM-DD"),
                "Last checked": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm"),
                "Last update": st.column_config.DatetimeColumn(
                    format="YYYY-MM-DD HH:mm", help="Last time the data were saved (UTC)"),
                "Auto update": st.column_config.CheckboxColumn(
                    help="Updated by the daily job (core data always, CSV imports never)"),
                "Size (KB)": st.column_config.NumberColumn(format="%.1f"),
                "Coverage (years)": st.column_config.NumberColumn(format="%.1f"),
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
        s1, s2, _ = st.columns([1.3, 1, 2.5])
        if s1.checkbox(f"Select all filtered ({len(view)})", key="cache_all"):
            selected = list(view["Ticker"])
        if s2.button("Clear selection", key="btn_cache_clear_sel"):
            st.session_state.pop("cache_table", None)
            st.session_state["cache_all"] = False
            st.rerun()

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
                width="stretch", key="btn_cache_update")
            if has_sel:
                data, fname, mime, label = _cache_export_payload(selected, extended, fmt)
            else:
                data, fname, mime, label = b"", "cache.csv", "text/csv", "⬇️ Download"
            b_dl.download_button(
                label, data=data, file_name=fname, mime=mime, disabled=not has_sel,
                width="stretch", key="btn_cache_dl")
            if b_del.button(f"🗑️ Delete ({n_sel})", disabled=not has_sel,
                            width="stretch", key="btn_cache_del_sel"):
                confirm_delete_dialog(selected)

            no_ext = [tk for tk in selected
                      if not overview.set_index("Ticker").at[tk, "Adj Close"]]
            if extended and no_ext:
                st.caption("ℹ️ Without Adj Close & Dividends in the cache (exported as "
                           "OHLCV" + (", Close in the single CSV" if n_sel > 1 else "")
                           + "): " + ", ".join(no_ext))

            if has_sel:
                show_euro_note(selected, compact=True)

            e1, e2, e3, e4 = st.columns([1, 1, 1, 1], vertical_alignment="bottom")
            period = e1.selectbox("Extend to", [p for p in cs.HISTORY_PERIODS if p != "1 year"],
                                  index=3, key="cache_ext_period", disabled=not has_sel,
                                  help="Downloads the history again from the earlier start "
                                       "(Adjusted Close stays on one adjustment basis); "
                                       "never truncates. CSV imports are skipped.")
            if e2.button(f"📏 Extend history ({n_sel})", key="btn_cache_extend",
                         disabled=not has_sel, width="stretch"):
                import market_update as mu
                todo = [t for t in selected if t not in set(
                    overview.loc[overview["Category"] != "Downloaded", "Ticker"])]
                stt = mu.update(todo, start=cs.history_start(period))
                st.session_state["cache_msg"] = (
                    f"History extended to {period}: {len(todo) - len(stt['failed'])} of "
                    f"{len(todo)}" + (" (core data and CSV imports skipped)"
                                      if len(todo) < n_sel else ""))
                st.rerun()
            for place, on, label in ((e3, True, "Enable automatic updates"),
                                     (e4, False, "Disable automatic updates")):
                if place.button(f"{label} ({n_sel})", key=f"btn_cache_auto_{on}",
                                disabled=not has_sel, width="stretch",
                                help="Daily update at 16:00 Europe/Rome (core data always; "
                                     "CSV imports never)."):
                    done = [t for t in selected if t in set(
                        overview.loc[overview["Category"] == "Downloaded", "Ticker"])]
                    for t in done:
                        cs.set_auto_update(t, on)
                    st.session_state["cache_msg"] = (
                        f"Automatic updates {'enabled' if on else 'disabled'} for {len(done)} "
                        "downloaded histories (core data are always updated, CSV imports "
                        "never).")
                    st.rerun()

            if upd_clicked:
                imported = set(overview.loc[overview["Source"] == "CSV import", "Ticker"])
                _msg = _update_cached(selected, imported, full, add_ext)
                _note = euro_note_text(selected)
                st.session_state["cache_msg"] = _msg + (f"  \n{_note}" if _note else "")
                st.rerun()
        if cache_msg:
            st.success(cache_msg)

        _market_data_monitor(overview)
        # --- Whole cache (kept apart from the per-selection actions) ----------
        _, c_clear = st.columns([3, 1])
        if c_clear.button("🧨 Clear entire cache", width="stretch",
                          key="btn_cache_clear",
                          help="Delete every downloaded or imported history (asks for "
                               "confirmation); core data are kept."):
            confirm_delete_dialog(list(overview["Ticker"]))
