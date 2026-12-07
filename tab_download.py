"""Catalog tab: tickers from Yahoo Finance (typed or from a CSV list)
and the CSV import of histories not on Yahoo."""
from __future__ import annotations

import contextlib
import time

import pandas as pd
import streamlit as st

import cache_store as cs
import catalog
import ui
from csv_import import (
    detect_csv_extras,
    import_history_csv,
    parse_ticker_list,
    ticker_from_filename,
)
from ui import (
    FAIL_REASONS,
    edit_df,
    fail_reason,
    info_editor,
    render_download_summary,
    show_ticker,
)

KB_PER_YEAR = 7.0     # ZSTD-3 Parquet + metadata per instrument-year (measured ~9.8 with Snappy)


def fx_needs(currencies) -> dict:
    """{currency of the selection: [analysis currencies it cannot be converted
    to with the exchange rates in the cache]}. Only the core FX series are read."""
    import frontier as fr
    import fx
    out = {}
    for c in sorted({fx.major_currency(c)[0] for c in currencies if c} - {None}):
        out[c] = [b for b in fx.BASE_CURRENCIES
                  if b != c and fx.resolve_rate(c, b, fr.cache_rate)[0] is None]
    return out


def _catalog_block(start, end, period: str, search_text=None):
    """Browse the catalog (metadata only), select instruments, add them to my
    cache (from the shared storage when possible, else downloaded) or to a
    watchlist."""
    from ui import PICK_FILTERS, pick
    cat = catalog.with_status(start=start, end=end).rename(columns={"Type": "Asset class"})
    filters = tuple("Asset class" if f == "Type" else f for f in PICK_FILTERS)
    picked = pick(cat, "cat", filters=filters, search_text=search_text)
    need = []
    if picked:
        info = cat.set_index("Ticker").loc[picked]
        need = [t for t in picked if catalog.needs_download(t, info.at[t, "Cache"])]
        mine = [t for t in picked if info.at[t, "Cache"] in catalog.MINE]
        more = [t for t in picked if info.at[t, "Cache"] == "More history needed"]
        shared = [t for t in picked if info.at[t, "Cache"] == "Available (shared)"
                  and t not in need]
        yrs = (cs.HISTORY_PERIODS.get(period) or 25) if period in cs.HISTORY_PERIODS else (
            ((end or pd.Timestamp.today()) - start).days / 365.25 if start is not None else 10)
        needs = {c: b for c, b in fx_needs(info["Currency"]).items() if b}
        st.caption(
            f"**{len(picked)}** selected · {len(mine)} already in my cache · "
            + (f"{len(more)} in my cache with a shorter history (extended) · " if more else "")
            + f"{len(shared)} from the shared storage (no download) · **{len(need)} network "
            f"request{'s' if len(need) != 1 else ''}** ({period}, ≈ "
            f"{len(need) * yrs * KB_PER_YEAR / 1024:.1f} MB)"
            + (" · no exchange rate in the cache for: "
               + "; ".join(f"{c} → {', '.join(b)}" for c, b in needs.items())
               + " (download the pair, e.g. " + next(
                   f"{c}{b[0]}=X" for c, b in needs.items()) + ", if you analyse in "
               "those currencies)" if needs else " · exchange rates: available"))
    return picked, need


LABEL_COLUMNS = ("Name", "Type", "Currency", "Country", "Sector", "Industry")


def _label_config():
    return {
        "Type": st.column_config.SelectboxColumn("Type", options=cs.ASSET_TYPES),
        "Currency": st.column_config.SelectboxColumn("Currency", options=cs.CURRENCY_CHOICES),
        "Sector": st.column_config.SelectboxColumn("Sector", options=cs.YF_SECTORS),
    }


def _label_changes(row, original):
    changes = {}
    for column in LABEL_COLUMNS:
        field = column.lower()
        value = row[column].strip() if isinstance(row[column], str) else ""
        if value != original.get(column, ""):
            valid, reason = cs.validate_info(row["Ticker"], field, value)
            if not valid:
                raise ValueError(reason)
            changes[field] = value
    return changes


def _preview_labels(batch, key):
    drafts = {}
    original = {}
    if batch and st.checkbox("Edit my labels before loading", key=f"{key}_edit_labels"):
        known = catalog.load().set_index("Ticker")
        for ticker in batch:
            info = cs.asset_info(ticker)
            original[ticker] = {c: info.get(c.lower()) or
                                (known.at[ticker, c] if ticker in known.index else "")
                                for c in LABEL_COLUMNS}
        frame = pd.DataFrame([{"Ticker": t, **original[t]} for t in batch])
        draft = edit_df(frame, hide_index=True, width="stretch", disabled=["Ticker"],
                        column_config=_label_config(), key=f"{key}_labels_{hash(tuple(batch))}")
        drafts = {r["Ticker"]: r for r in draft.to_dict("records")}
    return original, drafts


def render():
    from ui import add_to_watchlist, coverage_input
    with st.expander("📚 Asset catalog — browse, select, add to my cache", expanded=True):
        c1, c2 = st.columns([1, 1])
        search = c1.text_input("Search ticker or name", key="cat_text")
        with c2:
            period, start, end = coverage_input("cat_cov")
        picked, need = _catalog_block(start, end, period, search_text=search)
        st.checkbox(
            "Show charts and detailed information after download/import", value=False,
            key="cat_show_details",
            help="Off (default, fastest): the instruments are only downloaded or imported, "
                 "checked and saved, then a compact summary is shown (no history is read "
                 "back, no chart is built). On: last-day table and, per instrument, charts "
                 "and details (each built only when you open it). Applies to *Add to my "
                 "cache*, *Load* and the CSV import; charts stay available in the Cache "
                 "tab.")
        catalog_labels = _preview_labels(picked, "catalog")
        p1, p2 = st.columns([1, 1], vertical_alignment="bottom")
        if p1.button(f"Add to my cache ({len(picked)})", key="btn_cat_dl",
                     type="primary", disabled=not picked or start is None, width="stretch",
                     help="Instruments already on the server with enough history are "
                          "added without downloading; the others are downloaded (batch, "
                          "with Yahoo rate-limit pauses)."):
            st.session_state["_cat_load"] = picked
        with p2:
            add_to_watchlist(picked, "cat")
    # Left: tickers typed · right: a CSV list of tickers; options and Load below
    with st.container(border=True):
        c_txt, c_csv = st.columns(2, gap="medium")
        ticker_text = c_txt.text_area(
            "Add custom ticker(s) — any Yahoo Finance symbol, also outside the catalog",
            key="multi_text", height=128,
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
            file_tickers, file_invalid = parse_ticker_list(list_file.getvalue())
            c_csv.caption(f"From the file: **{len(file_tickers)}** tickers"
                          + (f" ({', '.join(file_tickers[:15])}"
                             + (", …" if len(file_tickers) > 15 else "") + ")"
                             if file_tickers else "")
                          + (f" · {len(file_invalid)} not valid" if file_invalid else ""))
            # the file's tickers are simply appended to the typed text
            ticker_text = "\n".join([ticker_text] + file_tickers + file_invalid)
        batch, _ = cs.normalize_tickers(ticker_text)
        original, drafts = _preview_labels(batch, "custom")
        ck = ui.flow_row("medium")
        want_ext = ck.checkbox(
            "Also download Adj Close & Dividends", value=True, key="single_ext",
            help="Base data are OHLCV. With this ticked, Adj Close (adjusted for "
                 "splits and dividends) and the Dividends paid are downloaded too, "
                 "and kept in the cache and updated from then on.",
        )
        force = ck.checkbox(
            "Force refresh (ignore cache)", value=False, key="single_force",
            help="Off (default): the cache is used and only missing days are downloaded. "
                 "On: the whole history of these tickers is downloaded again (imported "
                 "CSVs excepted).")
        load_clicked = ck.button("Load", key="btn_single", type="primary",
                                 width="content", disabled=start is None)
    cat_load = st.session_state.pop("_cat_load", None)
    if cat_load:
        load_clicked, ticker_text = True, " ".join(cat_load)
        original, drafts = catalog_labels
    if load_clicked and ticker_text.strip():
        tickers_in, invalid = cs.normalize_tickers(ticker_text)
        results = []                                      # (ticker, source)
        failed = [(t, FAIL_REASONS["invalid"]) for t in invalid]   # (ticker, why)
        t0 = time.perf_counter()
        bar = st.progress(0.0) if len(tickers_in) > 1 else None
        hints = catalog.bulk_download_info(tickers_in)
        for n, ticker in enumerate(tickers_in, start=1):
            # only data here: no chart, table or statistic between two downloads,
            # and no history kept in memory after it is saved
            if bar is not None:
                bar.progress((n - 1) / len(tickers_in), text=f"{n}/{len(tickers_in)} {ticker}")
            try:
                changes = (_label_changes(drafts[ticker], original[ticker])
                           if ticker in drafts else {})
            except ValueError as e:                  # a label Yahoo does not use: not loaded
                failed.append((ticker, f"invalid label: {e}"))
                continue
            try:
                spin = (st.spinner(f"Fetching data for {ticker}...") if bar is None
                        else contextlib.nullcontext())
                with spin:
                    df, source = cs.get_data(ticker, force=force, extras=want_ext,
                                             start=start, end=end, info_hint=hints.get(ticker),
                                             private_labels=changes)
                ok = df is not None
            except Exception as e:
                failed.append((ticker, f"download error: {e}"))
                ok, source = False, None
            df = None
            if ok:
                results.append((ticker, source))
            elif source is not None:
                failed.append((ticker, fail_reason(ticker)))
                if cs.fetch_error(ticker)[0] == "rate_limited":   # still blocked after waiting
                    failed += [(t, "not attempted: Yahoo rate limit — load them again in a "
                                   "few minutes (the ones loaded are kept)")
                               for t in tickers_in[n:]]
                    break
        if bar is not None:
            bar.empty()
        # kept across reruns, so ticking boxes or downloading keeps the view
        st.session_state["single_results"] = results
        st.session_state["single_failed"] = failed
        st.session_state["single_time"] = time.perf_counter() - t0

    _failed = st.session_state.get("single_failed", [])
    if not st.session_state.get("cat_show_details", False):
        _compact_summary(st.session_state.get("single_results", []), _failed,
                         st.session_state.get("single_time"))
        return _render_csv_import(want_ext)

    _results = [(t, s_) for t, s_ in st.session_state.get("single_results", [])]
    have = set(cs.cached_tickers())            # file names only: no history read
    _loaded = [(t, None, "imported" if cs.is_private(t) else src)   # (ticker, lazy, source)
               for t, src in _results if t in have]

    if len(_loaded) + len(_failed) > 1:
        render_download_summary(_loaded, _failed, want_ext, key="single")
    else:
        for t, why in _failed:
            st.error(f"**{t}**: {why}")
        for t, _, src in _loaded:              # one instrument: shown in full
            df = cs.load_cache(t)[0]
            if df is not None:
                show_ticker(t, df, src, extended=want_ext, key="single")
    if _loaded:
        with st.expander("✏️ Set name, type, currency or sector by hand (optional)"):
            st.caption("By default they come from Yahoo Finance. Values you set here are "
                       "checked against Yahoo Finance, override Yahoo's and are never "
                       "overwritten by updates (also editable later in the Cache tab).")
            info_editor([t for t, _, _ in _loaded], "dl")

    _render_csv_import(want_ext)


def _compact_summary(results: list, failed: list, seconds):
    """The summary of a download without details: counts and time only (no
    history read, no chart, table or statistic)."""
    if not results and not failed:
        return
    already = sum(1 for _, src in results if src == "cache")
    ui.metric_row([("Successfully downloaded", len(results) - already),
                   ("Already available", already),
                   ("Failed downloads", len(failed)),
                   ("Total execution time", f"{seconds:.1f} s" if seconds is not None else "—")])
    if failed:
        st.caption(" · ".join(f"**{t}**: {why}" for t, why in failed))


def _render_csv_import(want_ext: bool):
    """Fallback: import histories from CSV for instruments not on Yahoo Finance."""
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
                             "Adj Close": has_a, "Dividends": has_d, **dict.fromkeys(LABEL_COLUMNS, "")})
            plan = edit_df(
                pd.DataFrame(rows), hide_index=True, width="stretch",
                disabled=["File"],
                key="imp_plan_" + "_".join(f.file_id for f in imp_files),
                column_config={
                    **_label_config(),
                    "Ticker": st.column_config.TextColumn(
                        help="Name to save it as (letters, digits and . - ^ = &). A name "
                             "already in my cache is kept unless *Replace* is ticked."),
                    "Adj Close": st.column_config.CheckboxColumn(
                        help="The file has an Adj Close column (Adj Close / Adj Price)"),
                    "Dividends": st.column_config.CheckboxColumn(
                        help="The file has a Dividends column"),
                },
            )
            st.caption("Ticked = the file has that column (pre-ticked when found in "
                       "the header); unticked = the column, if any, is ignored.")
            replace = st.checkbox("Replace an instrument of my cache with the same ticker",
                                  value=False, key="imp_replace",
                                  help="Off (default): a ticker already in my cache (a "
                                       "previous import or a downloaded history) is not "
                                       "overwritten; choose another name, e.g. 'X-CSV'.")
            if st.button(f"Import {len(imp_files)} file(s) into cache", key="btn_import",
                         type="primary"):
                loaded, failed = [], []
                t0 = time.perf_counter()
                import workspace as ws
                mine = set(cs.private_tickers()) | set(ws.assets())
                by_name = {f.name: f for f in imp_files}
                seen = set()
                for _, row in plan.iterrows():
                    tk = str(row["Ticker"] or "").strip().upper()
                    fname = row["File"]
                    if not tk or not cs.is_valid_ticker(tk):
                        failed.append((fname, f"invalid ticker name '{tk}' (use letters, "
                                              "digits and . - ^ = &)"))
                        continue
                    if tk in seen:
                        failed.append((fname, f"ticker '{tk}' used twice in this import"))
                        continue
                    seen.add(tk)
                    if tk in mine and not replace:
                        failed.append((fname, (f"'{tk}' is already in my cache: not "
                                               "replaced (tick Replace, or import it "
                                               "under another name)")))
                        continue
                    try:
                        fobj = by_name[fname]
                        fobj.seek(0)
                        hist = import_history_csv(fobj, has_adj=bool(row["Adj Close"]),
                                                  has_div=bool(row["Dividends"]))
                        if hist.empty:
                            failed.append((fname, "no valid rows found"))
                            continue
                        changes = _label_changes({**row.to_dict(), "Ticker": tk}, {})
                        with ws.user_lock():
                            cs.save_imported(tk, hist)
                            if changes:
                                cs.set_user_info(tk, **changes)
                        loaded.append(tk)
                    except ValueError as e:
                        failed.append((fname, str(e)))
                    except Exception as e:
                        failed.append((fname, f"unexpected error: {e}"))
                # kept across reruns, like the Yahoo download summary
                st.session_state["imp_results"] = loaded
                st.session_state["imp_failed"] = failed
                st.session_state["imp_time"] = time.perf_counter() - t0

        imp_failed = st.session_state.get("imp_failed", [])
        if not st.session_state.get("cat_show_details", False):
            # fast path: no history read back, no chart (metadata only)
            imp_ok = st.session_state.get("imp_results", [])
            if imp_ok or imp_failed:
                ui.metric_row([("Imported", len(imp_ok)), ("Failed", len(imp_failed)),
                               ("Total execution time",
                                f"{st.session_state.get('imp_time') or 0:.1f} s")])
                if imp_failed:
                    st.caption(" · ".join(f"**{f}**: {why}" for f, why in imp_failed))
            if imp_ok:
                st.write("**Name, type, currency and sector of the imported files**")
                st.caption("Not on Yahoo Finance, so set them here (the currency is needed "
                           "for the currency conversion in the Markowitz tab).")
                info_editor(imp_ok, "imp")
            return
        have = set(cs.cached_tickers())
        imp_loaded = [(t, None, "imported") for t in st.session_state.get("imp_results", [])
                      if t in have]
        if len(imp_loaded) + len(imp_failed) > 1:
            render_download_summary(imp_loaded, imp_failed, want_ext, key="imp",
                                    imported=True)
        else:
            for fname, why in imp_failed:
                st.error(f"**{fname}**: {why}")
            for t, _, src in imp_loaded:                  # one file: shown in full
                df = cs.load_cache(t)[0]
                if df is None:
                    continue
                st.success(f"Imported '{t}' — {len(df)} rows, "
                           f"{df.index.min().date()} → {df.index.max().date()}.")
                show_ticker(t, df, src, extended=want_ext, key="imp")
        if imp_loaded:
            st.write("**Name, type, currency and sector of the imported files**")
            st.caption("Not on Yahoo Finance, so set them here (the currency is needed for "
                       "the currency conversion in the Markowitz tab).")
            info_editor([t for t, _, _ in imp_loaded], "imp")
