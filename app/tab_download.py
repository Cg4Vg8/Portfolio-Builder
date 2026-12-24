"""Catalog tab: tickers from Yahoo Finance (typed or from a CSV list)
and the CSV import of histories not on Yahoo."""
from __future__ import annotations

import contextlib
import logging
import time

import pandas as pd
import streamlit as st

from app import ui
from app.ui import (
    FAIL_REASONS,
    edit_df,
    fail_reason,
    info_editor,
    render_download_summary,
    show_ticker,
)
from data import app_logging as al
from data import cache_store as cs
from data import catalog
from data.csv_import import (
    detect_csv_extras,
    parse_ticker_list,
    read_history_csv,
    ticker_from_filename,
)

_LOG = al.get("download")

KB_PER_YEAR = 7.0     # ZSTD-3 Parquet + metadata per instrument-year (measured ~9.8 with Snappy)


@cs.cached_table
def fx_needs(currencies: list) -> dict:
    """{currency of the selection: [analysis currencies it cannot be converted
    to with the exchange rates in the cache]}. Only the core FX series are read, and
    remembered until the stored data change."""
    from engine import frontier as fr
    from engine import fx
    out = {}
    for c in sorted({fx.major_currency(c)[0] for c in currencies if c} - {None}):
        out[c] = [b for b in fx.BASE_CURRENCIES
                  if b != c and fx.resolve_rate(c, b, fr.cache_rate)[0] is None]
    return out


def _catalog_block(start, end, period: str, search_text=None):
    """Browse the catalog (metadata only), select instruments, add them to my
    cache (from the shared storage when possible, else downloaded) or to a
    watchlist."""
    from app.ui import PICK_FILTERS, pick
    cat = catalog.with_status(start=start, end=end).rename(columns={"Type": "Asset class"})
    filters = tuple("Asset class" if f == "Type" else f for f in PICK_FILTERS)
    picked = pick(cat, "cat", filters=filters, search_text=search_text, start_full=True)
    need = []
    if picked:
        state = dict(zip(cat["Ticker"], cat["Cache"]))
        need = catalog.to_download(picked, state)
        asked = set(need)
        mine = [t for t in picked if state[t] in catalog.MINE]
        more = [t for t in picked if state[t] == "More history needed"]
        shared = [t for t in picked if state[t] == "Available (shared)" and t not in asked]
        yrs = (cs.HISTORY_PERIODS.get(period) or 25) if period in cs.HISTORY_PERIODS else (
            ((end or pd.Timestamp.today()) - start).days / 365.25 if start is not None else 10)
        needs = {c: b for c, b in fx_needs(
            sorted(set(cat.loc[cat["Ticker"].isin(picked), "Currency"].dropna()))).items() if b}
        # a history already long enough only lacks its latest sessions
        full = [t for t in need if state[t] in catalog.WHOLE_HISTORY]
        what = ([f"{period}, ≈ {len(full) * yrs * KB_PER_YEAR / 1024:.1f} MB"] if full else []) \
            + ([f"{len(need) - len(full)} for the latest sessions only"]
               if len(need) > len(full) else [])
        st.caption(
            f"**{len(picked)}** selected · {len(mine)} already in my cache · "
            + (f"{len(more)} in my cache with a shorter history (extended) · " if more else "")
            + f"{len(shared)} from the shared storage (no download) · **{len(need)} network "
            f"request{'s' if len(need) != 1 else ''}**" + (f" ({'; '.join(what)})" if what else "")
            + (" · no exchange rate in the cache for: "
               + "; ".join(f"{c} → {', '.join(b)}" for c, b in needs.items())
               + " (download the pair, e.g. " + next(
                   f"{c}{b[0]}=X" for c, b in needs.items()) + ", if you analyse in "
               "those currencies)" if needs else " · exchange rates: available"))
    return picked, need


def render():
    from app.ui import add_to_watchlist, coverage_input
    with st.expander(":material/list_alt: Asset catalog — browse, select, add to my cache", expanded=True):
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
        st.checkbox(
            "Download Adj Close & Dividends", value=True, key="cat_ext",
            help="On (default): Add to my cache also downloads Adj Close (adjusted for "
                 "splits and dividends) and the Dividends paid, kept and updated from then "
                 "on. Off: OHLCV only.")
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
        file_tickers, file_invalid = [], []
        if list_file is not None:
            file_tickers, file_invalid = parse_ticker_list(list_file.getvalue())
            c_csv.caption(f"From the file: **{len(file_tickers)}** "
                          f"ticker{'s' if len(file_tickers) != 1 else ''}"
                          + (f" ({', '.join(file_tickers[:15])}"
                             + (", …" if len(file_tickers) > 15 else "") + ")"
                             if file_tickers else "")
                          + (f" · {len(file_invalid)} not valid ("
                             + ", ".join(f"'{t[:25]}'" for t in file_invalid[:5])
                             + (", …" if len(file_invalid) > 5 else "") + ")"
                             if file_invalid else ""))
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
        file_tickers, file_invalid = [], []
        want_ext = bool(st.session_state.get("cat_ext", True))   # the catalog's own option
    if load_clicked and (ticker_text.strip() or file_tickers or file_invalid):
        tickers_in, invalid = cs.normalize_tickers(ticker_text)
        tickers_in = list(dict.fromkeys(tickers_in + file_tickers))    # the file after the typed
        invalid = list(dict.fromkeys(invalid + file_invalid))          # ones, no duplicates
        results = []                                      # (ticker, source)
        failed = [(t, FAIL_REASONS["invalid"]) for t in invalid]   # (ticker, why)
        t0 = time.perf_counter()
        al.event(_LOG, logging.INFO, "download.start", count=len(tickers_in),
                 invalid=len(invalid), extras=want_ext, force=force)
        bar = st.progress(0.0) if len(tickers_in) > 1 else None
        status = st.empty()

        def step(done, total, ticker):
            # only data here: no chart, table or statistic between two downloads,
            # and no history kept in memory after it is saved
            if bar is not None:
                bar.progress(done / total, text=f"{done}/{total} · {ticker}")

        spin = (st.spinner(f"Fetching data for {tickers_in[0]}...")
                if bar is None and tickers_in else contextlib.nullcontext())
        with spin:
            fetched, job = cs.fetch_many(
                tickers_in, progress=step, status=lambda text: status.caption(f":material/hourglass_top: {text}"),
                info_hints=catalog.bulk_download_info(tickers_in),
                force=force, extras=want_ext, start=start, end=end)
        for r in fetched:
            if r.rows:
                results.append((r.ticker, r.source))
            if not r.ok:                          # also with a stored history, which is used
                why = (NOT_ATTEMPTED if r.error and r.error[0] == "not_attempted"
                       else fail_reason(r.ticker, r.error))
                failed.append((r.ticker, f"stored history shown, not updated: {why}"
                               if r.rows else why))
        status.empty()
        if bar is not None:
            bar.empty()
        _log_download(results, failed, time.perf_counter() - t0, job.stats)
        # kept across reruns, so ticking boxes or downloading keeps the view
        st.session_state["single_results"] = results
        st.session_state["single_failed"] = failed
        st.session_state["single_time"] = time.perf_counter() - t0

    _failed = st.session_state.get("single_failed", [])
    if not st.session_state.get("cat_show_details", False):
        _compact_summary(st.session_state.get("single_results", []), _failed,
                         st.session_state.get("single_time"))
        have = set(cs.cached_tickers())            # file names only: no history read
        _labels_after_load([t for t, _ in st.session_state.get("single_results", [])
                            if t in have])
        return _render_csv_import(want_ext)

    _results = [(t, s_) for t, s_ in st.session_state.get("single_results", [])]
    have = set(cs.cached_tickers())            # file names only: no history read
    _loaded = [(t, None, "imported" if cs.is_private(t) else src)   # (ticker, lazy, source)
               for t, src in _results if t in have]

    if len({t for t, *_ in _loaded + _failed}) > 1:
        render_download_summary(_loaded, _failed, want_ext, key="single")
    else:
        for t, why in _failed:
            st.error(f"**{t}**: {why}")
        for t, _, src in _loaded:              # one instrument: shown in full
            df = cs.load_cache(t)[0]
            if df is not None:
                show_ticker(t, df, src, extended=want_ext, key="single")
    _labels_after_load([t for t, _, _ in _loaded])

    _render_csv_import(want_ext)


NOT_ATTEMPTED = ("not attempted: Yahoo rate limit — load them again in a few minutes "
                 "(the ones loaded are kept)")


def _log_download(results: list, failed: list, seconds: float, stats: dict):
    """download.summary (INFO) and download.timing (DEBUG): counts and where
    the time went; tickers are public symbols, no user data."""
    by = {}
    for _, src in results:
        by[src] = by.get(src, 0) + 1
    n = len(results) + len(failed)
    al.event(_LOG, logging.INFO, "download.summary", count=n, ok=len(results),
             failed=len(failed), cache=by.get("cache", 0),
             downloaded=by.get("downloaded", 0), updated=by.get("updated", 0),
             other=len(results) - sum(by.get(k, 0) for k in ("cache", "downloaded", "updated")),
             rate_limits=stats.get("rate_limits", 0),
             duration_ms=round(seconds * 1000), avg_ms=round(seconds * 1000 / n) if n else 0)
    al.event(_LOG, logging.DEBUG, "download.timing",
             yahoo_calls=stats.get("yahoo_calls", 0),
             history_ms=round(stats.get("history_s", 0) * 1000),
             info_ms=round(stats.get("info_s", 0) * 1000),
             write_ms=round(stats.get("write_s", 0) * 1000),
             gate_wait_ms=round(stats.get("gate_wait_s", 0) * 1000),
             retry_wait_ms=round(stats.get("retry_wait_s", 0) * 1000))
    for t, why in failed:
        al.event(_LOG, logging.DEBUG, "download.failed", ticker=t, reason=why)


def _labels_after_load(tickers: list):
    """My labels of the instruments just loaded: set after the download, never
    before (also editable later in the Cache tab)."""
    if not tickers:
        return
    with st.expander(":material/edit: My labels of the loaded instruments: name, type, currency, "
                     "country, sector, industry (optional)", key="dl_labels_open",
                     on_change="rerun") as section:
        if section.open:
            st.caption("By default they come from Yahoo Finance. Values you set here are "
                       "private to you, checked against Yahoo Finance, override Yahoo's and "
                       "are never overwritten by updates (also editable later in the Cache "
                       "tab).")
            info_editor(tickers, "dl")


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


def _how_read(tickers: list):
    """How each imported file was read (dates, order of day and month, decimal
    comma) and the rows left out, to be checked against the file."""
    read = st.session_state.get("imp_read", {})
    lines = [f"**{t}**: " + " · ".join(read[t]) for t in tickers if read.get(t)]
    if lines:
        left_out = any("left out" in x for x in lines)
        (st.warning if left_out else st.caption)("  \n".join(lines))


def _render_csv_import(want_ext: bool):
    """Fallback: import histories from CSV for instruments not on Yahoo Finance."""
    with st.expander(":material/upload_file: Instrument not on Yahoo Finance? Import CSV histories",
                     key="dl_import_open", on_change="rerun"):
        st.caption(
            "Upload one or more CSV histories: a date column plus OHLCV columns or "
            "a single price column (treated as Close), optionally with Adj Close "
            "and/or Dividends; separated by commas or semicolons, with a decimal point or "
            "comma. Each file is stored in the cache under the ticker "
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
                pd.DataFrame(rows), hide_index=True, width="stretch",
                disabled=["File"],
                key="imp_plan_" + "_".join(f.file_id for f in imp_files),
                column_config={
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
                loaded, failed, read = [], [], {}
                t0 = time.perf_counter()
                from data import workspace as ws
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
                        hist, notes = read_history_csv(fobj, has_adj=bool(row["Adj Close"]),
                                                       has_div=bool(row["Dividends"]))
                        cs.save_imported(tk, hist)
                        loaded.append(tk)
                        read[tk] = [f"{ui.count(len(hist), 'row')}, {hist.index.min().date()} → "
                                    f"{hist.index.max().date()}", *notes]
                    except ValueError as e:
                        failed.append((fname, str(e)))
                    except Exception as e:
                        failed.append((fname, f"unexpected error: {e}"))
                # kept across reruns, like the Yahoo download summary
                st.session_state["imp_results"] = loaded
                st.session_state["imp_failed"] = failed
                st.session_state["imp_read"] = read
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
                _how_read(imp_ok)
            if imp_ok:
                st.write("**My labels of the imported files: name, type, currency, country, sector, industry**")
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
                st.success(f"Imported '{t}' — {ui.count(len(df), 'row')}, "
                           f"{df.index.min().date()} → {df.index.max().date()}.")
                show_ticker(t, df, src, extended=want_ext, key="imp")
        _how_read([t for t, _, _ in imp_loaded])
        if imp_loaded:
            st.write("**My labels of the imported files: name, type, currency, country, sector, industry**")
            st.caption("Not on Yahoo Finance, so set them here (the currency is needed for "
                       "the currency conversion in the Markowitz tab).")
            info_editor([t for t, _, _ in imp_loaded], "imp")
