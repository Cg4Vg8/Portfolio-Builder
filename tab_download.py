"""Catalog tab: tickers from Yahoo Finance (typed or from a CSV list)
and the CSV import of histories not on Yahoo."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import cache_store as cs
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


def _catalog_block():
    """Browse the catalog (metadata only, no history read, nothing downloaded),
    select instruments (kept across filter changes) and download them."""
    import catalog
    ss = st.session_state
    sel = ss.setdefault("cat_sel", set())
    cat = catalog.with_status()
    f1, f2, f3, f4 = st.columns([1.4, 1, 1, 1])
    text = f1.text_input("Search ticker or name", key="cat_text")
    filt = {"Index": f2.multiselect("Index", list(__import__("indices").INDICES), key="cat_idx"),
            "Country": f3.multiselect("Country", sorted(set(cat["Country"]) - {""}),
                                      key="cat_cty"),
            "Currency": f4.multiselect("Currency", sorted(set(cat["Currency"]) - {""}),
                                       key="cat_ccy")}
    g1, g2, g3 = st.columns(3)
    filt["Sector"] = g1.multiselect("Sector", sorted(set(cat["Sector"]) - {""}), key="cat_sec")
    filt["Type"] = g2.multiselect("Type", sorted(set(cat["Type"]) - {""}), key="cat_typ")
    filt["Cache"] = g3.multiselect("Cache status", ["Core", "Cached", "Not cached"],
                                   key="cat_st")
    view = catalog.filter_frame(cat, text, **filt)
    b1, b2, _ = st.columns([1, 1, 3])
    if b1.button(f"Select all filtered ({len(view)})", key="btn_cat_all"):
        sel |= set(view["Ticker"])
    if b2.button("Clear selection", key="btn_cat_clear"):
        sel.clear()
    shown = view.assign(Select=view["Ticker"].isin(sel))
    ed = st.data_editor(shown[["Select"] + [c for c in shown.columns if c != "Select"]],
                        key=f"cat_editor_{len(sel)}_{hash(tuple(view['Ticker']))}",
                        hide_index=True, height=300, width="stretch",
                        disabled=[c for c in shown.columns if c != "Select"])
    for t, on in zip(ed["Ticker"], ed["Select"]):     # edits of the visible rows only
        (sel.add if on else sel.discard)(t)
    picked = sorted(sel)
    have = [t for t in picked if t in set(cat.loc[cat["Cache"] != "Not cached", "Ticker"])]
    st.caption(f"**{len(picked)}** selected · {len(have)} already in the cache · "
               f"{len(picked) - len(have)} to download")
    return picked


def render():
    import cache_store as _cs
    with st.expander("📚 Asset catalog — browse, select and download", expanded=True):
        picked = _catalog_block()
        p1, p2 = st.columns([1, 1], vertical_alignment="bottom")
        period = p1.selectbox("Historical period", list(_cs.HISTORY_PERIODS),
                              index=list(_cs.HISTORY_PERIODS).index(_cs.DEFAULT_PERIOD),
                              key="single_period",
                              help="For new downloads; an earlier start extends a cached "
                                   "history, a later one never truncates it.")
        if p2.button(f"Download selected ({len(picked)})", key="btn_cat_dl",
                     type="primary", disabled=not picked, width="stretch"):
            st.session_state["_cat_load"] = picked
    st.session_state.setdefault("single_period", _cs.DEFAULT_PERIOD)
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
            file_tickers, file_invalid = parse_ticker_list(list_file.getvalue())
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
                                  width="stretch")
    cat_load = st.session_state.pop("_cat_load", None)
    if cat_load:
        load_clicked, ticker_text = True, " ".join(cat_load)
    if load_clicked and ticker_text.strip():
        tickers_in, invalid = cs.normalize_tickers(ticker_text)
        start = cs.history_start(st.session_state.get("single_period", cs.DEFAULT_PERIOD))
        results = []                                      # (ticker, source)
        failed = [(t, FAIL_REASONS["invalid"]) for t in invalid]   # (ticker, why)
        bar = st.progress(0.0) if len(tickers_in) > 1 else None
        for n, ticker in enumerate(tickers_in, start=1):
            with st.spinner(f"Fetching data for {ticker}..."):
                try:
                    df, source = cs.get_data(ticker, force=force, extras=want_ext,
                                             start=start)
                except Exception as e:
                    failed.append((ticker, f"download error: {e}"))
                    df = None
                    source = None
            if df is not None:
                results.append((ticker, source))
            elif source is not None:
                failed.append((ticker, fail_reason(ticker)))
                if cs.fetch_error(ticker)[0] == "rate_limited":   # still blocked after waiting
                    failed += [(t, "not attempted: Yahoo rate limit — load them again in a "
                                   "few minutes (the ones loaded are kept)")
                               for t in tickers_in[n:]]
                    break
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
        df, _meta = cs.load_cache(ticker)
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
                pd.DataFrame(rows), hide_index=True, width="stretch",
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
                    if not tk or not cs.is_valid_ticker(tk):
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
                        cs.save_imported(tk, hist)
                        loaded.append(tk)
                    except ValueError as e:
                        failed.append((fname, str(e)))
                    except Exception as e:
                        failed.append((fname, f"unexpected error: {e}"))
                # kept across reruns, like the Yahoo download summary
                st.session_state["imp_results"] = loaded
                st.session_state["imp_failed"] = failed

        imp_loaded = [(t, df, "imported") for t in st.session_state.get("imp_results", [])
                      for df in [cs.load_cache(t)[0]] if df is not None]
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
