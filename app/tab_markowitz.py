"""
Markowitz optimization tab (presentation only).

Question: given these titles, which portfolio has the lowest risk, how much
more risk must be accepted for a higher estimated return, and - with the
risk-free rate - which portfolio is optimal (maximum Sharpe ratio)?

One page, four blocks: Data · Efficient frontier and selected portfolio · Allocation ·
Data and method (collapsible). Returns and calculations live in frontier.py
(no Streamlit); this module only reads the inputs, calls it once per
"Calculate frontier" and shows the stored result. Moving the target only
picks a precomputed point (the results block is a fragment: nothing is
recomputed). Changing titles, period, currency or risk-free rate discards
the result.
"""
from __future__ import annotations

import datetime

import numpy as np
import pandas as pd
import streamlit as st

from app.ui import (
    count,
    fail_reason,
    failed_text,
    metric_row,
    money_col,
    pct_col,
    show_df,
)
from data import cache_store as cs
from data.cache_store import cached_tickers, display_name
from engine import frontier as fr
from engine.fx import BASE_CURRENCIES

TAB_TITLE = "Markowitz optimization"
DEFAULT_YEARS = 5
GMV_KIND, MS_KIND, SEL_KIND, RF_KIND = ("Global minimum variance", "Max Sharpe (optimal)",
                                        "Selected portfolio", "Risk-free rate")
KINDS = ["Asset", "Efficient frontier", "Capital market line", RF_KIND, GMV_KIND, MS_KIND,
         SEL_KIND]
COLORS = ["#8a8f98", "#1f5fbf", "#2a9d8f", "#264653", "#d1495b", "#7b2cbf", "#f2a541"]
SHAPES = {RF_KIND: "circle", GMV_KIND: "diamond", MS_KIND: "triangle-up", SEL_KIND: "square"}


LIMIT_KEYS = ("mk_cons_on", "mk_short", "mk_lo", "mk_lo_s", "mk_hi", "mk_gross", "mk_borrow",
              "mk_limits_per")


_CALC_VERSION = "frontier-2"


def assumptions(base: str) -> str:
    return (f"Long-only, fully invested portfolio of the chosen assets (Σw = 1, w ≥ 0) · "
            f"Adjusted Close prices from the local cache, converted to {base} · expected "
            "returns and covariances estimated using the selected models on dates common to all "
            "assets: μ from daily returns ×252, Σ from daily returns ×252 or weekly returns ×52 "
            "(see *Covariance returns*) · optimal portfolio = maximum Sharpe ratio for the "
            "chosen risk-free rate.")


def label(t: str) -> str:
    return display_name(t) or t


# --- saved settings (Saved portfolios tab) -> inputs --------------------------------------------
def _apply_pending_load(titles: list):
    """Titles, period, currency and risk-free choice of a saved analysis, set by
    the Saved tab before a rerun, are written into the inputs before they exist."""
    load = st.session_state.pop("_mk_load", None)
    if not load:
        return
    from engine import capm
    s = capm.migrate_settings(dict(load.get("settings", {}) or {}))
    for k in list(st.session_state):
        if str(k).startswith(("mk_capm_erp_", "mk_capm_override_")):
            st.session_state.pop(k, None)
    for k in capm.KEYS:
        st.session_state.pop(k, None)
        if k in s and k not in ("mk_capm_mapping", "mk_capm_premiums"):
            st.session_state[k] = s[k]
    for t, v in s.get("mk_capm_premiums", {}).items():
        st.session_state[f"mk_capm_erp_{t}"] = v
    for t, v in s.get("mk_capm_mapping", {}).items():
        st.session_state[f"mk_capm_override_{t}"] = v
    saved = list(s.get("mk_assets") or [])
    set_universe(saved, source=f"saved portfolio '{load.get('name', '')}'", titles=titles)
    for k in ("mk_start", "mk_end"):
        if s.get(k):
            st.session_state[k] = pd.Timestamp(s[k]).date()
    if s.get("mk_base") in BASE_CURRENCIES:
        st.session_state["mk_base"] = s["mk_base"]
    if s.get("mk_rf_sel"):
        st.session_state["mk_rf_sel"] = s["mk_rf_sel"]
        st.session_state["mk_rf_base"] = s.get("mk_base")
    elif s.get("mk_rf_src") in ("Manual input", "Manual"):     # older versions
        st.session_state["mk_rf_sel"] = fr.CUSTOM_RF
        st.session_state["mk_rf_base"] = s.get("mk_base")
    for k in LIMIT_KEYS:                     # weight limits and short selling
        if k in s:
            v = s[k]
            st.session_state[k] = ({t: tuple(x) for t, x in v.items()}
                                   if k == "mk_limits_per" else v)
    if any(k in s for k in LIMIT_KEYS):
        st.session_state["mk_limits_ver"] = st.session_state.get("mk_limits_ver", 0) + 1
    if isinstance(s.get("mk_rf"), (int, float)):
        st.session_state["mk_rf"] = float(s["mk_rf"])
    for k in ("mk_frontier", "mk_sel", "mk_error"):          # of the settings just replaced
        st.session_state.pop(k, None)
    st.session_state["mk_loaded"] = {
        "name": load.get("name", ""), "point": bool(load.get("target")),
        # a Black–Litterman portfolio has its own settings: only its assets are used here
        "what": ("Assets, period, currency, risk-free choice and weight limits"
                 if s.get("mk_start") else "Assets")}
    st.session_state["_mk_autocalc"] = load.get("target") or {}


# --- 1. data -----------------------------------------------------------------------------------
def set_universe(tickers: list, source: str | None = None, titles=None):
    """Replace the selection of the Investment Universe (watchlist, saved
    analysis). The instruments not in my cache are not dropped silently:
    they are kept in mk_missing, shown with *Download missing data* / *Use the
    available ones only*, and the calculation waits for that choice."""
    from app.ui import set_selection
    ss = st.session_state
    for k in ("mk_loaded", "_mk_autocalc"):          # a saved analysis still waiting for assets
        ss.pop(k, None)
    have = set(cached_titles() if titles is None else titles)
    ss["mk_assets"] = [t for t in tickers if t in have]
    ss["mk_missing"] = {"source": source or "the selection",
                        "tickers": [t for t in tickers if t not in have]}
    if not ss["mk_missing"]["tickers"]:
        ss.pop("mk_missing")
    set_selection("mk_uni", ss["mk_assets"])


# default Coverage filter: titles with at least 5 years of history
MIN_5Y = ("5-10 years", "10-20 years", "20+ years")


@cs.cached_table
def _universe_table(titles: list) -> pd.DataFrame:
    """The cached titles with their catalog metadata and coverage (metadata
    only), remembered until the stored data change."""
    from data import catalog
    df = catalog.with_status()
    df = df[df["Ticker"].isin(titles)].copy()
    first = pd.to_datetime(df["Ticker"].map(lambda t: cs._read_meta_ro(t).get("from")),
                           errors="coerce")
    last = pd.to_datetime(df["Ticker"].map(lambda t: cs._read_meta_ro(t).get("to")),
                          errors="coerce")
    yrs = (last - first).dt.days / 365.25
    df["From"], df["To"] = first.dt.strftime("%Y-%m-%d"), last.dt.strftime("%Y-%m-%d")
    df["Coverage"] = pd.cut(yrs, [-1, 3, 5, 10, 20, 1e9],
                            labels=["< 3 years", "3-5 years", "5-10 years", "10-20 years",
                                    "20+ years"]).astype(str)
    df["Data"] = [cs.freshness(t, cs._read_meta_ro(t)) for t in df["Ticker"]]
    return df.drop(columns=["Cache", "Industry", "Exchange"])


def _universe_source(titles: list):
    """Fill the selection from a watchlist or a saved analysis (only instruments
    in the cache; nothing is downloaded). Market groups are the Index filter of the
    table below (then *Select all filtered*)."""
    from data import watchlists as wl
    from data.saved_portfolios import list_allocations, load_allocation
    sources = ["Manual selection", "Saved watchlist", "Saved portfolio"]
    if st.session_state.get("mk_uni_src") not in (None, *sources):     # earlier versions
        st.session_state["mk_uni_src"] = "Manual selection"
    src = st.radio("Asset selection", sources, key="mk_uni_src", horizontal=True)
    if src == "Manual selection":
        return
    c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
    if src == "Saved watchlist":
        names = wl.names()
        name = c1.selectbox("Watchlist", names, key="mk_uni_wl", index=None,
                            placeholder="No watchlist yet (Watchlists tab)" if not names
                            else "Choose a watchlist")
        c2.button("Use watchlist", key="btn_mk_uni_wl", disabled=name is None,
                  on_click=lambda: set_universe((wl.load(name) or {}).get("tickers", []),
                                                f"watchlist '{name}'", titles))
    else:
        from data.saved_portfolios import summary
        stems = list_allocations()
        stem = c1.selectbox("Saved portfolio", stems, key="mk_uni_pf", index=None,
                            placeholder="Choose a saved portfolio",
                            format_func=lambda x: summary(x)["name"])
        if c2.button("Load portfolio", key="btn_mk_uni_pf", disabled=stem is None):
            data = load_allocation(stem)
            st.session_state["_mk_load"] = {"settings": data.get("settings") or {},
                                            "name": data.get("name", stem), "target": {}}
            st.rerun()


ADJ_ONLY_LABEL = "Use Adjusted Close only"
ADJ_ONLY_HELP = ("On (default): only Adjusted Close (dividends and splits included) is used; a "
                 "asset without it is excluded. Off: an asset without Adjusted Close uses its "
                 "Close (price return only, dividends NOT included); Adjusted Close is still "
                 "used wherever it exists, and the assets on Close are listed.")


# Eligibility depends on stored histories and analysis inputs, independently of CAPM controls.
_universe_status = cs.cached_table(fr.universe_status)


def _universe_block(titles: list, start, end, base: str) -> list:
    """Investment Universe: the source, the selectable table (filters keep the
    selection), and the eligibility of the selected titles. Returns the
    selected eligible titles: the only ones the optimizer uses."""
    from app.ui import pick, set_selection
    ss = st.session_state
    st.markdown("**Investment Universe**")
    _universe_source(titles)
    arrived = missing_block("mk", titles)
    if arrived:
        ss["mk_assets"] = [*ss.get("mk_assets", []), *arrived]
    # mk_assets set elsewhere (saved settings, a restored backup...) replaces the
    # table selection; otherwise the table (ticks, Select all, Clear) decides
    if "mk_uni_sel" not in ss or ss.get("_mk_uni_synced") != ss.get("mk_assets", []):
        set_selection("mk_uni", ss.get("mk_assets", []))
    selected = pick(_universe_table(titles), "mk_uni", height=240,
                    filters=("Index", "Country", "Currency", "Sector", "Type", "Coverage",
                             "Data"), filter_defaults={"Coverage": list(MIN_5Y)})
    ss["mk_assets"] = selected
    ss["_mk_uni_synced"] = list(selected)
    w1, w2 = st.columns([2, 1], vertical_alignment="bottom")
    wname = w1.text_input("Save the selection as a watchlist", key="mk_uni_wlname",
                          placeholder="Watchlist name")
    if w2.button(f"Save as watchlist ({len(selected)})", key="btn_mk_uni_save",
                 disabled=not (selected and wname.strip())):
        from data import watchlists as wl
        try:
            wl.save(wname, selected, overwrite=False)
            st.success(f"Watchlist '{wname.strip()}' saved ({count(len(selected), 'asset')}).")
        except ValueError as e:
            st.error(str(e))
    missing = len((ss.get("mk_missing") or {}).get("tickers", []))
    if not selected:
        st.caption(f"Available: **{len(titles)}** · Selected: **0** · Missing data: "
                   f"**{missing}** — choose the assets to optimise (nothing is selected by "
                   "default).")
        return []
    if start >= end:
        st.error("The start date must be before the end date.")
        return []
    stat = _universe_status(selected, start, end, base, ss.get("mk_adj_only", True))
    ok = stat.loc[stat["Status"] == "Eligible", "Ticker"].tolist()
    bad = stat[stat["Status"] == "Excluded"]
    st.caption(f"Available: **{len(titles)}** · Selected: **{len(selected)}** · "
               f"Eligible: **{len(ok)}** · Excluded: **{len(bad)}** · Missing data: "
               f"**{missing}** — only the eligible selected assets are optimised.")
    if not bad.empty:
        st.button(f"Remove ineligible assets from selection ({len(bad)})",
                  key="btn_mk_remove_ineligible", on_click=set_selection,
                  args=("mk_uni", ok))
    notes = stat[stat["Reason"] != ""]
    if not notes.empty:
        with st.expander(f"Eligibility of the selected assets ({len(bad)} excluded, "
                         f"{len(notes) - len(bad)} notes)", expanded=not bad.empty):
            show_df(notes, hide_index=True, width="stretch")
    return ok


def missing_block(prefix: str, titles: list) -> list:
    """One compact warning for the instruments of a loaded universe that are not
    in my cache: download them, or explicitly use the available ones only.
    Returns the ones that have arrived since (this button, the Catalog tab...):
    the caller adds them to its selection. Those that are no assets (exchange
    rates, interest rates, indices of a watchlist) are left out, with a note.
    Shared with Black–Litterman."""
    ss = st.session_state
    key = f"{prefix}_missing"
    miss = ss.get(key)
    if not miss:
        return []
    cached = set(cached_tickers())
    arrived = [t for t in miss["tickers"] if t in titles]
    out = miss["left_out"] = miss.get("left_out", []) + [
        t for t in miss["tickers"] if t in cached and t not in titles]
    t = miss["tickers"] = [x for x in miss["tickers"] if x not in cached]
    if out:
        st.caption(f"Left out: {', '.join(out)} of {miss['source']} (exchange rates, interest "
                   "rates and indices are not assets to invest in).")
    if not t:
        if not out:
            ss.pop(key)
        return arrived
    failed = failed_text({x: why for x, why in miss.get("failed", {}).items() if x in t})
    st.warning(f"**{len(t)}** asset{'s' if len(t) != 1 else ''} of {miss['source']} "
               f"{'are' if len(t) != 1 else 'is'} not in your cache: {', '.join(t)}."
               + (f" Not downloaded: {failed}." if failed else ""))
    c1, c2, _ = st.columns([1.3, 1.3, 1.4])
    if c1.button(f":material/download: Download missing data ({len(t)})", key=f"btn_{prefix}_missing",
                 type="primary", width="stretch"):
        from data import market_update as mu
        bar = st.progress(0.0, text="Downloading...")
        miss["failed"] = mu.update(
            t, start=cs.history_start(cs.DEFAULT_PERIOD),
            progress=lambda q, x: bar.progress(q, text=f"Downloading {x}"))["failed"]
        st.rerun()
    c2.button("Use the available ones only", key=f"btn_{prefix}_missing_skip", width="stretch",
              on_click=lambda: ss.pop(key, None))
    return arrived


def _data_block(titles: list):
    """Inputs, the button and (next to them) the reason of a failed calculation."""
    st.subheader("Data")
    today = datetime.date.today()
    default_start = (pd.Timestamp(today) - pd.DateOffset(years=DEFAULT_YEARS)).date()
    ss = st.session_state
    if "mk_assets" not in ss:                         # default: nothing selected
        ss["mk_assets"] = []
    elif any(t not in titles for t in ss["mk_assets"]):         # removed from my cache
        ss["mk_assets"] = [t for t in ss["mk_assets"] if t in titles]
        from app.ui import set_selection
        set_selection("mk_uni", ss["mk_assets"])
    with st.container(border=True):
        c1, c2, c3 = st.columns([1, 1, 1.2])
        start = c1.date_input("Start date", value=default_start, key="mk_start",
                              format="YYYY-MM-DD", min_value=datetime.date(1970, 1, 1),
                              max_value=today)
        end = c2.date_input("End date", value=today, key="mk_end", format="YYYY-MM-DD",
                            min_value=datetime.date(1970, 1, 1), max_value=today)
        base = c3.selectbox("Analysis currency", BASE_CURRENCIES, key="mk_base",
                            help="Prices in other currencies are converted with the exchange "
                                 "rates in the cache (latest past rate, at most 7 days old), "
                                 "so returns include the currency effect.")
        st.checkbox(ADJ_ONLY_LABEL, value=True, key="mk_adj_only", help=ADJ_ONLY_HELP)
        selected = _universe_block(titles, start, end, base)
        rf, rf_txt, sel, manual = _rf_block(base, end)
        capm_settings, capm_ready = _capm_block(selected, start, end)
        capm_settings["adj_only"] = st.session_state.get("mk_adj_only", True)
        capm_settings.update(covariance_inputs("mk", selected))
        limits = _limits_block(list(selected))
        st.caption(assumptions(base) if limits is None or limits.is_default
                   else assumptions(base).replace(
                       "Long-only, fully invested portfolio of the chosen assets (Σw = 1, w ≥ 0)",
                       "Portfolio of the chosen assets with weight limits: "
                       + limits.describe()))
        sig = (tuple(sorted(selected)), str(start), str(end), base,
               rf.source if rf else None, round(rf.rate, 12) if rf else None, limits, repr(capm_settings), _CALC_VERSION)
        # a result or an error of other inputs is discarded
        res = st.session_state.get("mk_frontier")
        stale = ""
        if res is not None and res["sig"] != sig:
            stale = "Assets, period, currency, estimator, weight limits or risk-free rate changed"
        elif res is not None and data_changed(res):   # prices, rates or currencies rewritten
            stale = ("The data of these assets, the exchange rates or the risk-free rate changed "
                     "since the calculation")
        if stale:
            for k in ("mk_frontier", "mk_sel", "mk_loaded"):
                st.session_state.pop(k, None)
        err = st.session_state.get("mk_error")
        if err is not None and err["sig"] != sig:
            st.session_state.pop("mk_error", None)
        loaded = st.session_state.get("mk_loaded")
        if loaded and loaded.setdefault("inputs", sig[1:6]) != sig[1:6]:
            for k in ("mk_loaded", "_mk_autocalc"):    # no longer the saved analysis
                st.session_state.pop(k, None)
        note = st.empty()                              # what a saved analysis brought back
        from engine import constraints as cn
        infeasible = bool(limits is not None and selected and cn.feasibility(limits, selected))
        pending = bool((st.session_state.get("mk_missing") or {}).get("tickers"))
        blocked = len(selected) < 2 or rf is None or infeasible or pending or not capm_ready
        # just loaded: compute now, or as soon as its missing assets are settled
        auto = None if pending else st.session_state.pop("_mk_autocalc", None)
        if st.button("Calculate frontier", type="primary", key="btn_frontier",
                     disabled=blocked):
            st.session_state.pop("mk_loaded", None)
            if sel != fr.CUSTOM_RF:           # explicit action: a stale rate series is updated
                rf, rf_txt = fr.risk_free_of(sel, base, end, manual / 100.0, download=True)
                sig = sig[:4] + (rf.source if rf else None,
                                 round(rf.rate, 12) if rf else None, limits, repr(capm_settings), _CALC_VERSION)
            if rf is not None:
                _calculate(list(selected), start, end, base, rf, rf_txt, sig, limits, capm_settings)
        elif auto is not None and not blocked:
            _calculate(list(selected), start, end, base, rf, rf_txt, sig, limits, capm_settings)
            if auto and "mk_frontier" in st.session_state:
                st.session_state["_mk_pick"] = auto                 # restore the saved point
        loaded = st.session_state.get("mk_loaded")
        if loaded:
            if "mk_frontier" in st.session_state:
                then = "; the frontier is recalculated on the current data" + (
                    " and the saved point is selected again." if loaded["point"]
                    else ". The saved weights are not used here.")
            else:
                then = (": the frontier is recalculated once the missing assets are downloaded "
                        "or left out (above)." if pending else ".")
            note.info(f"{loaded['what']} loaded from the saved analysis '{loaded['name']}'{then}")
        if start >= end:                                 # no asset is eligible then
            st.caption("Choose a start date before the end date.")
        elif len(selected) < 2:
            st.caption("Choose at least two eligible assets.")
        elif pending:
            st.caption("Some assets are missing: download them or use the available ones "
                       "only (above).")
        elif rf is None:
            st.caption("Choose a valid risk-free rate for this currency and end date.")
        elif infeasible:
            st.caption("The weight limits cannot be met (see above).")
        err = st.session_state.get("mk_error")
        if err is not None:
            st.error("**Frontier not calculated.** " + err["message"])
            for t, why in err["problems"].items():
                st.markdown(f"- **{t}** — {why}")
        elif stale and "mk_frontier" not in st.session_state:
            st.info(f"{stale}: the previous frontier was discarded. Press **Calculate frontier**.")


RETURN_LABELS = {"Historical": "Historical arithmetic mean", "CAPM": "CAPM",
                 "Hybrid": "Hybrid Historical–CAPM"}
COV_LABELS = {"Historical sample": "Historical sample",
              "Ledoit–Wolf": "Ledoit–Wolf shrinkage",
              "Index model (global)": "Index model · global index",
              "Index model (local)": "Index model · local indices"}
COV_HELP = ("**Historical sample**: covariances of the past returns, unchanged.  \n"
            "**Ledoit–Wolf shrinkage**: the sample covariance pulled toward a scaled identity "
            "with an intensity estimated from the data (Ledoit & Wolf, 2004); steadier "
            "weights when the assets are many or the sample is short.  \n"
            "**Index model** (Sharpe single-index model; Benninga & Mofkadi, *Financial "
            "Modeling*, §12.5): each asset is regressed on a market index, "
            "σᵢⱼ = βᵢ βⱼ σ²ₘ, and keeps its own sample variance. *Global*: one index for every "
            "asset (MSCI ACWI). *Local*: each asset on the index of its own market (S&P 500, "
            "DAX, FTSE MIB, FTSE 100 or your groups); two assets of different markets are "
            "linked through the covariance of their indices.")
FREQ_HELP = ("Return frequency of the covariance matrix Σ (μ always uses daily returns). "
             "Markets close at different times (New York 22:00 CET, Europe 17:30 CET): daily "
             "returns of a US and a European asset cover different windows, so their daily "
             "covariance is biased towards zero and the optimizer sees diversification that "
             "is not there. Weekly returns (×52) remove most of the bias. Automatic: weekly when "
             "the assets close at different times (and there is at least a year of weekly "
             "returns), daily otherwise.")


def covariance_inputs(prefix: str, titles=(), *, default=None) -> dict:
    """Covariance estimator and return frequency widgets ({prefix}_cov_estimator,
    {prefix}_cov_frequency), shared by the Markowitz and Black–Litterman tabs.
    With an index model also {prefix}_cov_index_map {title: index}, shown in a
    compact table."""
    from engine.capm_settings import COV_ESTIMATORS, COV_FREQUENCIES, INDEX_MODELS
    c1, c2 = st.columns([1.4, 1])
    default_index = COV_ESTIMATORS.index(default) if default is not None else 0
    est = c1.selectbox("Covariance estimation", list(COV_ESTIMATORS),
                       index=default_index, key=f"{prefix}_cov_estimator",
                       format_func=lambda x: COV_LABELS.get(x, x), help=COV_HELP)
    freq = c2.selectbox("Covariance returns", list(COV_FREQUENCIES),
                        key=f"{prefix}_cov_frequency", help=FREQ_HELP)
    out = {f"{prefix}_cov_estimator": est, f"{prefix}_cov_frequency": freq}
    if est in INDEX_MODELS and titles:
        from engine import covariance
        mapping, notes = covariance.index_map(list(titles), est)
        out[f"{prefix}_cov_index_map"] = mapping
        with st.expander(f"Indices of the model ({len(set(mapping.values()))})",
                         key=f"{prefix}_indices_open", on_change="rerun") as section:
            if section.open:
                show_df(pd.DataFrame({"Asset": list(mapping), "Index": list(mapping.values()),
                                      "Index name": [label(b) for b in mapping.values()]}),
                        hide_index=True, width="stretch")
                for n in notes:
                    st.caption(n)
                st.caption("Index prices come from the cache (the default indices ship with the "
                           "app), converted to the analysis currency, on the dates of the assets.")
    return out


def _capm_block(selected, start, end):
    from data import cache_store as cs
    from data import indices
    from engine import capm
    ss = st.session_state
    method = st.selectbox("Expected returns estimation", list(RETURN_LABELS),
                          key="mk_estimator", format_func=RETURN_LABELS.get)
    if method == "Historical":
        ss.pop("mk_capm_mapping", None)
        ss.pop("mk_capm_premiums", None)
        return {"mk_estimator": method}, True
    with st.container(border=True):
        mode = st.radio("Market benchmark", ["Global", "Local"], key="mk_capm_mode", horizontal=True)
        g = capm.GLOBAL
        local = dict(indices.LOCAL_BY_ID)                 # stable id -> benchmark
        overrides = {}
        resolution = None
        if mode == "Global":
            g = st.text_input("Global benchmark ticker (ACWI = iShares MSCI ACWI ETF, USD)", value=capm.GLOBAL, key="mk_capm_global").strip().upper()
        else:
            resolution, overrides, local = _local_benchmarks(selected, local)
        years = st.selectbox("Beta estimation period (years)", [1,3,5,10,20], index=2, key="mk_capm_years")
        frequencies = list(capm.FREQUENCIES)
        freq = st.selectbox("Beta return frequency", frequencies,
                            index=frequencies.index(capm.DEFAULTS["mk_capm_frequency"]),
                            key="mk_capm_frequency")
        adjusted = st.checkbox("Adjusted beta (shrink toward 1)", key="mk_capm_beta_adjusted")
        beta_weight = st.number_input("Weight on beta = 1 (%)", min_value=0., max_value=100.,
                                      value=100/3, format="%.4f", key="mk_capm_beta_shrinkage") if adjusted else 100/3
        premium_modes = ["Manual", "Historical"]
        pm = st.radio("Market risk premium", premium_modes, key="mk_capm_premium_mode", horizontal=True,
                      index=premium_modes.index(capm.DEFAULTS["mk_capm_premium_mode"]))
        alpha = st.slider("CAPM weight (%)", 0.0,100.0,50.0, key="mk_capm_alpha") if method=="Hybrid" else 100.0
        try:
            if resolution is not None and not resolution.ok:
                raise ValueError(" ".join(resolution.unresolved.values()))
            mapping = (resolution.mapping if resolution is not None
                       else capm.benchmark_map(selected, mode, g, local, overrides))
            benchmarks = sorted(set(mapping.values()))
            if any(not cs.is_valid_ticker(t) or cs.is_private(t) for t in benchmarks): raise ValueError("Enter valid public benchmark tickers.")
        except ValueError as e:
            st.warning(str(e)); return {"mk_estimator":method}, False
        premiums = {}
        if pm == "Manual":
            for b in benchmarks:
                premiums[b] = st.number_input(f"{b} annual arithmetic excess return (%)", min_value=-100.0,max_value=100.0,value=5.0,key=f"mk_capm_erp_{b}")
        if benchmarks and st.button("Fetch benchmark histories", key="btn_mk_capm_fetch",
                                    help="Default benchmark ETFs are shipped with the app. Use this to refresh data or fetch a custom benchmark."):
            for b in benchmarks:
                try:
                    with cs.own_job() as job:
                        df, src = cs.get_data(b, extras=True, start=pd.Timestamp(end)-pd.DateOffset(years=years), end=pd.Timestamp(end) if end < datetime.date.today() else None, add=False)
                    why = fail_reason(b, job.errors[b]) if b in job.errors else ""
                    if df is None or df.empty or "Adj Close" not in df:
                        st.error(f"{b}: adjusted history unavailable ({why or src})")
                    elif why:
                        st.warning(f"{b}: not updated ({why}); stored history "
                                   f"{df.index.min().date()} – {df.index.max().date()}")
                    else:
                        st.write(f"{b}: {src}; {df.index.min().date()} – {df.index.max().date()}")
                except Exception as e:
                    st.error(f"{b}: {e}")
        compare = st.checkbox("Compare with historical frontier", key="mk_capm_compare", help="Compare historical mean returns using the same selected covariance estimator.")
        st.caption("Betas use matched price endpoints in the portfolio currency and excess returns over the risk-free rate of each period (the chosen rate series; constant for a custom rate). Historical premiums use each benchmark’s own daily sample: mean(R_m − r_f) ×252, with r_f the rate of the same dates — not today's rate; the CAPM line then starts at today's r_f. Local benchmarks are a multi-market heuristic, not a single-market CAPM. ETF returns are proxies.")
        settings = {"mk_estimator":method,"mk_capm_mode":mode,"mk_capm_global":g,"mk_capm_years":years,"mk_capm_frequency":freq,"mk_capm_premium_mode":pm,"mk_capm_alpha":alpha,"mk_capm_compare":compare,"mk_capm_beta_adjusted":adjusted,"mk_capm_beta_shrinkage":beta_weight,"mk_capm_mapping":mapping,"mk_capm_premiums":premiums, **{capm.local_key(gid): local[gid] for gid in indices.LOCAL_BY_ID}}
        # Saved/backup settings are JSON-compatible; dynamic widgets keep their own keys.
        ss["mk_capm_mapping"] = mapping
        ss["mk_capm_premiums"] = premiums
        return settings, True


def _local_benchmarks(selected, local):
    """Local CAPM: benchmarks of the index groups used by the selection, the
    resolved benchmark of every asset (a compact table) and optional per-asset
    overrides. A configured benchmark held as an asset is its own benchmark."""
    from data import index_groups, indices, workspace
    from engine import capm
    ss = st.session_state
    st.caption("Each asset uses the benchmark of its index group; an asset that is "
               "itself a configured benchmark uses itself (beta = 1). Benchmarks trade on "
               "the home market of their index, in local currency (S&P 100: OEF).")
    data = workspace.load()
    groups = {t: [gid for gid, _ in index_groups.groups_of(t, data)] for t in selected}
    used = {gid for ids in groups.values() for gid in ids}
    shipped = [d for d in indices.REGISTRY.values() if d.id in used]
    if shipped:
        cols = st.columns(min(len(shipped), 4))
        for n, d in enumerate(shipped):
            local[d.id] = cols[n % len(cols)].text_input(
                f"{d.name} benchmark", value=d.benchmark, key=capm.local_key(d.id),
                help=f"Default: {d.benchmark_name} ("
                     + indices.describe_listing(d.benchmark, d.benchmark_name,
                                                d.benchmark_currency, d.exposure)
                     + ")").strip().upper()
    custom = {gid: v.get("benchmark", "") for gid, v in index_groups.custom_groups(data).items()}

    def resolve(ovr):
        return capm.resolve_benchmarks(selected, "Local", capm.GLOBAL, local, ovr,
                                       groups_of=groups.get, custom=custom)

    overrides = {}
    for ticker in selected:
        value = str(ss.get(f"mk_capm_override_{ticker}") or "").strip().upper()
        if value:
            overrides[ticker] = value
    resolution = resolve(overrides)
    editing = None
    # opens by itself when an asset is left without a benchmark (not each run:
    # the user can still close it)
    if not resolution.ok and ss.get("_mk_overrides_ok", True):
        ss["mk_overrides_open"] = True
    ss["_mk_overrides_ok"] = resolution.ok
    with st.expander("Override benchmarks (optional)", key="mk_overrides_open",
                     on_change="rerun") as section:
        if section.open and selected:
            auto = resolve({}) if overrides else resolution
            # Group settings can change while a different asset is being edited.
            invalid = [t for t, options in auto.candidates.items()
                       if t in overrides and overrides[t] not in options]
            for t in invalid:
                overrides.pop(t)
                ss.pop(f"mk_capm_override_{t}", None)
            if invalid:
                resolution = resolve(overrides)
            default = next(iter(resolution.unresolved), selected[0])
            editing = st.selectbox("Asset to edit", selected, index=list(selected).index(default),
                                   key="mk_benchmark_asset")
            if editing is not None:
                key = f"mk_capm_override_{editing}"
                if editing in auto.candidates:
                    options = ["", *auto.candidates[editing]]
                    if ss.get(key) not in options:
                        ss.pop(key, None)
                    value = st.selectbox(f"Benchmark for {editing}", options, key=key,
                                         format_func=lambda x: x or "Choose a benchmark")
                else:
                    value = st.text_input(f"Benchmark for {editing}", key=key,
                                          placeholder=auto.mapping.get(editing, "required"),
                                          help="Clear the field to use the automatic assignment.")
                value = (value or "").strip().upper()
                if value != overrides.get(editing, ""):
                    if value:
                        overrides[editing] = value
                    else:
                        overrides.pop(editing, None)
                    resolution = resolve(overrides)
    # Streamlit discards a hidden widget's value unless it is retained explicitly.
    for ticker, value in overrides.items():
        if ticker != editing:
            ss[f"mk_capm_override_{ticker}"] = value
    r = resolution
    rows = []
    for t in selected:
        if t in r.mapping:
            how = capm.SOURCES[r.source[t]]
            if r.source[t] == "index":
                how += f" ({', '.join(index_groups.name_of(gid, data) for gid in r.groups[t])})"
            rows.append({"Asset": t, "Benchmark": r.mapping[t], "Assignment": how})
        else:
            rows.append({"Asset": t, "Benchmark": "—",
                         "Assignment": "⚠ choose a benchmark" if t in r.candidates
                         else "⚠ benchmark needed"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 height=min(38 + 35 * len(rows), 300))
    return r, overrides, local


@cs.cached_table
def _rf_choices(base: str, end) -> list:
    """frontier.rf_choices, remembered until the stored data change."""
    return fr.rf_choices(base, end)


def _rf_block(base: str, end, prefix="mk"):
    """Risk-free rate: a series available locally (default: the one of the base
    currency, re-selected when the currency changes) or a custom rate. Nothing
    is downloaded here. Returns (RiskFree or None, text, selection, custom %)."""
    ss = st.session_state
    choices = {c["key"]: c for c in _rf_choices(base, end)}
    default = next((k for k, c in choices.items() if c["default"]), None)
    options = list(choices) + [fr.CUSTOM_RF]
    if ss.get(f"{prefix}_rf_base") != base or ss.get(f"{prefix}_rf_sel") not in options + [None]:
        ss[f"{prefix}_rf_sel"] = default                 # the base currency's rate (None: none)
        ss[f"{prefix}_rf_base"] = base

    def label(k):
        if k == fr.CUSTOM_RF:
            return "Custom Risk-Free Rate"
        c = choices[k]
        val = f"{c['rate'].effective:.2%}" if c["rate"] is not None else "no value"
        asof = f" | {c['asof'].date()}" if c["asof"] is not None else ""
        return (f"{c['name']} | {c['currency']} | {val}{asof}"
                + (" | Default" if c["default"] else ""))
    r1, r2 = st.columns([2, 1.2])
    sel = r1.selectbox("Risk-free rate", options, key=f"{prefix}_rf_sel", format_func=label,
                       index=None, placeholder="Choose a risk-free rate",
                       help="Series available locally, latest value on or before the end "
                            "date (annual effective). Default: the rate of the analysis "
                            "currency. Calculate frontier updates a series older than a week.")
    manual = r2.number_input("Custom rate (% p.a., effective)", value=2.0, step=0.25,
                             min_value=-99.0, max_value=1000.0,
                             format="%.2f", key=f"{prefix}_rf", disabled=sel != fr.CUSTOM_RF)
    if sel is None:
        if default is None:                              # until one is chosen
            st.warning(f"No {base} risk-free series with a value on or before the end date is "
                       "available: choose another series or a custom rate.")
        return None, "", None, manual
    rf, txt = fr.risk_free_of(sel, base, end, manual / 100.0)
    if rf is None:
        st.warning(txt)
    else:
        st.caption(txt)
        st.caption(f"Effective annual rate: {rf.effective:.4%} · Arithmetic annual rate used in optimization: {rf.rate:.4%}")
        if sel != fr.CUSTOM_RF and choices[sel]["currency"] != base:
            st.warning(f"The selected rate is in {choices[sel]['currency']}, the analysis in "
                       f"{base}: the Sharpe ratio and the capital market line mix currencies.")
    return rf, txt, sel, manual


def _limits_block(selected: list, prefix="mk"):
    """Weight limits and short selling (appendix A/B). Defaults: 0%-100%, no
    short selling -> None (the original long-only engine)."""
    from engine import constraints as cn
    ss = st.session_state
    with st.expander("Weight limits and short selling", expanded=bool(
            ss.get(f"{prefix}_cons_on") or ss.get(f"{prefix}_short"))):
        c1, c2 = st.columns(2)
        on = c1.toggle("Enable individual asset constraints", key=f"{prefix}_cons_on", value=False,
                       help="Minimum and maximum weight of every asset (global), with "
                            "per-asset exceptions below.")
        short = c2.toggle("Allow short selling", key=f"{prefix}_short", value=False,
                          help="Negative weights down to the minimum weight, with a maximum "
                               "gross exposure Σ|w|. Short positions are theoretical: "
                               "borrow availability, margin and recalls are not modelled.")
        if not on and not short:
            st.caption("Defaults: every weight between 0% and 100%, no short selling "
                       "(the original long-only frontier).")
            return None
        g1, g2, g3, g4 = st.columns(4)
        lo = g1.number_input("Min weight (%)", value=-20.0 if short else 0.0, step=1.0,
                             min_value=-100.0 if short else 0.0, max_value=100.0,
                             key=f"{prefix}_lo_s" if short else f"{prefix}_lo")
        hi = g2.number_input("Max weight (%)", value=100.0, step=1.0, min_value=-100.0,
                             max_value=200.0, key=f"{prefix}_hi")
        gross = None
        cost = 0.0
        if short:
            gross = g3.number_input("Max gross exposure Σ|w| (%)", value=150.0, step=5.0,
                                    min_value=100.0, max_value=500.0, key=f"{prefix}_gross") / 100
            cost = g4.number_input("Short borrow cost (% p.a.)", value=0.0, step=0.25,
                                   min_value=0.0, max_value=50.0, key=f"{prefix}_borrow",
                                   help="Annual cost of the short notional (borrow fee, "
                                        "dividends paid on shorts can be added here); it "
                                        "lowers the expected return of short positions.") / 100
        per = {}
        if on and selected:
            saved = ss.get(f"{prefix}_limits_per", {})          # kept across tabs and reruns
            base = pd.DataFrame({"Asset": selected,
                                 "Min (%)": [saved.get(t, (None, None))[0] for t in selected],
                                 "Max (%)": [saved.get(t, (None, None))[1] for t in selected]})
            ed = st.data_editor(
                base, key=f"{prefix}_limits_editor_{ss.get(prefix + '_limits_ver', 0)}", hide_index=True,
                disabled=["Asset"], width="stretch", placeholder="", column_config={
                    "Min (%)": st.column_config.NumberColumn(
                        min_value=-100.0 if short else 0.0, max_value=200.0),
                    "Max (%)": st.column_config.NumberColumn(min_value=-100.0,
                                                             max_value=200.0)})
            keep = dict(saved)
            for _, r in ed.iterrows():
                a, b = r["Min (%)"], r["Max (%)"]
                a = None if pd.isna(a) else float(a)
                b = None if pd.isna(b) else float(b)
                keep[r["Asset"]] = (a, b)
                if a is not None or b is not None:
                    per[r["Asset"]] = (a / 100 if a is not None else None,
                                       b / 100 if b is not None else None)
            ss[f"{prefix}_limits_per"] = {t: v for t, v in keep.items() if v != (None, None)}
        lim = cn.make(len(selected), lo / 100, hi / 100, per, list(selected), gross, cost,
                      allow_short=short)
        why = cn.feasibility(lim, selected) if selected else []
        if why:
            st.error("No portfolio meets these limits: " + "; ".join(why) + ".")
        return lim


def data_inputs(titles, currencies, base: str, rf_key) -> list:
    """Every cached series a result depends on: the titles, each exchange rate
    the conversion may use (fx.rate_symbols) and the risk-free series (none for
    a custom rate)."""
    from engine import fx
    deps = set(titles)
    for ccy in {fx.major_currency(c)[0] for c in currencies if c}:
        if ccy and ccy != base:
            deps |= fx.rate_symbols(ccy, base)
    if rf_key and rf_key != fr.CUSTOM_RF:
        deps.add(rf_key)
    return sorted(deps)


def data_changed(res: dict) -> bool:
    """True when a cached series behind `res` was rewritten (light check: file
    metadata only, see cache_store.fingerprint)."""
    from data import cache_store as cs
    return "deps" in res and cs.fingerprint(res["deps"]) != res["fp"]


def _calculate(tickers: list, start, end, base: str, rf, rf_txt: str, sig: tuple,
               limits=None, capm_settings=None):
    """Returns panel, estimates, frontier and max-Sharpe portfolio in one step;
    the result (or the reason of the failure) is kept for these inputs."""
    for k in ("mk_frontier", "mk_error", "mk_sel"):
        st.session_state.pop(k, None)
    for k in [k for k in st.session_state if str(k).startswith("mk_zoom_")]:
        del st.session_state[k]                       # zoom of an earlier result
    try:
        if start >= end:
            raise fr.DataError("The start date must be before the end date.")
        with st.spinner("Estimating μ and Σ and computing the frontier..."):
            panel = fr.build_panel(tickers, start, end, base,
                                   (capm_settings or {}).get("adj_only", True))
            from engine.covariance import SAMPLE
            covariance_method = (capm_settings or {}).get("mk_cov_estimator", SAMPLE)
            est = fr.estimate_panel(panel, (capm_settings or {}).get("mk_cov_frequency",
                                                                     "Automatic"),
                                    covariance_method,
                                    (capm_settings or {}).get("mk_cov_index_map"),
                                    (capm_settings or {}).get("adj_only", True))
            mu, sigma, intensity = est.mu, est.sigma, est.intensity
            capm_rows, capm_ccys = {}, []
            historical_mu = mu.copy()
            if capm_settings and capm_settings["mk_estimator"] != "Historical":
                from engine import capm
                mu, capm_rows, capm_ccys = capm.estimate_cached(
                    tickers, end, base, rf.rate, mu, capm_settings,
                    rf_history=fr.rf_history(rf, end))
            front = fr.compute_frontier(mu, sigma, rf=rf.rate, limits=limits)
            comparison, comparison_error = None, None
            if capm_rows and capm_settings.get("mk_capm_compare"):
                try:
                    comparison = fr.compute_frontier(historical_mu, sigma, rf=rf.rate, limits=limits)
                except fr.FrontierError as e:
                    comparison_error = str(e)
            prices = fr.end_prices(panel.titles, panel.prices.index[-1], base)
        from data import cache_store as cs
        index_ccys = [cs.ticker_currency(b) for b in set(est.index_map.values())]
        deps = data_inputs(panel.titles + list({r["benchmark"] for r in capm_rows.values()})
                           + list(set(est.index_map.values())),
                           panel.fx["Currency"].tolist() + capm_ccys + index_ccys, base,
                           st.session_state.get("mk_rf_sel"))
        st.session_state["mk_frontier"] = {
            "deps": deps, "fp": cs.fingerprint(deps),
            "capm_rows": capm_rows, "historical_mu": historical_mu,
            "covariance_method": covariance_method, "covariance_shrinkage": intensity,
            "estimates": est,
            "capm_comparison": comparison, "capm_comparison_error": comparison_error,
            "sig": sig, "panel": panel, "frontier": front, "rf": rf, "rf_txt": rf_txt,
            "names": {t: label(t) for t in panel.titles}, "prices": prices,
            "inputs": {**(capm_settings or {}), "mk_assets": list(tickers), "mk_start": str(start),
                       "mk_end": str(end), "mk_base": base,
                       "mk_rf_sel": st.session_state.get("mk_rf_sel"),
                       **{k: st.session_state.get(k) for k in LIMIT_KEYS
                          if st.session_state.get(k) is not None},
                       "rf_used": {"source": rf.source, "rate": rf.rate,
                                   "effective": rf.effective,
                                   "asof": str(rf.asof.date()) if rf.asof is not None
                                   else None},
                       "mk_rf": float(st.session_state.get("mk_rf", 2.0)),
                       **({"limits": {"lo": list(limits.lo), "hi": list(limits.hi),
                                      "gross": limits.gross,
                                      "borrow_cost": limits.borrow_cost}}
                          if limits is not None and not limits.is_default else {})},
            "limits": limits}
    except fr.DataError as e:                       # the problems are listed per title
        st.session_state["mk_error"] = {"sig": sig, "message": e.message,
                                        "problems": e.problems}
    except (fr.FrontierError, ValueError) as e:
        st.session_state["mk_error"] = {"sig": sig, "message": str(e), "problems": {}}


# --- 2-3. frontier and selected portfolio ---------------------------------------------------------
def chart_frames(front: fr.Frontier, k: int, names: dict, sel=None) -> tuple:
    """(titles, efficient branch, markers, capital market line) for the chart
    (chart_lines, chart_marks)."""
    titles, line, cml = chart_lines(front, names)
    return titles, line, chart_marks(front, k, sel), cml


def chart_lines(front: fr.Frontier, names: dict) -> tuple:
    """(titles, efficient branch, capital market line): what does not depend on
    the selected portfolio. Values are decimals; the branch is split where a
    point failed."""
    vol = np.sqrt(np.diag(front.sigma.to_numpy(float)))
    titles = pd.DataFrame({"Asset": list(front.mu.index),
                           "Name": [names.get(t, t) for t in front.mu.index],
                           "Volatility": vol, "Return": front.mu.to_numpy(float),
                           "Kind": "Asset"})
    rows, seg = [], 0
    for p in front.points:
        if not p.ok:
            seg += 1                                  # never join across a failed point
            continue
        rows.append({"Volatility": p.vol, "Return": p.ret, "Target": p.target,
                     "Segment": seg, "Kind": "Efficient frontier"})
    line = pd.DataFrame(rows, columns=["Volatility", "Return", "Target", "Segment", "Kind"])
    cml = pd.DataFrame(columns=["Volatility", "Return", "Kind"])
    bounds = fr.cml_bounds(front)                    # the single source of the line's extent
    if bounds is not None and bounds[1] > 1e-12:
        a_max, t_vol, t_ret = bounds
        end = fr.cml_point(front, a_max)
        cml = pd.DataFrame({"Volatility": [0.0, t_vol, end.vol],
                            "Return": [front.rf, t_ret, end.ret],
                            "Kind": "Capital market line"})
    return titles, line, cml


def chart_marks(front: fr.Frontier, k: int, sel=None) -> pd.DataFrame:
    """The markers: r_f, minimum variance, max Sharpe and the selected portfolio
    `sel`; without it, k is the index of the selected point among the computed
    frontier points."""
    pts, ti = front.ok_points, front.tangency_index
    if sel is not None and hasattr(sel, "alpha"):    # selection on the capital market line
        kind = ("rf" if abs(sel.alpha) <= 1e-9 else
                ("ms" if abs(sel.alpha - 1) <= 1e-9 else "other"))
        xy = (sel.vol, sel.ret)
    elif sel is not None:                            # any point of the frontier
        kind = ("ms" if ti is not None and abs(sel.ret - pts[ti].ret) <= 1e-9 else
                ("gmv" if abs(sel.ret - pts[0].ret) <= 1e-9 else "other"))
        xy = (sel.vol, sel.ret)
    else:
        kind = "ms" if k == ti else ("gmv" if k == 0 else "other")
        xy = (pts[k].vol, pts[k].ret)
    tag = " (selected)"
    marks = []
    if front.rf is not None:
        marks.append({"Label": "Risk-free rate" + (tag if kind == "rf" else ""),
                      "Kind": RF_KIND, "Volatility": 0.0, "Return": front.rf})
    gmv = pts[0]
    marks.append({"Label": GMV_KIND + (" = max Sharpe" if ti == 0 else "")
                  + (tag if kind == "gmv" or (ti == 0 and kind == "ms") else ""),
                  "Kind": MS_KIND if ti == 0 else GMV_KIND, "Volatility": gmv.vol,
                  "Return": gmv.ret})
    if ti not in (None, 0):
        t = pts[ti]
        marks.append({"Label": "Max Sharpe (optimal)" + (tag if kind == "ms" else ""),
                      "Kind": MS_KIND, "Volatility": t.vol, "Return": t.ret})
    if kind == "other":
        marks.append({"Label": "Selected portfolio", "Kind": SEL_KIND,
                      "Volatility": xy[0], "Return": xy[1]})
    return pd.DataFrame(marks)


def chart_extent(front: fr.Frontier, names: dict) -> tuple:
    """Full axis ranges (decimals): volatility from 0, return covering every
    title, the frontier, r_f and the capital market line."""
    titles, line, marks, cml = chart_frames(front, 0, names)
    xs = [titles["Volatility"], line["Volatility"], cml["Volatility"]]
    ys = [titles["Return"], line["Return"], cml["Return"], marks["Return"]]
    x_hi = max(float(pd.concat(xs).max()), 0.01)
    y_lo, y_hi = float(pd.concat(ys).min()), float(pd.concat(ys).max())
    pad = 0.05 * max(y_hi - y_lo, 0.01)
    return (0.0, x_hi * 1.05), (y_lo - pad, y_hi + pad)


def show_frontier(key: str, front: fr.Frontier, names: dict, p, x_dom=None, y_dom=None):
    """The frontier chart with the selected portfolio `p`: drawn once per result
    and zoom, another portfolio only moves its markers."""
    from app.charts import show_remembered
    marks = chart_marks(front, 0, p)
    # labels in the right half of the plot are written to the left of their
    # point, so a long one ("Max Sharpe (optimal) (selected)") is never cut off
    lo, hi = x_dom or (0.0, max(float(np.sqrt(np.diag(front.sigma.to_numpy(float))).max()), 0.01))
    show_remembered(key, (front.tag, tuple(sorted(names.items())), x_dom, y_dom),
                    lambda: frontier_chart(front, names, x_dom, y_dom),
                    {"marks": marks.assign(Right=marks["Volatility"] > (lo + hi) / 2)})


def frontier_chart(front: fr.Frontier, names: dict, x_dom=None, y_dom=None):
    """The frontier, its titles and the capital market line; the markers are the
    table "marks" (show_frontier). x_dom / y_dom: zoomed axis ranges (decimals);
    marks outside are clipped."""
    import altair as alt

    from app.charts import _white, halo_text
    titles, line, cml = chart_lines(front, names)
    marks = alt.NamedData("marks")
    color = alt.Color("Kind:N", scale=alt.Scale(domain=KINDS, range=COLORS),
                      legend=alt.Legend(title=None, orient="bottom", columns=alt.ExprRef(
                          # as many columns as the chart width holds (phones: 1-2)
                          "width >= 560 ? 4 : (width >= 260 ? 2 : 1)")))
    xs = (alt.Scale(domain=list(x_dom), nice=False) if x_dom
          else alt.Scale(zero=True, nice=True))
    ys = alt.Scale(domain=list(y_dom), nice=False) if y_dom else alt.Scale(zero=False, nice=True)
    x = alt.X("Volatility:Q", title="Estimated annual volatility",
              axis=alt.Axis(format=".0%", tickCount=10), scale=xs)
    y = alt.Y("Return:Q", title="Estimated annual return", axis=alt.Axis(format=".0%"),
              scale=ys)
    pct = {"format": ".2%"}
    tip = [alt.Tooltip("Return:Q", title="Estimated return", **pct),
           alt.Tooltip("Volatility:Q", title="Volatility", **pct)]
    layers = [
        alt.Chart(titles).mark_circle(size=70, opacity=0.8, clip=True).encode(
            x=x, y=y, color=color, tooltip=["Asset:N", "Name:N", *tip]),
        alt.Chart(line).mark_line(strokeWidth=2.5, clip=True).encode(
            x=x, y=y, color=color, detail="Segment:N", order="Target:Q"),
        alt.Chart(line).mark_circle(size=22, clip=True).encode(x=x, y=y, color=color, tooltip=tip),
    ]
    if not cml.empty:
        layers.append(alt.Chart(cml).mark_line(strokeWidth=2, strokeDash=[6, 4], clip=True).encode(
            x=x, y=y, color=color))
    layers += [
        alt.Chart(marks).mark_point(filled=True, size=260, opacity=1, clip=True).encode(
            x=x, y=y, color=color,
            shape=alt.Shape("Kind:N", legend=None, scale=alt.Scale(
                domain=list(SHAPES), range=list(SHAPES.values()))),
            tooltip=["Label:N", *tip]),
    ]
    label = alt.Chart(marks).encode(x=x, y=y, text="Label:N")
    under, over = halo_text(label, align=alt.ExprRef("datum.Right ? 'right' : 'left'"),
                            dx=alt.ExprRef("datum.Right ? -14 : 12"), dy=-12, fontSize=12,
                            fontWeight="bold", clip=True)
    layers += [under, over.encode(color=color)]
    return _white(alt.layer(*layers).properties(height=480))


CASH_LEND, CASH_BORROW = "Risk-free asset (lent at r_f)", "Borrowing at r_f"
CASH_LEFT = "Cash left over (whole shares)"
ZERO_W = 1e-12                       # weights at or below this are not held


def _title(x: str, names: dict) -> str:
    return f"{x} — {names.get(x, x)}" if names.get(x, x) != x else x


def weights_table(p, names: dict, capital: float | None = None, prices=None,
                  whole: bool = True, base: str = "") -> tuple:
    """(table, allocation or None, note). Title | Weight (titles held only, largest
    first) | the risk-free part on the capital market line (negative = borrowing)
    | Total; with a capital also the amounts and, from the end-date prices, the
    share quantities and the actual amounts and weights. Full-precision values:
    only the display rounds them."""
    from engine import allocation
    held = p.weights[p.weights.abs() > ZERO_W]        # negative: short (limits)
    cash = float(getattr(p, "cash", 0.0) or 0.0)
    rows = [{"Asset": _title(x, names), "Ticker": x, "Weight": float(v)} for x, v in held.items()]
    if abs(cash) > ZERO_W:
        rows.append({"Asset": CASH_LEND if cash > 0 else CASH_BORROW, "Ticker": "",
                     "Weight": cash})
    t = pd.DataFrame(rows, columns=["Asset", "Ticker", "Weight"])
    alloc, note = None, ""
    if capital is not None:
        cur = f" ({base})" if base else ""
        t[f"Amount{cur}"] = t["Weight"] * capital
        if prices is not None:
            px = prices.table["Price"] if not prices.table.empty else pd.Series(dtype=float)
            try:
                alloc = allocation.allocate(held / held.sum(), px, capital, cash, 0.0,
                                    "whole" if whole else "fractional")
            except ValueError as e:
                note = f"Share quantities not computed: {e}."
        if alloc is not None:
            tab = alloc.table
            t[f"Price{cur}"] = t["Ticker"].map(tab["Price"])
            t["Shares"] = t["Ticker"].map(tab["Shares"])
            t[f"Actual amount{cur}"] = t["Ticker"].map(tab["Invested"])
            left = float(alloc.remaining_cash)
            is_cash = t["Ticker"] == ""
            if is_cash.any():
                t.loc[is_cash, f"Actual amount{cur}"] = left
            elif abs(left) > 1e-9:
                t = pd.concat([t, pd.DataFrame([{"Asset": CASH_LEFT, "Ticker": "",
                                                 "Weight": 0.0, f"Amount{cur}": 0.0,
                                                 f"Actual amount{cur}": left}])],
                              ignore_index=True)
            t["Actual weight"] = t[f"Actual amount{cur}"] / capital
    if (held < 0).any():
        from engine import constraints as cn
        e = cn.exposures(held)
        note = (note + " " if note else "") + (
            f"Exposure of the risky assets: long {e['long']:.2%}, short {e['short']:.2%}, "
            f"net {e['net']:.2%}, gross {e['gross']:.2%}. Short weights are theoretical "
            "positions (borrow availability, margin and recalls not modelled).")
    t = t.sort_values("Weight", ascending=False, kind="mergesort").reset_index(drop=True)
    total = {"Asset": "Total", "Ticker": "", "Weight": float(t["Weight"].sum())}
    for c in t.columns:
        if c.startswith(("Amount", "Actual amount", "Actual weight")):
            total[c] = float(t[c].sum())
    t = pd.concat([t, pd.DataFrame([total])], ignore_index=True)
    return t.drop(columns="Ticker"), alloc, note


ASSET_WIDTH = 220             # px, at most


def table_config(tab: pd.DataFrame, whole: bool = True) -> dict:
    """Column formats of the selected-portfolio table (also used by the Saved tab)."""
    cfg = {c: money_col() for c in tab.columns
           if c.startswith(("Amount", "Actual amount", "Price"))}
    cfg["Weight"] = pct_col()
    # a long name never pushes the weights out of sight (in full on a click)
    cfg["Asset"] = st.column_config.TextColumn(width=ASSET_WIDTH)
    if "Actual weight" in tab:
        cfg["Actual weight"] = pct_col()
    if "Shares" in tab:
        cfg["Shares"] = st.column_config.NumberColumn(format="%d" if whole else "%.4f")
    return cfg


def saved_table(data: dict) -> pd.DataFrame:
    """The table of a saved portfolio, as shown when it was saved. Portfolios
    saved before the table was stored are rebuilt from their allocation; older
    analyses show their weights only."""
    if data.get("table"):
        return pd.DataFrame(data["table"]).rename(columns={"Title": "Asset"})  # older saves
    w = {k: float(v) for k, v in (data.get("combined_weights") or data.get("weights")
                                  or {}).items()}
    cash = sum(v for k, v in w.items() if k in ("Cash", "Cash (r_f)"))
    held = {k: v for k, v in w.items() if k not in ("Cash", "Cash (r_f)") and v > ZERO_W}
    a = data.get("allocation") or {}
    cur = f" ({data['base_currency']})" if data.get("base_currency") else ""
    rows = []
    for t, v in held.items():
        r = {"Asset": _title(t, {t: label(t)}), "Weight": v}
        if a:
            cap, val = float(a["capital"]), float(a.get("value", a["capital"]))
            n = float(a.get("shares", {}).get(t, 0.0))
            act = float(a.get("actual_weights", {}).get(t, 0.0)) * val
            r.update({f"Amount{cur}": v * cap, f"Price{cur}": act / n if n else np.nan,
                      "Shares": n, f"Actual amount{cur}": act, "Actual weight": act / cap})
        rows.append(r)
    if a:
        cap, left = float(a["capital"]), float(a.get("remaining_cash", 0.0))
        if abs(cash) > ZERO_W or abs(left) > 1e-9:
            name = (CASH_LEND if cash > 0 else CASH_BORROW) if abs(cash) > ZERO_W else CASH_LEFT
            rows.append({"Asset": name, "Weight": cash, f"Amount{cur}": cash * cap,
                         f"Actual amount{cur}": left, "Actual weight": left / cap})
    elif abs(cash) > ZERO_W:
        rows.append({"Asset": CASH_LEND if cash > 0 else CASH_BORROW, "Weight": cash})
    t = pd.DataFrame(rows)
    if t.empty:
        return pd.DataFrame(columns=["Asset", "Weight"])
    t = t.sort_values("Weight", ascending=False, kind="mergesort").reset_index(drop=True)
    total = {"Asset": "Total", "Weight": float(t["Weight"].sum())}
    for c in t.columns:
        if c.startswith(("Amount", "Actual amount", "Actual weight")):
            total[c] = float(t[c].sum())
    return pd.concat([t, pd.DataFrame([total])], ignore_index=True)


def short_name(p, on_cml: bool, kind: str) -> str:
    """Short name of the selected point (the Objective of a saved portfolio)."""
    if kind == "ms":
        return "Max Sharpe"
    if on_cml:
        return "Risk-free only" if kind == "rf" else f"CML α = {p.alpha:.2%}"
    return "Min variance" if kind == "gmv" else f"Frontier {p.ret:.2%}"


def saved_report(res: dict, p, sel_kind: str, capital: float, alloc,
                 table: pd.DataFrame | None = None, whole: bool = True) -> dict:
    """The selected portfolio as a saved analysis (read by the Saved tab)."""
    panel, front = res["panel"], res["frontier"]
    rf = front.rf
    held = p.weights[p.weights.abs() > ZERO_W]        # negative: short (limits)
    cash = float(getattr(p, "cash", 0.0) or 0.0)
    sr = p.sharpe(rf) if rf is not None else float("nan")
    rep = {
        "kind": "frontier", "calc_version": _CALC_VERSION,
        "alpha": float(p.alpha) if hasattr(p, "alpha") else None,
        "data_fingerprint": fr.fingerprint(panel.R),
        "objective": sel_kind,
        "weights": {k: float(v) for k, v in (held / held.sum()).items()},
        "combined_weights": {**{k: float(v) for k, v in held.items()},
                             **({"Cash (r_f)": cash} if abs(cash) > ZERO_W else {})},
        "cash_share": cash,
        "expected_return": float(p.ret), "volatility": float(p.vol),
        "sharpe": float(sr) if np.isfinite(sr) else None,
        "risk_free_rate": rf, "risk_free": res["rf_txt"],
        **fr.price_provenance(panel), "base_currency": panel.base,
        "effective_period": [str(panel.prices.index[0].date()),
                             str(panel.prices.index[-1].date())],
        "observations": panel.T,
        "constraints": ["Long-only, fully invested risky portfolio: Σw = 1, w ≥ 0."
                        if res.get("limits") is None or res["limits"].is_default
                        else "Risky portfolio with weight limits: " + res["limits"].describe(),
                        "Rest of the capital at r_f (negative = borrowing)."
                        if abs(cash) > ZERO_W else "No position at r_f."],
        "estimation": (res["inputs"].get("mk_estimator", "Historical") + " expected returns; "
                       + res.get("covariance_method", "Historical sample") + " covariance "
                       + ("from weekly returns ×52"
                          if getattr(res.get("estimates"), "frequency", "Daily") == "Weekly"
                          else "×252")),
        "covariance_frequency": getattr(res.get("estimates"), "frequency", "Daily"),
        "covariance_estimator": res.get("covariance_method", "Historical sample"),
        "covariance_observations": getattr(res.get("estimates"), "observations", panel.T),
        "covariance_shrinkage": res.get("covariance_shrinkage"),
        "capm_diagnostics": res.get("capm_rows", {}),
        "asset_expected_returns": {k: float(v) for k, v in front.mu.items()},
        "asset_volatilities": {k: float(np.sqrt(front.sigma.at[k, k]))
                               for k in front.sigma.index},
        "assets": list(panel.titles),
        "settings": dict(res["inputs"]),
    }
    if table is not None:                             # the table exactly as shown
        rep["table"] = pd.DataFrame(table).astype(object).where(pd.notna(table), None) \
            .to_dict(orient="records")
        rep["whole_shares"] = bool(whole)
    if alloc is not None:
        tab = alloc.table
        rep["allocation"] = {"mode": alloc.mode, "capital": capital,
                             "invested": float(alloc.invested), "costs": 0.0,
                             "remaining_cash": float(alloc.remaining_cash),
                             "value": float(alloc.value),
                             "shares": {k: float(v) for k, v in tab["Shares"].items() if v},
                             "actual_weights": {k: float(v) for k, v in
                                                tab["Actual weight"].items() if v},
                             "cash_weight": float(alloc.cash_weight)}
    return rep


TOL_KIND = 1e-9                      # alpha / return closer than this: the named point


def _space(front: fr.Frontier) -> dict:
    """Where the selected portfolio moves: the capital market line (x = alpha)
    or, without a max-Sharpe portfolio, the efficient frontier (x = return)."""
    b = fr.cml_bounds(front)
    if b is not None:
        a_max, sv, sm = b
        rf = front.rf
        return {"cml": True, "ret": (rf, rf + a_max * (sm - rf)), "vol": (0.0, a_max * sv),
                "x0": 1.0}
    pts = front.ok_points
    ti = front.tangency_index
    return {"cml": False, "ret": (pts[0].ret, pts[-1].ret), "vol": (pts[0].vol, pts[-1].vol),
            "x0": pts[ti].ret if ti is not None else pts[0].ret}


def _point(front: fr.Frontier, sp: dict, x: float):
    """The selected portfolio for the canonical x (alpha on the CML, return on the
    frontier); frontier points are solved once and kept for the session."""
    if sp["cml"]:
        return fr.cml_point(front, x)
    memo = st.session_state.setdefault("_mk_pt_memo", {})
    key = (front.tag, round(float(x), 15))
    if key not in memo:
        memo.clear()
        memo[key] = fr.frontier_point(front, x)
    return memo[key]


def _x_from(front: fr.Frontier, sp: dict, field: str, pct: float) -> float:
    """Canonical x for a typed / dragged target (field 'ret' or 'vol', in %)."""
    v = float(pct) / 100.0
    lo, hi = sp[field]
    v = min(max(v, lo), hi)
    if sp["cml"]:
        a_max, sv, sm = fr.cml_bounds(front)
        a = (v - front.rf) / (sm - front.rf) if field == "ret" else v / sv
        return min(max(a, 0.0), a_max)
    return v if field == "ret" else fr.frontier_point_for_vol(front, v).ret


def _show(p):
    """Put the four target widgets on the point p (bars: 2 decimals, inputs: 4)."""
    st.session_state["mk_ret_bar"] = round(p.ret * 100, 2)
    st.session_state["mk_vol_bar"] = round(p.vol * 100, 2)
    st.session_state["mk_ret_num"] = round(p.ret * 100, 6)
    st.session_state["mk_vol_num"] = round(p.vol * 100, 6)


def _on_target(key: str):
    """on_change of a bar or an input: the other three follow."""
    res = st.session_state.get("mk_frontier")
    if res is None:
        return
    front = res["frontier"]
    sp = _space(front)
    field = "ret" if key.startswith("mk_ret") else "vol"
    x = _x_from(front, sp, field, st.session_state[key])
    st.session_state["mk_sel"] = {"tag": front.tag, "x": x}
    _show(_point(front, sp, x))


def _to_optimal():
    res = st.session_state.get("mk_frontier")
    if res is not None:
        front = res["frontier"]
        sp = _space(front)
        st.session_state["mk_sel"] = {"tag": front.tag, "x": sp["x0"]}
        _show(_point(front, sp, sp["x0"]))


def _kind(front: fr.Frontier, sp: dict, p) -> str:
    if sp["cml"]:
        return "rf" if abs(p.alpha) <= TOL_KIND else ("ms" if abs(p.alpha - 1) <= TOL_KIND
                                                      else "other")
    ti = front.tangency_index
    if ti is not None and abs(p.ret - front.ok_points[ti].ret) <= TOL_KIND:
        return "ms"
    return "gmv" if abs(p.ret - front.gmv.ret) <= TOL_KIND else "other"


@st.fragment
def _results():
    """Efficient frontier + selected portfolio. The bars and the typed targets
    rerun only this block: on the capital market line the point is exact
    (alpha from the target), on the frontier it is solved for the exact target."""
    res = st.session_state.get("mk_frontier")
    if res is None:
        return
    front, names, rf = res["frontier"], res["names"], res["frontier"].rf
    sp = _space(front)
    on_cml = sp["cml"]
    st.subheader("Efficient frontier")
    chart_area, side = st.columns([2, 1], gap="large")
    summary = side.container()                           # filled once the targets are known
    sel = st.session_state.get("mk_sel")
    pick = st.session_state.pop("_mk_pick", None)      # a loaded portfolio: its point again
    if sel is None or sel["tag"] != front.tag or pick:
        x = sp["x0"]
        if pick:
            if on_cml and pick.get("alpha") is not None:
                x = min(max(float(pick["alpha"]), 0.0), fr.cml_bounds(front)[0])
            elif pick.get("ret") is not None:
                x = _x_from(front, sp, "ret", float(pick["ret"]) * 100)
        sel = {"tag": front.tag, "x": x}
        st.session_state["mk_sel"] = sel
        _show(_point(front, sp, x))
    p = _point(front, sp, sel["x"])
    where = ("on the capital market line, from r_f (no risk) through the max-Sharpe "
             "portfolio to the highest estimated return of the assets (borrowing at r_f)"
             if on_cml else "on the efficient frontier")
    if len(front.ok_points) > 1:
        (r0, r1), (v0, v1) = sp["ret"], sp["vol"]
        fl = lambda v: np.floor(v * 1e4) / 100
        ce = lambda v: np.ceil(v * 1e4) / 100
        b1, b2 = side.columns([2, 1], vertical_alignment="bottom")
        b1.slider("Target annual return (%)", float(fl(r0)), float(ce(r1)),
                  step=0.01, key="mk_ret_bar", on_change=_on_target, args=("mk_ret_bar",),
                  help=f"Choose a target expected return {where}. Volatility updates with the selected portfolio.")
        b2.number_input("Type it (%)", min_value=r0 * 100, max_value=r1 * 100, step=0.01,
                        format="%.4f", key="mk_ret_num", on_change=_on_target,
                        args=("mk_ret_num",), help="Target expected annual return, in percent.")
        b3, b4 = side.columns([2, 1], vertical_alignment="bottom")
        b3.slider("Target annual volatility (%)", float(fl(v0)), float(ce(v1)),
                  step=0.01, key="mk_vol_bar", on_change=_on_target, args=("mk_vol_bar",),
                  help=f"The same portfolios chosen by their estimated volatility ({where}). "
                       "Moves the return too.")
        b4.number_input("Type it (%) ", min_value=v0 * 100, max_value=v1 * 100, step=0.01,
                        format="%.4f", key="mk_vol_num", on_change=_on_target,
                        args=("mk_vol_num",), help="Target annual volatility, in percent.")
        side.button(":material/restart_alt: Optimal portfolio (max Sharpe)" if front.tangency is not None
                  else ":material/restart_alt: Global minimum variance", key="btn_to_optimal", on_click=_to_optimal)
    else:
        side.info(front.single_note)
    kind = _kind(front, sp, p)
    with chart_area:
        (x0, x1), (y0, y1) = chart_extent(front, names)
        plot = st.container()
        with st.popover(":material/zoom_in: Zoom"):      # a new result (tag): the full chart again
            zx = st.slider("Zoom: estimated annual volatility (%)", 0.0, round(x1 * 100, 1),
                           (0.0, round(x1 * 100, 1)), step=0.1, key=f"mk_zoom_x_{front.tag}",
                           help="Range of the x axis; drag both ends to zoom in. Volatility "
                                "never goes below 0.")
            zy = st.slider("Zoom: estimated annual return (%)", round(y0 * 100, 1),
                           round(y1 * 100, 1), (round(y0 * 100, 1), round(y1 * 100, 1)),
                           step=0.1, key=f"mk_zoom_y_{front.tag}", help="Range of the y axis.")
        with plot:
            show_frontier("mk_frontier", front, names, p, x_dom=(zx[0] / 100, zx[1] / 100),
                          y_dom=(zy[0] / 100, zy[1] / 100))
        flat = fr.near_riskless(front.mu, front.sigma)
        if flat:
            st.info("Almost riskless asset(s): " + ", ".join(
                f"**{t}** (estimated return {r:.2%}, volatility {v:.2%})" for t, r, v in flat)
                + ". Mixing it with the risky assets moves almost along a straight line, so the "
                  "low end of the frontier looks like a line rather than a curve (it behaves "
                  "like a risk-free asset). Deselect it to see the frontier of the risky "
                  "assets only.")
        st.caption("Hover over a dot for the asset. Solid line: efficient branch of the "
                   "long-only frontier of the assets (minimum estimated volatility for each "
                   "estimated return from the global minimum-variance portfolio up; r_f plays "
                   "no part in it). Dashed line: capital market line from r_f through the "
                   "max-Sharpe portfolio; the selected portfolio moves along it.")
        if front.tangency_note:
            st.warning("No optimal (max-Sharpe) portfolio, so no capital market line: "
                       + front.tangency_note + ". The targets move along the efficient frontier.")
        if front.failed:
            st.warning(f"{len(front.failed)} of {len(front.points)} frontier points could not "
                       "be computed; they are not drawn and the line is interrupted there: "
                       + "; ".join(f"target {q.target:.2%} ({q.message})" for q in front.failed)
                       + ".")
    comparison = res.get("capm_comparison")
    if comparison is not None:
        import altair as alt
        st.subheader("Expected-return estimator comparison")
        models = [("Historical", comparison), (res["inputs"]["mk_estimator"], front)]
        curves = pd.concat([f.table().loc[lambda d: d["OK"]].assign(Estimator=name)
                            for name, f in models], ignore_index=True)
        st.altair_chart(alt.Chart(curves).mark_line().encode(
            x=alt.X("Volatility:Q", axis=alt.Axis(format=".1%")),
            y=alt.Y("Return:Q", axis=alt.Axis(format=".1%")), color="Estimator:N",
            order="Target:Q", tooltip=["Estimator:N", alt.Tooltip("Return:Q",format=".2%"),
                                        alt.Tooltip("Volatility:Q",format=".2%")]), width="stretch")
        st.caption("Both frontiers use the same assets, covariance, constraints and risk-free rate. The difference comes from how each model estimates expected return.")
        rows = []
        for name, f in models:
            if f.tangency is not None:
                rows.append({"Estimator": name, "Expected return (own model)": f.tangency.ret,
                             "Volatility": f.tangency.vol, "Sharpe": f.tangency.sharpe(rf)})
        if rows:
            show_df(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
                "Expected return (own model)":pct_col(), "Volatility":pct_col()})
    elif res.get("capm_comparison_error"):
        st.warning("Historical comparison unavailable: " + res["capm_comparison_error"])
    if on_cml:
        a = p.alpha
        if kind == "rf":
            what = f"Only the risk-free asset: estimated return r_f = {rf:.2%}, no risk."
        elif kind == "ms":
            what = ("Optimal portfolio: the maximum Sharpe ratio for r_f = "
                    f"{rf:.2%} (where the capital market line touches the frontier), "
                    "fully invested in the assets.")
        elif a < 1:
            what = (f"On the capital market line: {a:.2%} in the max-Sharpe portfolio and "
                    f"{1 - a:.2%} lent at r_f = {rf:.2%}.")
        else:
            what = (f"On the capital market line: {a:.2%} in the max-Sharpe portfolio, "
                    f"financed by borrowing {a - 1:.2%} of the capital at r_f = {rf:.2%} "
                    "(leverage).")
    else:
        what = {"ms": "Optimal portfolio: the maximum Sharpe ratio.",
                "gmv": "Global minimum-variance portfolio."}.get(
            kind, f"Minimum-variance portfolio with an estimated annual return of {p.ret:.4%}.")
    sr = p.sharpe(rf) if rf is not None else float("nan")
    with summary:
        st.write("#### Selected portfolio")
        st.caption(what)
        metric_row([("Estimated annual return", f"{p.ret:.2%}"),
                    ("Estimated annual volatility", f"{p.vol:.2%}",
                     f"Estimated annual variance σ² = {p.vol ** 2:.6f}."),
                    ("Sharpe ratio", f"{sr:.2f}" if np.isfinite(sr) else "—",
                     f"(μp − r_f) / σp with r_f = {rf:.2%} p.a." if rf is not None else None)])
    base = res["panel"].base
    st.subheader("Allocation")
    a1, a2, _ = st.columns([1, 1, 2], vertical_alignment="bottom")
    capital = a1.number_input(f"Capital ({base})", min_value=1.0, value=10_000.0,
                              step=1_000.0, key="mk_capital",
                              help="Amount to invest, in the analysis currency.")
    whole = a2.toggle("Whole shares", value=True, key="mk_whole",
                      help="On: whole shares (greedy heuristic: floor of each target, then "
                           "one share at a time where the gap is largest while cash allows). "
                           "Off: fractional shares, actual = target.")
    tab, alloc, alloc_note = weights_table(p, names, capital, res.get("prices"), whole, base)
    show_df(tab, hide_index=True, width="stretch",
                column_config=table_config(tab, whole))
    st.download_button(":material/download: Download this table (CSV)", tab.to_csv(index=False).encode("utf-8"),
                       file_name="selected_portfolio.csv", mime="text/csv",
                       key="mk_dl_selected")
    notes = ["Assets with zero weight are not listed. Weights rounded to 0.01% for display "
             "only; return, volatility, Sharpe ratio and the chart use the full-precision "
             "weights."]
    ep = res.get("prices")
    if alloc is not None:
        d = ep.table["Date"].max() if ep is not None and not ep.table.empty else None
        notes.append("Shares at the Close of the last date ≤ the end of the sample"
                     + (f" ({pd.Timestamp(d).date()})" if d is not None else "")
                     + f", converted to {base}; no transaction costs. Actual weight = actual "
                       "amount / capital.")
    elif alloc_note:
        notes.append(alloc_note)
    if ep is not None and ep.missing:
        notes.append("No end-date price for " + "; ".join(f"{t} ({r})"
                                                         for t, r in ep.missing.items()) + ".")
    if on_cml:
        notes.append("Every portfolio on the capital market line holds the assets in the same "
                     "proportions as the max-Sharpe portfolio, so its Sharpe ratio is the same.")
    if getattr(p, "unique", None) is False:
        notes.append("Other weights give the same variance (see Data and method): these "
                     "weights are one of several solutions.")
    if "weight limits" in (getattr(p, "method", "") or ""):
        notes.append("Computed under the weight limits (they apply to the risky portfolio) by "
                     "a convex QP solver; optimality certified by the KKT conditions.")
    elif (getattr(p, "method", "") or "") == fr.CLA_METHOD and front.limits is not None:
        notes.append("Computed under the weight limits (they apply to the risky portfolio) by "
                     "the critical line algorithm (exact corner portfolios); optimality "
                     "certified by the KKT conditions.")
    elif getattr(p, "certified", True) is False:
        notes.append("Optimality of this point is not certified: " + (p.message or "—") + ".")
    st.caption(" ".join(notes))
    analytics_block(res, p, names)
    _var_block(res, p, capital, oos=lambda: oos_returns(res, p, kind, on_cml))
    # --- save (the end of the page)
    st.subheader("Save portfolio")
    s1, s2 = st.columns([3, 1], vertical_alignment="bottom")
    name = s1.text_input("Portfolio name", key="mk_save_name", placeholder="e.g. max_sharpe_5y")
    if s2.button(":material/save: Save portfolio", key="btn_save_portfolio", width="stretch"):
        from data import saved_portfolios
        if not name.strip():
            st.warning("Enter a name first.")
        else:
            try:
                saved_portfolios.save_new(name, saved_report(
                    res, p, short_name(p, on_cml, kind), capital, alloc, tab, whole))
                st.success(f"Saved '{name.strip()}': see the Saved portfolios tab.")
            except (ValueError, TimeoutError) as e:
                st.error(str(e))


def portfolio_daily_returns(R: pd.DataFrame, p, rf,
                            borrow_cost: float = 0.0) -> pd.Series:
    """Daily returns of the selected portfolio on the sample dates: titles at
    their weights (held constant), plus the part at r_f (rf / 252 a day; negative
    = borrowing at r_f), minus the short borrow cost (borrow_cost / 252 a day on
    the short notional), on the same scale as the optimizer. `rf`: one annual
    rate, or a Series of annual rates on R's dates (the rate of each day's
    return). R comes from Adjusted Close prices, which already include
    dividends: none are added."""
    w = p.weights.reindex(R.columns).fillna(0.0).to_numpy(float)
    cash = float(getattr(p, "cash", 0.0) or 0.0)
    r_f = (pd.Series(rf).reindex(R.index).to_numpy(float) if isinstance(rf, pd.Series)
           else (rf or 0.0))
    daily = cash * r_f - borrow_cost * float(np.maximum(-w, 0.0).sum())
    return pd.Series(R.to_numpy(float) @ w + daily / 252.0, index=R.index)


def _rf_at_split(rf, cut, base):
    """The r_f known at the split date: the latest value of the same market
    series on or before `cut`, with the conventions of the rest of the app
    (rates.from_series); a custom rate is kept. Raises ValueError, with the
    reason, if the series has no usable value then."""
    from engine import rates
    key = getattr(rf, "source", None)
    if rf is None or key not in rates.RATE_SERIES:
        return rf
    from data import cache_store as cs
    name = rates.RATE_SERIES[key].name.split(" — ")[0]
    q = cs.load_column(key, "Close")
    try:
        if q is None or q.dropna().empty:
            raise ValueError(f"{name} is not in the cache.")
        return rates.from_series(key, q, end=cut, rule="latest", base=base, published=True)
    except ValueError as e:
        raise ValueError(f"Out-of-sample check unavailable: no usable {name} value at the split "
                         f"date {pd.Timestamp(cut).date()} ({e}). Choose a custom rate or a "
                         "longer sample.") from None


def _rf_by_period(rf, rf_cut, dates, cut):
    """Annual r_f of each evaluation return: the rate already known at the
    START of its period (the previous date; for the first, the split date),
    carried forward from the last quote; a custom rate is constant."""
    if rf_cut is None:
        return None
    hist = fr.rf_history(rf) if getattr(rf_cut, "source", "manual") != "manual" else None
    if hist is None or hist.empty:
        return pd.Series(rf_cut.rate, index=dates)
    prev = pd.DatetimeIndex([pd.Timestamp(cut)]).append(dates[:-1])
    known = hist.reindex(prev, method="ffill").to_numpy(float)
    return pd.Series(known, index=dates).fillna(rf_cut.rate)


def oos_returns(res: dict, p, kind: str, on_cml: bool):
    """Out-of-sample daily returns of the selection RULE: μ, Σ, the frontier
    and the portfolio are estimated again on the first 70% of the common dates
    with the same settings (estimators, covariance frequency, limits) and the
    r_f known at the split date (_rf_at_split), and the resulting weights are
    held over the remaining dates, the cash part earning the rate known at the
    start of each day (_rf_by_period). The α or target return of the selection
    comes from the full-sample choice (a limitation, stated in the
    description). Returns (returns, description) or raises DataError /
    FrontierError / ValueError."""
    panel, front = res["panel"], res["frontier"]
    inputs = res.get("inputs", {})
    train, test = fr.split_panel(panel)
    est = fr.estimate_panel(train, inputs.get("mk_cov_frequency", "Automatic"),
                            res.get("covariance_method"), inputs.get("mk_cov_index_map"),
                            inputs.get("adj_only", True))
    mu = est.mu
    cut = train.prices.index[-1]
    rf = res["rf"]
    rf_cut = _rf_at_split(rf, cut, panel.base)          # known at the split, not at the end
    if inputs.get("mk_estimator", "Historical") != "Historical":
        from engine import capm
        mu, _, _ = capm.estimate_cached(panel.titles, cut, panel.base, rf_cut.rate, est.mu,
                                        inputs, rf_history=fr.rf_history(rf, cut))
    tf = fr.compute_frontier(mu, est.sigma, rf=None if front.rf is None else rf_cut.rate,
                             limits=res.get("limits"))
    rule = "cml" if on_cml and kind == "other" else kind
    q, why = fr.same_rule_weights(tf, rule, alpha=getattr(p, "alpha", None), target=p.ret)
    if q is None:
        raise fr.FrontierError(why)
    lim = front.limits
    cash_rf = _rf_by_period(rf, rf_cut, test.index, cut) if front.rf is not None else None
    r = portfolio_daily_returns(test, q, cash_rf, lim.borrow_cost if lim is not None else 0.0)
    what = {"ms": "max-Sharpe portfolio", "gmv": "minimum-variance portfolio",
            "cml": f"α = {getattr(q, 'alpha', 0):.0%} in the max-Sharpe portfolio",
            "other": f"frontier portfolio with the target return {p.ret:.2%}"}[rule]
    desc = (f"Weights estimated on {train.prices.index[0].date()} → "
            f"{train.prices.index[-1].date()} ({what} of that sample, same settings), held "
            f"over {test.index[0].date()} → {test.index[-1].date()} ({len(test)} daily "
            "returns never seen by the estimation).")
    if front.rf is not None and rf_cut is not None:
        desc += (f" r_f of the estimation: {rf_cut.rate:.2%} p.a., "
                 + ("custom." if getattr(rf_cut, "source", "manual") == "manual" else
                    f"the value known at the split ({rf_cut.asof.date()}).")
                 + " Cash (or debt) earns, each day, the rate known at the start of that day.")
        desc += "".join(" " + n for n in getattr(rf_cut, "notes", []) if "days before" in n)
    if rule in ("cml", "other"):
        desc += (" Limitation: the " + ("share α" if rule == "cml" else "target return")
                 + " is the one chosen on the full-sample frontier, so that choice has seen "
                   "the evaluation dates.")
    return r, desc


HEATMAP_MAX = 60      # titles: above, the cells are unreadable (and the data too large)


def analytics_block(res: dict, p, names: dict, prefix="mk"):
    """Analytics of the selected portfolio, built only when opened: how its
    volatility splits among the titles, the correlations of the covariance the
    optimiser used, and its growth and drawdown over the sample next to 1/n."""
    exp = st.expander(":material/analytics: Portfolio analytics — risk split, correlations, track record",
                      key=f"{prefix}_analytics_open", on_change="rerun")
    if not exp.open:
        return
    from app.charts import (
        RISK_PAIR,
        correlation_heatmap,
        pair_data,
        risk_split_chart,
        show_remembered,
        track_chart,
        track_data,
    )
    from engine import portfolio_analytics as pa
    panel, front = res["panel"], res["frontier"]
    sigma = front.sigma
    w = p.weights.reindex(sigma.index).fillna(0.0)
    with exp:
        rc = pa.risk_contributions(w, sigma)
        risky = w[np.abs(w) > 1e-9]
        if rc.empty:
            st.info("Only the risk-free asset: no risk to split.")
        else:
            top = rc.iloc[0]
            metric_row([
                ("Effective number of assets", f"{pa.effective_titles(risky):.1f}",
                 "1 / Σw², with the risky weights rescaled to sum to 1: "
                 f"{len(risky)} would mean equal weights, 1 a single asset."),
                ("Diversification ratio", f"{pa.diversification_ratio(w, sigma):.2f}",
                 "Σ|wᵢ|σᵢ / σp: the weighted volatility of the assets over the portfolio "
                 "volatility. 1 = no benefit from the correlations; 1.5 = the correlations "
                 "remove a third of the stand-alone risk."),
                ("Largest share of risk", f"{top['Share of risk']:.1%}",
                 f"{names.get(top['Ticker'], top['Ticker'])}: weight {top['Weight']:.1%}.")])
            st.markdown("**Where the risk comes from**")
            held = list(rc["Ticker"])                          # the largest risk first
            show_remembered(f"{prefix}_risk_split", tuple(held), lambda: risk_split_chart(held),
                            pair_data(rc, RISK_PAIR, names))
            st.caption("Share of risk = wᵢ(Σw)ᵢ / σp², the Euler split of the estimated "
                       "volatility: the shares add up to exactly 100% (cash adds none). A "
                       "red bar longer than the blue one: the asset brings more risk than "
                       "capital; a negative share: it hedges the rest of the portfolio.")
        if len(sigma) > HEATMAP_MAX:
            st.caption(f"Correlation map not drawn for more than {HEATMAP_MAX} assets "
                       "(unreadable cells).")
        elif len(sigma) >= 2:
            st.markdown("**Correlations of the covariance used**")
            show_remembered(f"{prefix}_corr", (front.tag, tuple(names.items())),
                            lambda: correlation_heatmap(pa.implied_correlation(sigma), names))
            st.caption("ρᵢⱼ = Σᵢⱼ / (σᵢσⱼ) of the estimated covariance the optimiser used "
                       "(after shrinkage or the index model, when chosen), not of raw daily "
                       "prices. Low or negative correlations are what diversification "
                       "feeds on.")
        st.markdown("**Track record over the sample — in-sample**")
        lim = front.limits
        r = portfolio_daily_returns(panel.R, p, front.rf,
                                    lim.borrow_cost if lim is not None else 0.0)
        ew = panel.R.mean(axis=1)
        track = pa.track_record({"Selected portfolio": r, "Equal weight (1/n)": ew},
                                panel.prices.index[0])
        log = st.toggle("Log scale", key=f"{prefix}_track_log",
                        help="Equal distances = equal percentage changes: long samples "
                             "read better.")
        series, curves = list(track.stats["Series"]), track_data(track.curves)
        show_remembered(f"{prefix}_track", (*series, log), lambda: track_chart(series, log), curves)
        show_remembered(f"{prefix}_drawdown", tuple(series),
                        lambda: track_chart(series, drawdown=True), curves)
        show_df(track.stats, hide_index=True, width="stretch", column_config={
            c: pct_col() for c in ("Total return", "Annualised return",
                                   "Annualised volatility", "Max drawdown", "Worst day")})
        st.caption(f"Growth of 1 invested on {track.start.date()}, weights held constant "
                   "(rebalanced daily, no transaction costs), Adjusted Close in "
                   f"{panel.base}. **In-sample**: the weights were chosen knowing these very "
                   "returns, so the selected portfolio is flattered here; 1/n (each asset "
                   "at the same weight) needs no estimate and is the honest yardstick. For "
                   "a test on data the estimation never saw, use the out-of-sample check "
                   "under VaR and CVaR.")


def _var_block(res: dict, p, capital: float, prefix="mk", oos=None):
    """VaR and CVaR of the selected portfolio (historical or parametric normal).
    oos: optional callable -> (out-of-sample daily returns, description)."""
    import risk
    from app.charts import show_remembered, var_chart, var_data
    st.subheader("VaR and CVaR")
    base = res["panel"].base
    v1, v2, v3, v4 = st.columns([1.3, 0.8, 0.8, 1.4])
    method = v1.radio("Method", list(risk.VAR_METHODS.values()), key=f"{prefix}_var_method",
                      help="Historical: the empirical loss quantile of the sample. Parametric "
                           "normal: from the mean and standard deviation of the daily returns.")
    conf = v2.selectbox("Confidence", ["90%", "95%", "99%"], index=1, key=f"{prefix}_var_conf")
    h = int(v3.number_input("Horizon (days)", min_value=1, max_value=250, value=1, step=1,
                            key=f"{prefix}_var_h"))
    hm_lbl = v4.radio("Multi-day", list(risk.HORIZON_METHODS.values()), key=f"{prefix}_var_hm",
                      disabled=h == 1)
    meth = next(k for k, v in risk.VAR_METHODS.items() if v == method)
    hm = next(k for k, v in risk.HORIZON_METHODS.items() if v == hm_lbl)
    lim = res["frontier"].limits
    r = portfolio_daily_returns(res["panel"].R, p, res["frontier"].rf,
                                lim.borrow_cost if lim is not None else 0.0)
    if r.std() <= 0:
        st.info("The selected portfolio has no risk (only the risk-free asset): VaR and CVaR "
                "are zero.")
        return
    try:
        v = risk.var_report(r, float(conf.rstrip("%")) / 100, h, meth, hm)
    except ValueError as e:
        st.warning(str(e))
        return
    lbl = "1-day" if h == 1 else f"{h}-day"
    st.caption("**In-sample**: the weights were chosen on these same returns, so these "
               "figures tend to understate the risk the portfolio will run on new data.")
    figures, plot = st.columns([1, 2], gap="large", vertical_alignment="center")
    with figures:
        metric_row([(f"VaR ({conf}, {lbl})", f"{v.var:.2%}"),
                    (f"CVaR ({conf}, {lbl})", f"{v.cvar:.2%}")])
        metric_row([(f"VaR amount ({base})", f"{v.var * capital:,.2f}"),
                    (f"CVaR amount ({base})", f"{v.cvar * capital:,.2f}")])
        for n in v.notes:
            st.warning(n)
    with plot:
        show_remembered(f"{prefix}_var", (lbl,), lambda: var_chart(lbl),
                        var_data(v.returns, v.threshold))
    st.caption(f"{method} on {v.n_obs} {lbl} returns"
               + (f" (≈{v.n_independent} non-overlapping)" if h > 1 and hm == "overlapping"
                  else "")
               + f" of the sample, for a capital of {capital:,.2f} {base}. VaR = loss not "
                 f"exceeded with {conf} confidence; CVaR = average loss beyond it. Weights "
                 "held constant (rebalanced daily), part at r_f earning r_f / 252 a day; "
                 "returns not demeaned. Red: the loss tail averaged by the CVaR.")
    if oos is not None and st.checkbox(
            "Out-of-sample check", key=f"{prefix}_var_oos",
            help="Estimate again on the first 70% of the common dates with the same settings, "
                 "pick the portfolio by the same rule (max Sharpe, minimum variance, the same "
                 "α on the capital market line or the same target return) and measure VaR "
                 "and CVaR of those weights on the remaining 30%, which the estimation never "
                 "saw. The estimation uses the market r_f known at the split date (a custom "
                 "rate is kept); the cash or debt part then earns, each day, the rate known at "
                 "the start of that day. The α or target return is the one chosen on the full "
                 "frontier."):
        try:
            r_out, desc = oos()
            vo = risk.var_report(r_out, float(conf.rstrip("%")) / 100, h, meth, hm)
        except (fr.DataError, fr.FrontierError, ValueError) as e:
            st.warning("Out-of-sample check not available: " + str(getattr(e, "message", e)))
        else:
            metric_row([(f"Out-of-sample VaR ({conf}, {lbl})", f"{vo.var:.2%}"),
                        (f"Out-of-sample CVaR ({conf}, {lbl})", f"{vo.cvar:.2%}")])
            st.caption(desc + f" Realised annualised volatility out of sample: "
                       f"{float(r_out.std()) * np.sqrt(fr.PPY):.2%} (estimated in sample: "
                       f"{p.vol:.2%}).")
            for n in vo.notes:
                st.warning(n)


# --- 4. data and method -----------------------------------------------------------------------------
def _method(res: dict):
    panel, front, names = res["panel"], res["frontier"], res["names"]
    exp = st.expander("Data and method", key="mk_method_open", on_change="rerun")
    if not exp.open:                    # built only when opened
        return
    with exp:
        R = panel.R
        req0, req1 = panel.requested
        st.markdown(f"**Period.** Requested {req0.date()} → {req1.date()}. Effective: prices "
                    f"{panel.prices.index[0].date()} → {panel.prices.index[-1].date()} "
                    f"({len(panel.prices):,} dates common to all {len(panel.titles)} assets), "
                    f"giving **T = {panel.T:,} daily returns** "
                    f"({R.index[0].date()} → {R.index[-1].date()}).")
        for n in panel.notes:
            st.caption(n)
        dg = panel.diagnostics
        if dg:
            iv = dg["intervals"]
            st.caption(
                f"Sampling: {dg['aligned_dates']:,} aligned dates, {dg['returns']:,} returns over "
                f"{dg['years']:.1f} years (≈ {dg['per_year']:.0f} per year; annualised ×"
                f"{fr.PERIODS_PER_YEAR}) · frequency {dg['frequency']} · intervals of 1 / 2 / 3+ "
                f"business days: {iv['1']:,} / {iv['2']:,} / {iv['3+']:,} · "
                f"{dg['missing_sessions']:,} weekday(s) without a common price · longest "
                f"interval {dg['longest_interval']} business days.")
        st.markdown(f"**Risk-free rate.** {res['rf_txt']} Quotes are converted to an annual "
                    "effective rate and then to the scale of μ (arithmetic, ×252): "
                    "r_f = ((1 + r_eff)^(1/252) − 1) × 252.")
        vol = np.sqrt(np.diag(front.sigma.to_numpy(float)))
        per = pd.DataFrame({
            "Asset": panel.titles, "Name": [names.get(t, t) for t in panel.titles],
            "Currency": [panel.fx.loc[t, "Currency"] for t in panel.titles],
            "FX rate": [panel.fx.loc[t, "FX rate"] or "—" for t in panel.titles],
            "Estimated annual return": front.mu.to_numpy(float),
            "Estimated annual volatility": vol,
            "Sharpe ratio": (front.mu.to_numpy(float) - front.rf) / np.where(vol > 0, vol,
                                                                             np.nan)})
        if res.get("capm_rows"):
            st.write("**CAPM diagnostics**")
            diag = pd.DataFrame.from_dict(res["capm_rows"], orient="index")
            diag["historical_expected_return"] = res["historical_mu"]
            diag["optimization_expected_return"] = front.mu
            show_df(diag, width="stretch", column_config={c: pct_col() for c in ("premium", "beta_shrinkage", "expected_return", "historical_expected_return", "optimization_expected_return")})
        st.write("**Estimated return and volatility per asset**")
        show_df(per, hide_index=True, width="stretch", column_config={
            **{c: pct_col() for c in ("Estimated annual return",
                                      "Estimated annual volatility")},
            "Sharpe ratio": st.column_config.NumberColumn(format="%.2f")})
        st.write("**Annualised covariance matrix Σ**")
        method = res.get("covariance_method", "Historical sample")
        est = res.get("estimates")
        st.caption("Estimator: " + COV_LABELS.get(method, method)
                   + (f" · {est.observations:,} {est.frequency.lower()} returns, annualised ×"
                      f"{fr.WEEKLY_PPY if est.frequency == 'Weekly' else fr.PPY} · {est.reason}"
                      if est is not None else ""))
        if res.get("covariance_shrinkage") is not None:
            st.caption(f"Ledoit–Wolf estimated shrinkage intensity: {res['covariance_shrinkage']:.2%}")
        if est is not None and est.betas:
            betas = pd.DataFrame({"Asset": list(est.betas), "Index": [est.index_map[t] for t in est.betas],
                                  "Beta": list(est.betas.values())})
            st.caption("Index model betas (slope of each asset's returns on its index, same "
                       "returns as Σ):")
            show_df(betas, hide_index=True, width="stretch",
                    column_config={"Beta": st.column_config.NumberColumn(format="%.3f")})
        for n in (est.notes if est is not None else []):
            st.warning(n)
        show_df(front.sigma, width="stretch", column_config={
            c: st.column_config.NumberColumn(format="%.6f") for c in front.sigma.columns})
        st.caption("Decimals per year (return²); the diagonal holds the estimated annual "
                   "variances σᵢ², whose square roots are the volatilities above.")
        for n in front.notes:
            st.warning(n)
        n_ok, n_cert = len(front.ok_points), sum(p.certified for p in front.ok_points)
        st.markdown(
            f"Expected return estimator: **{res['inputs'].get('mk_estimator', 'Historical')}**. Estimates are assumptions, not guaranteed forecasts. "
            f"This result: {len(front.points)} frontier points (max-Sharpe portfolio included), "
            f"{n_ok} computed, {n_cert} with the optimality (KKT) conditions verified. "
            "**Formulas and assumptions** are in the README tab "
            "(*Markowitz optimization — how it works*).")


# --- the tab -----------------------------------------------------------------------------------------
@cs.cached_table
def cached_titles() -> list:
    """Titles in the cache (indices, exchange rates and rates are not titles)."""
    return [t for t in cached_tickers() if fr.is_title(t)]


def render():
    st.write(f"## {TAB_TITLE}")
    st.caption("Compare portfolios by expected return and volatility. Find the portfolio with the lowest "
               "volatility or the highest Sharpe ratio at your chosen risk-free rate. "
               "See the formulas in *Data and method* below "
               "and in the README tab.")
    titles = cached_titles()
    if len(titles) < 2 and not (st.session_state.get("mk_missing") or {}).get("tickers"):
        st.info("At least two assets are needed in the cache: download them in the "
                "*Catalog* tab first.")
        return
    _apply_pending_load(titles)
    _data_block(titles)
    res = st.session_state.get("mk_frontier")
    if res is None:
        return
    _method(res)
    _results()
