"""
Portfolio Optimizer — Streamlit entry point.

Only configuration, navigation and dispatch live here: each tab is a module
(tab_download = Catalog, tab_cache, tab_watchlists, tab_markowitz, tab_saved,
tab_readme), imported and
run only while its tab is open. Opening the app reads nothing from the
network.
"""
import contextlib
import time

_RUN_T0 = time.perf_counter()
import streamlit as st

import code_refresh

_NEW_CODE = code_refresh.check()          # first: the imports below read the new version
import app_logging as al

_LOG = al.get("app")
_IMPORT_S = time.perf_counter() - _RUN_T0

ABOUT = """
# 📘 Portfolio Optimizer

Build portfolios from market data: download prices from Yahoo Finance (or
import CSV histories), keep them in a local cache and compute the Markowitz
efficient frontier of the assets you choose. See the **README** tab for details
and formulas.
"""
TAB_LABELS = ["🔎 Catalog", "🗂️ Cache", "⭐ Watchlists", "📊 Markowitz optimization",
              "📈 Black-Litterman optimization", "💼 Saved portfolios", "📖 README"]
MARKOWITZ = TAB_LABELS[3]
BLACK_LITTERMAN = TAB_LABELS[4]

# Widgets of a tab that is not open are not rendered, and Streamlit forgets the
# state of widgets not rendered in a run. Re-assigning their values at the top of
# every run keeps them (selections, dates, currency, risk-free rate, filters...).
# Buttons, download buttons, file uploaders and editors cannot be set: excluded.
_KEEP_PREFIXES = ("mk_", "cache_", "single_", "multi_text", "info_autosave_", "cat_", "pf_",
                  "wl_", "bl_")
_NOT_SETTABLE = ("btn_", "dl_", "mk_dl_", "info_editor_", "imp_", "mk_limits_editor", "bl_limits_editor", "bl_ref_editor", "bl_view_editor")


def _keep_widget_state():
    import indices
    ss = st.session_state
    for k in ("cat_group", "mk_uni_grp"):               # single-group selectors, removed
        ss.pop(k, None)
    for k in list(ss.keys()):
        if k.startswith(_KEEP_PREFIXES) and not k.startswith(_NOT_SETTABLE):
            v = ss[k]
            if k.endswith("_f_Index") and isinstance(v, list):    # earlier group names
                v = list(dict.fromkeys(indices.group_name(x) for x in v))
            ss[k] = v


@st.cache_resource(ttl=3600, show_spinner=False)
def _housekeeping():
    """Once an hour per server process (no network): folders of anonymous
    sessions older than workspace.ANON_TTL_DAYS are deleted; CSV imports left
    by older versions in the shared cache/ become private (users/local); a
    single-user install (OHLCV_USER_SPACE) keeps the histories it had; the
    storage check of the core series goes to the server log (Manage app →
    logs; never shown in the app): one INFO summary, details at DEBUG."""
    import logging

    import cache_store
    import workspace
    timings = {}
    with al.Timer() as t:
        pruned = workspace.prune_anonymous()
    timings["anon_cleanup_ms"] = t.s * 1000
    with al.Timer() as t:
        moved = cache_store.migrate_legacy_imports()
        adopted = cache_store.adopt_legacy_cache()
    timings["migrations_ms"] = t.s * 1000
    if moved or adopted:
        al.event(_LOG, logging.INFO, "storage.recovery", legacy_imports_moved=moved,
                 legacy_histories_adopted=adopted)
    al.event(_LOG, logging.INFO, "app.start", commit=cache_store.running_commit())
    report = cache_store.log_storage_check()
    al.event(_LOG, logging.DEBUG, "app.housekeeping",
             anonymous_pruned=pruned if isinstance(pruned, int) else "-",
             storage_ms=round((report or {}).get("duration_s", 0) * 1000, 1),
             **{k: round(v, 1) for k, v in timings.items()})
    return True


st.set_page_config(page_title="Portfolio Optimizer", page_icon="📊",
                   menu_items={"About": ABOUT})
_T = {"imports_ms": _IMPORT_S * 1000}
with al.Timer() as _t:
    _housekeeping()
_T["housekeeping_ms"] = _t.s * 1000
_keep_widget_state()
import workspace

with contextlib.suppress(OSError, ValueError, RuntimeError):   # in use: not pruned
    workspace.touch_activity()
import backup

with al.Timer() as _t:
    if backup.recover():                 # a restore interrupted by a crash: rolled back
        al.event(_LOG, al.logging.WARNING, "backup.recovered")
_T["backup_recover_ms"] = _t.s * 1000
import cache_store as cs

if _NEW_CODE:
    al.event(_LOG, al.logging.INFO, "app.code_reloaded", commit=cs.running_commit())
for _old, _new in cs.migrate_core_imports().items():   # an import named like a new core series
    st.info(f"Your imported '{_old}' is now '{_new}': '{_old}' is an official core series of "
            "the app. Watchlists and saved portfolios that used your file were updated.")
if "_ws_restore_settings" in st.session_state:          # a workspace backup was restored
    backup.apply_pending(st.session_state)
import ui

ui.apply_styles()
st.title("📊 Portfolio Optimizer")
st.markdown(
    "Efficient portfolios from real market data: **Markowitz** and **Black-Litterman** "
    "frontiers, the maximum-Sharpe portfolio for your risk-free rate, whole-share "
    "allocations and the risk you would actually run.\n\n"
    ":blue-badge[:material/show_chart: Exact critical-line frontier] "
    ":green-badge[:material/verified: KKT-certified optima] "
    ":violet-badge[:material/blur_on: Ledoit-Wolf & index-model covariance] "
    ":orange-badge[:material/currency_exchange: Multi-currency, FX-adjusted] "
    ":red-badge[:material/shield: VaR / CVaR with out-of-sample check]"
)
st.caption("Prices from Yahoo Finance or your own CSV files, kept in a local cache and "
           "refreshed only when a new trading day is available. Formulas and sources: "
           "README tab.")

_T["setup_ms"] = (time.perf_counter() - _RUN_T0) * 1000
_goto = st.session_state.pop("_goto_tab", None)          # e.g. after "Load" in Saved portfolios
if _goto in TAB_LABELS:
    st.session_state["main_tab"] = _goto
tabs = st.tabs(TAB_LABELS, key="main_tab", on_change="rerun")

# Only the open tab runs (tab.open is True for it, False for the others). The run
# reads stored metadata under one snapshot: each dataset is located and its
# metadata read once per run (cleared by any write: cache_store.snapshot).
with cs.snapshot():
    if tabs[0].open:
        with tabs[0]:
            import tab_download
            tab_download.render()
    elif tabs[1].open:
        with tabs[1]:
            import tab_cache
            tab_cache.render()
    elif tabs[2].open:
        with tabs[2]:
            import tab_watchlists
            tab_watchlists.render(MARKOWITZ, BLACK_LITTERMAN)
    elif tabs[3].open:
        with tabs[3]:
            import tab_markowitz
            tab_markowitz.render()
    elif tabs[4].open:
        with tabs[4]:
            import tab_black_litterman
            tab_black_litterman.render()
    elif tabs[5].open:
        with tabs[5]:
            import tab_saved
            tab_saved.render(MARKOWITZ, BLACK_LITTERMAN)
    elif tabs[6].open:
        with tabs[6]:
            import tab_readme
            tab_readme.render()

_T["total_ms"] = (time.perf_counter() - _RUN_T0) * 1000
_T["tab_ms"] = _T["total_ms"] - _T["setup_ms"]
_first = not st.session_state.get("_app_ran")
st.session_state["_app_ran"] = True
al.event(_LOG, al.logging.DEBUG, "app.run", first=_first, tab=str(st.session_state.get("main_tab", ""))[:30]
         .encode("ascii", "ignore").decode().strip(), **{k: round(v, 1) for k, v in _T.items()})
