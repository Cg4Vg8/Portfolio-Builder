"""
Portfolio Optimizer — Streamlit entry point.

Only configuration, navigation and dispatch live here: each tab is a module
(tab_download = Catalog, tab_cache, tab_watchlists, optimizer_tab, tab_saved,
tab_readme), imported and
run only while its tab is open. Opening the app reads nothing from the
network.
"""
import streamlit as st

ABOUT = """
# 📘 Portfolio Optimizer

Build portfolios from market data: download prices from Yahoo Finance (or
import CSV histories), keep them in a local cache and compute the Markowitz
efficient frontier of the titles you choose. See the **README** tab for details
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
    single-user install (OHLCV_USER_SPACE) keeps the histories it had."""
    import cache_store
    import workspace
    workspace.prune_anonymous()
    cache_store.migrate_legacy_imports()
    cache_store.adopt_legacy_cache()
    _log_storage(cache_store)
    return True


def _log_storage(cache_store):
    """Storage diagnostics in the server log (Manage app → logs): which file
    of each core series is read and its last date. Never shown in the app."""
    import logging
    import sys
    log = logging.getLogger("portfolio_builder.storage")
    if not log.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter("%(asctime)s storage: %(message)s"))
        log.addHandler(h)
        log.setLevel(logging.INFO)
        log.propagate = False
    try:
        for line in cache_store.storage_report():
            (log.warning if "MISMATCH" in line else log.info)(line)
    except Exception as e:                                           # noqa: BLE001
        log.warning("report failed: %s", e)


st.set_page_config(page_title="Portfolio Optimizer", page_icon="📊",
                   menu_items={"About": ABOUT})
_housekeeping()
_keep_widget_state()
import backup

backup.recover()                         # a restore interrupted by a crash: rolled back
import cache_store as cs

for _old, _new in cs.migrate_core_imports().items():   # an import named like a new core series
    st.info(f"Your imported '{_old}' is now '{_new}': '{_old}' is an official core series of "
            "the app. Watchlists and saved portfolios that used your file were updated.")
if "_ws_restore_settings" in st.session_state:          # a workspace backup was restored
    backup.apply_pending(st.session_state)
import ui

ui.apply_styles()
st.title("📊 Portfolio Optimizer")
st.write(
    "Build and test investment portfolios from market data. Download prices from Yahoo "
    "Finance (or import your own CSV histories): they are kept in a local cache and "
    "updated only when a new trading day is available. Then compute the **Markowitz or Black-Litterman "
    "efficient frontier** of the titles you choose: the least risky portfolio, how much "
    "more risk a higher estimated return requires, and the optimal (maximum Sharpe ratio) "
    "portfolio for the risk-free rate."
)

_goto = st.session_state.pop("_goto_tab", None)          # e.g. after "Load" in Saved portfolios
if _goto in TAB_LABELS:
    st.session_state["main_tab"] = _goto
tabs = st.tabs(TAB_LABELS, key="main_tab", on_change="rerun")

# Only the open tab runs (tab.open is True for it, False for the others).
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
        import optimizer_tab
        optimizer_tab.render()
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
