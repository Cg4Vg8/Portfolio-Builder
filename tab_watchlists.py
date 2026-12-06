"""Watchlists tab: named groups of instruments (references only, never prices).
A. select or create a watchlist · B. edit its assets (catalog, cached or not)
· C. save, rename, delete, download missing data, open in Markowitz; import /
export in a secondary section."""
from __future__ import annotations

import streamlit as st

import cache_store as cs
import watchlists as wl
from ui import NEW_WATCHLIST, flow_row, pick, set_selection


def _goto(name):
    """Select a watchlist on the next run (before the selectbox exists)."""
    st.session_state["_wl_goto"] = name


def _select_block() -> str | None:
    """A. The watchlist to work on (or a new one). Returns its name or None."""
    ss = st.session_state
    if "_wl_goto" in ss:                          # after create / rename / delete / import
        ss["wl_name"] = ss.pop("_wl_goto") or NEW_WATCHLIST
    names = wl.names()
    options = names + [NEW_WATCHLIST]
    if ss.get("wl_name") not in options:
        ss["wl_name"] = names[0] if names else NEW_WATCHLIST
    c1, c2, c3 = st.columns([2, 2, 1], vertical_alignment="bottom")
    name = c1.selectbox("Watchlist", options, key="wl_name")
    if name != NEW_WATCHLIST:
        return name
    new = c2.text_input("Name", key="wl_new_name", placeholder="e.g. European banks")
    if c3.button("Create", key="btn_wl_new", type="primary", disabled=not new.strip(),
                 width="stretch"):
        try:
            _goto(wl.save(new, [], overwrite=False)["name"])
            st.rerun()
        except ValueError as e:
            st.error(str(e))
    st.caption("Or select instruments in the Catalog or Cache tab and press ⭐ Add to "
               "watchlist.")
    return None


def _download_missing(missing: list):
    import market_update as mu
    bar = st.progress(0.0, text="Downloading...")
    status = mu.update(missing, start=cs.history_start(cs.DEFAULT_PERIOD),
                       progress=lambda f, t: bar.progress(f, text=f"Downloading... {t}"))
    bar.empty()
    ok = len(missing) - len(status["failed"])
    st.session_state["wl_msg"] = (f"Downloaded {ok} of {len(missing)} "
                                  f"({cs.DEFAULT_PERIOD})." + (
        " Failed: " + "; ".join(f"{t} ({w})" for t, w in status["failed"].items())
        if status["failed"] else ""))


def _import_export(name: str | None):
    with st.expander("⇅ Import / export"):
        if name:
            e1, e2 = st.columns(2)
            e1.download_button("Export JSON", wl.export_json(name), f"{name}.json",
                               "application/json", key="dl_wl_json", width="stretch")
            e2.download_button("Export CSV", wl.export_csv(name), f"{name}.csv", "text/csv",
                               key="dl_wl_csv", width="stretch")
        up = st.file_uploader("Import a watchlist (JSON exported here, or a CSV / text list "
                              "with one ticker per row)", type=["json", "csv", "txt"],
                              key="imp_watchlist")
        if up is not None and st.button("Import", key="btn_wl_import"):
            try:
                n, tks = wl.parse_import(up.getvalue(), up.name)
                n = n or "Imported"
                if n in wl.names():
                    n = f"{n} (imported)"
                _goto(wl.save(n, tks, overwrite=False)["name"])
                st.rerun()
            except ValueError as e:
                st.error(f"Not imported: {e}")


def render(markowitz_label: str, bl_label=None):
    st.write("### Watchlists")
    st.caption("A watchlist is a named group of instruments (references only: no prices, "
               "so it can list instruments not downloaded yet). It is the universe you "
               "optimise; a saved portfolio is a result. Private to you; on Streamlit "
               "Community Cloud export them (here, or the whole workspace in the Cache tab) "
               "to keep them after a restart.")
    name = _select_block()
    msg = st.session_state.pop("wl_msg", None)
    if msg:
        st.success(msg)
    if name is None:
        _import_export(None)
        return
    data = wl.load(name) or {"tickers": []}
    tickers = data["tickers"]

    # B. edit assets: one searchable selector of the catalog
    import catalog
    st.markdown(f"**Assets** · created {data.get('created', '-')} · modified "
                f"{data.get('modified', '-')}")
    key = f"wl_ed_{data.get('id', name)}"
    ss = st.session_state
    base = (data.get("modified"), tuple(tickers))
    if ss.get(key + "_base") != base:                   # changed elsewhere (e.g. ⭐ Add to
        set_selection(key, tickers)                     # watchlist): the editor follows it
        ss[key + "_base"] = base
    sel = pick(catalog.with_status(), key, initial=tickers,
               label="in the watchlist", filters=("Index", "Currency", "Cache"),
               columns=["Ticker", "Name", "Currency", "Cache"], height=280)
    changed = set(sel) != set(tickers)
    missing = wl.missing(sel)

    # C. actions
    a = flow_row()
    if a.button("💾 Save", key="btn_wl_save", type="primary", disabled=not changed,
                   width="content"):
        keep = set(sel)
        wl.save(name, [t for t in tickers if t in keep] + [t for t in sel if t not in tickers])
        st.session_state["wl_msg"] = f"'{name}' saved ({len(sel)} assets)."
        st.rerun()
    with a.popover("✏️ Rename", width="content"):
        other = st.text_input("New name", key="wl_other")
        if st.button("Rename", key="btn_wl_rename", disabled=not other.strip()):
            try:
                _goto(wl.rename(name, other)["name"])
                st.rerun()
            except ValueError as e:
                st.error(str(e))
    with a.popover("🗑️ Delete", width="content"):
        st.write(f"Delete '{name}'? No price history is removed.")
        if st.button("Delete", key="btn_wl_del", type="primary"):
            wl.delete(name)
            _goto(None)
            st.rerun()
    if a.button(f"⬇️ Download missing data ({len(missing)})", key="btn_wl_missing",
                   disabled=not missing, width="content",
                   help=f"Downloads only the assets not in your cache ({cs.DEFAULT_PERIOD})."):
        _download_missing(missing)
        st.rerun()
    if a.button(f"📊 Open in Markowitz ({len(sel)})", key="btn_wl_to_mk",
                   disabled=not sel, width="content",
                   help="Sets the Investment Universe to these assets (missing ones are "
                        "listed there, to download or leave out). The watchlist is not "
                        "changed by edits made there."):
        import optimizer_tab
        optimizer_tab.set_universe(sel, source=f"watchlist '{name}'")
        st.session_state["_goto_tab"] = markowitz_label
        st.rerun()
    if bl_label and a.button(f"Open in Black-Litterman ({len(sel)})", key="btn_wl_to_bl",
                             disabled=not sel, width="content"):
        st.session_state["_bl_load_assets"] = list(sel)
        st.session_state["_goto_tab"] = bl_label
        st.rerun()
    if changed:
        st.caption("Unsaved changes: press 💾 Save to keep them.")
    _import_export(name)
