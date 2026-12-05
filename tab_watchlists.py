"""Watchlists tab: reusable investment universes (references to instruments,
never prices). Create, rename, edit, duplicate, delete, import / export, load
into Markowitz, and download the instruments that are not in the cache yet."""
from __future__ import annotations

import streamlit as st

import cache_store as cs
import watchlists as wl
from ui import pick, show_df


def _create_block(names: list):
    with st.expander("➕ Create or import a watchlist", expanded=not names):
        c1, c2, c3 = st.columns([2, 1, 1], vertical_alignment="bottom")
        name = c1.text_input("Name", key="wl_new_name")
        mk = list(st.session_state.get("mk_assets") or [])
        new = None
        try:
            if c2.button("Create empty", key="btn_wl_new", disabled=not name.strip()):
                new = wl.save(name, [], overwrite=False)["name"]
            if c3.button(f"From Markowitz selection ({len(mk)})", key="btn_wl_from_mk",
                         disabled=not (name.strip() and mk)):
                new = wl.save(name, mk, overwrite=False)["name"]
        except ValueError as e:
            st.error(str(e))
        up = st.file_uploader("Import a watchlist (JSON exported here, or a CSV / text list "
                              "with one ticker per row)", type=["json", "csv", "txt"],
                              key="imp_watchlist")
        if up is not None and st.button("Import", key="btn_wl_import"):
            try:
                n, tks = wl.parse_import(up.getvalue(), up.name)
                n = name.strip() or n
                if n in wl.names():
                    n = f"{n} (imported)"
                new = wl.save(n, tks, overwrite=False)["name"]
            except Exception as e:                                   # noqa: BLE001
                st.error(f"Not imported: {e}")
        if new:
            st.session_state["wl_name"] = new
            st.rerun()


def _download_missing(missing: list):
    period = st.session_state.get("single_period", cs.DEFAULT_PERIOD)
    import market_update as mu
    bar = st.progress(0.0, text="Downloading...")
    status = mu.update(missing, start=cs.history_start(period),
                       progress=lambda f, t: bar.progress(f, text=f"Downloading... {t}"))
    bar.empty()
    ok = len(status["updated"]) + len(status["unchanged"]) + len(status["stale"])
    st.session_state["wl_msg"] = (f"Downloaded {ok} of {len(missing)} ({period})."
                                  + (" Failed: " + "; ".join(f"{t} ({w})" for t, w in
                                                             status["failed"].items())
                                     if status["failed"] else ""))


def render(markowitz_label: str):
    st.write("### Watchlists")
    st.caption("A watchlist is an investment universe: a named list of instruments, kept as "
               "references (no prices). A saved portfolio is a result of the optimisation "
               "(weights and parameters). Watchlists are stored in "
               f"`{wl.folder()}`; on Streamlit Community Cloud this folder does not survive "
               "a restart: export the watchlists you want to keep.")
    if "_wl_goto" in st.session_state:                  # after rename / duplicate / delete
        st.session_state["wl_name"] = st.session_state.pop("_wl_goto")
    names = wl.names()
    _create_block(names)
    msg = st.session_state.pop("wl_msg", None)
    if msg:
        st.success(msg)
    if not names:
        st.info("No watchlist yet.")
        return
    if st.session_state.get("wl_name") not in names:
        st.session_state["wl_name"] = names[0]
    name = st.selectbox("Watchlist", names, key="wl_name")
    data = wl.load(name) or {"tickers": []}
    tickers = data["tickers"]
    st.caption(f"Created {data.get('created', '-')} · last modified {data.get('modified', '-')}")

    stat = wl.status(tickers)
    missing = stat.loc[stat["Cache"] == "Missing", "Ticker"].tolist()
    cached = stat.loc[stat["Cache"] == "Cached", "Ticker"].tolist()
    m = st.columns(4)
    m[0].metric("Total assets", len(stat))
    m[1].metric("Cached", len(cached))
    m[2].metric("Missing", len(missing))
    m[3].metric("Stale", int(stat["Stale"].sum()))
    if len(stat):
        d1, d2 = st.columns(2)
        for col, place in (("Currency", d1), ("Sector", d2)):
            dist = (stat[col].replace("", "—").value_counts()
                    .rename_axis(col).reset_index(name="Assets"))
            with place:
                show_df(dist, hide_index=True, width="stretch")

    a = st.columns(4)
    if a[0].button(f"⬇️ Download missing data ({len(missing)})", key="btn_wl_missing",
                   disabled=not missing, type="primary", width="stretch",
                   help="Downloads only the instruments not in the cache (period: the one "
                        "chosen in the Catalog tab, default 10 years)."):
        _download_missing(missing)
        st.rerun()
    if a[1].button(f"📊 Load into Markowitz ({len(cached)})", key="btn_wl_to_mk",
                   disabled=not cached, width="stretch",
                   help="Sets the Investment Universe to the cached instruments of this "
                        "watchlist; the missing ones are listed there."):
        import optimizer_tab
        optimizer_tab.set_universe(cached)
        if missing:
            st.session_state["mk_uni_msg"] = (
                f"Not in the cache, not added: {', '.join(missing)}.")
        st.session_state["_goto_tab"] = markowitz_label
        st.rerun()
    a[2].download_button("Export JSON", wl.export_json(name), f"{name}.json",
                         "application/json", key="dl_wl_json", width="stretch")
    a[3].download_button("Export CSV", wl.export_csv(name), f"{name}.csv", "text/csv",
                         key="dl_wl_csv", width="stretch")

    with st.expander("✏️ Edit assets (from the catalog: cached or not)"):
        import catalog
        sel = pick(catalog.with_status(), f"wl_ed_{name}", initial=tickers, label="in the list")
        if st.button("Save changes", key="btn_wl_save", disabled=sel == tickers):
            wl.save(name, sel)
            st.session_state["wl_msg"] = f"'{name}' saved ({len(sel)} assets)."
            st.rerun()

    with st.expander("⚙️ Rename, duplicate or delete"):
        r1, r2, r3 = st.columns([2, 1, 1], vertical_alignment="bottom")
        other = r1.text_input("New name", key="wl_other")
        try:
            if r2.button("Rename", key="btn_wl_rename", disabled=not other.strip()):
                st.session_state["_wl_goto"] = wl.rename(name, other)["name"]
                st.rerun()
            if r3.button("Duplicate", key="btn_wl_dup", disabled=not other.strip()):
                st.session_state["_wl_goto"] = wl.duplicate(name, other)["name"]
                st.rerun()
        except ValueError as e:
            st.error(str(e))
        if st.button(f"🗑️ Delete '{name}'", key="btn_wl_del",
                     help="Deletes the list only: no price history is removed."):
            wl.delete(name)
            st.session_state["_wl_goto"] = None
            st.rerun()
