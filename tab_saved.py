"""Saved portfolios tab: the analyses saved from the Markowitz tab (and by earlier
versions): the table as saved, CSV export, Load into the Markowitz tab, delete."""
from __future__ import annotations

import streamlit as st

import optimizer_tab
from analyses import (
    delete_allocation,
    list_allocations,
    load_allocation,
    portfolios_dir,
)
from ui import show_df


def render(markowitz_label: str):
    st.write("### Saved analyses")
    saved_pf = list_allocations()
    if not saved_pf:
        st.info("No saved analyses. Analyses saved by earlier versions of the "
                f"{optimizer_tab.TAB_TITLE} tab are listed here; the current tab computes the "
                "frontier without saving it.")
    else:
        st.write(f"**{len(saved_pf)}** saved in `{portfolios_dir()}`.")
        for stem in saved_pf:
            data = load_allocation(stem)
            title = data.get("name", stem)
            with st.expander(f"💼 {title} — saved {data.get('saved_at', '-')}"):
                st.markdown(f"**Portfolio:** {data.get('objective', '-')}")
                m = st.columns(3)

                def _num(key, fmt):          # files from older versions may lack a field
                    v = data.get(key)
                    return fmt.format(v) if isinstance(v, (int, float)) else "-"
                m[0].metric("Expected return", _num("expected_return", "{:.2%}"))
                m[1].metric("Volatility", _num("volatility", "{:.2%}"))
                m[2].metric("Sharpe", _num("sharpe", "{:.2f}"))
                per = data.get("effective_period")
                st.caption(
                    (f"Period {per[0]} → {per[1]} · " if per else "")
                    + f"risk-free {data.get('risk_free_rate', 0) * 100:.2f}%"
                    + (f" · cash {data.get('cash_share', 0) * 100:.0f}%"
                       if data.get("cash_share") else "")
                    + (f" · data fingerprint {data['data_fingerprint']}"
                       if data.get("data_fingerprint") else ""))
                tab_saved_pf = optimizer_tab.saved_table(data)
                show_df(tab_saved_pf, hide_index=True, use_container_width=True,
                        column_config=optimizer_tab.table_config(
                            tab_saved_pf, data.get("whole_shares", True)))
                if data.get("constraints"):
                    st.caption(" ".join(c.lstrip("- ") for c in data["constraints"]))
                if data.get("allocation"):
                    a = data["allocation"]
                    st.caption(f"Capital {a['capital']:,.2f} · invested {a['invested']:,.2f} · "
                               f"costs {a['costs']:,.2f} · remaining cash "
                               f"{a['remaining_cash']:,.2f} ({a['mode']} shares)")
                if data.get("kind") == "frontier":
                    st.caption("Saved from the Markowitz optimization tab: *Load* opens it "
                               "there and recomputes its frontier on the current data.")
                else:
                    st.caption("Saved by an earlier version of the app: the results are "
                               "shown as saved; *Load* sets its titles, period, currency "
                               "and risk-free choice in the Markowitz tab.")
                c_dl, c_load, c_del = st.columns(3)
                c_dl.download_button("⬇️ Table (CSV)",
                                     data=tab_saved_pf.to_csv(index=False).encode("utf-8"),
                                     file_name=f"{stem}.csv", mime="text/csv",
                                     key=f"dl_{stem}", use_container_width=True)
                if c_load.button("🔁 Load", key=f"load_{stem}",
                                 disabled=not data.get("settings"), use_container_width=True,
                                 help="Opens the Markowitz optimization tab with the saved "
                                      "titles, period, currency and risk-free choice, "
                                      "recalculates the frontier on the current data and, "
                                      "for portfolios saved there, selects the saved point "
                                      "again. This file is not changed."):
                    st.session_state["_mk_load"] = {
                        "settings": data["settings"], "name": title,
                        "target": ({"alpha": data.get("alpha"),
                                    "ret": data.get("expected_return")}
                                   if data.get("kind") == "frontier" else {})}
                    st.session_state["_goto_tab"] = markowitz_label      # show the result
                    st.rerun()
                if c_del.button("🗑️ Delete", key=f"del_{stem}", use_container_width=True):
                    delete_allocation(stem)
                    st.rerun()
