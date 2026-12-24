"""Saved portfolios tab: my saved portfolios, listed from a small index (a
portfolio file is read only when its panel is opened): the original results as
saved, CSV / JSON export, *Recalculate using current data* in the Markowitz tab,
delete; JSON export of all, JSON import of one or more files."""
from __future__ import annotations

import re

import streamlit as st

from app import tab_markowitz
from app.ui import flow_row, fmt_time, metric_row, show_df
from data import saved_portfolios


def _num(data, key, fmt):              # files from older versions may lack a field
    v = data.get(key)
    return fmt.format(v) if isinstance(v, (int, float)) else "-"


def _show(stem: str, markowitz_label: str, bl_label=None):
    try:
        data = saved_portfolios.load_allocation(stem)
    except Exception as e:                                           # noqa: BLE001
        st.error(f"Unreadable file: {e}")
        return
    title = data.get("name", stem)
    fname = re.sub(r"[^\w-]+", "_", str(title)).strip("_")[:60] or "portfolio"   # download name
    model = ("Black-Litterman · " if data.get("optimization_model") == "Black-Litterman"
             else "")
    st.markdown(f"**Original saved results** — {model}{data.get('objective', '-')}")
    metric_row([("Expected return", _num(data, "expected_return", "{:.2%}")),
                ("Volatility", _num(data, "volatility", "{:.2%}")),
                ("Sharpe", _num(data, "sharpe", "{:.2f}"))])
    per = data.get("effective_period")
    s = data.get("settings") or {}
    # the saved text already gives the rate: "r_f = 1.98% p.a. (custom: 2.00% effective)."
    rf_txt = str(data.get("risk_free") or "").strip().removesuffix(".")
    rf_txt = (rf_txt.removeprefix("r_f = ") if rf_txt.startswith("r_f = ") else
              _num(data, "risk_free_rate", "{:.2%}") + (f" ({rf_txt})" if rf_txt else ""))
    st.caption(
        (f"Period {per[0]} → {per[1]} · " if per else "")
        + (f"{data['base_currency']} · " if data.get("base_currency") else "")
        + f"risk-free {rf_txt}"
        + (f" · cash {data.get('cash_share', 0) * 100:.0f}%" if data.get("cash_share") else "")
        + (" · short selling" if s.get("mk_short") else "")
        + (f" · data fingerprint {data['data_fingerprint']}"
           if data.get("data_fingerprint") else ""))
    columns = data.get("price_columns")
    if isinstance(columns, dict):
        close_only = [ticker for ticker, column in columns.items() if column == "Close"]
        if close_only:
            st.caption("Price-only Close used for " + ", ".join(close_only))
    returns = tab_markowitz.RETURN_LABELS.get(str(s.get("mk_estimator")))
    if returns:
        market = {"Global": " · global benchmark", "Local": " · local benchmarks"}.get(
            str(s.get("mk_capm_mode")), "") if s["mk_estimator"] != "Historical" else ""
        st.caption(f"Expected returns {returns}{market}")
    covariance = data.get("covariance_estimator")
    if isinstance(covariance, str) and covariance:
        frequency = data.get("covariance_frequency")
        observations = data.get("covariance_observations")
        detail = f" · {int(observations)} {frequency.lower()} returns" if isinstance(observations, int) and isinstance(frequency, str) else ""
        st.caption(f"Covariance estimator {covariance}{detail}")
    table = tab_markowitz.saved_table(data)
    show_df(table, hide_index=True, width="stretch",
            column_config=tab_markowitz.table_config(table, data.get("whole_shares", True)))
    if data.get("constraints"):
        st.caption(" ".join(c.lstrip("- ") for c in data["constraints"]))
    if data.get("allocation"):
        a = data["allocation"]
        st.caption(f"Capital {a['capital']:,.2f} · invested {a['invested']:,.2f} · "
                   f"costs {a['costs']:,.2f} · remaining cash {a['remaining_cash']:,.2f} "
                   f"({a['mode']} shares)")
    is_bl = data.get("optimization_model") == "Black-Litterman"
    if is_bl:
        st.caption("Black-Litterman: the results as saved, with every assumption (JSON export). "
                   "*Open in Black-Litterman* loads the universe and compatible settings "
                   "into the current market-cap workflow.")
    else:
        st.caption("These are the results as saved: updates of the market data never change "
               "them. *Recalculate* opens the Markowitz tab with the same settings and "
               "computes the frontier again on the current data — the numbers can differ "
               "if prices were updated or corrected (exact reproduction is not guaranteed).")
    c = flow_row()
    c.download_button(":material/download: Table (CSV)", data=table.to_csv(index=False).encode("utf-8"),
                         file_name=f"{fname}.csv", mime="text/csv", key=f"dl_{stem}",
                         width="content")
    c.download_button(":material/download: Portfolio (JSON)", data=saved_portfolios.export_json([stem]),
                         file_name=f"{fname}.json", mime="application/json",
                         key=f"dl_json_{stem}", width="content")
    if c.button("Open in Black-Litterman" if is_bl else ":material/refresh: Recalculate using current data", key=f"btn_load_{stem}",
                   disabled=not data.get("settings"), width="content",
                   help="Opens the market-cap model with the saved universe and compatible settings." if is_bl else
                        "Opens the Markowitz tab with the saved assets, period, currency, "
                        "risk-free choice and limits, and recalculates; the saved point is "
                        "selected again. This file is not changed."):
        if is_bl:
            st.session_state["_bl_load_settings"] = data["settings"]
            st.session_state["_bl_load_name"] = title
            st.session_state["_goto_tab"] = bl_label
            st.rerun()
        st.session_state["_mk_load"] = {
            "settings": data["settings"], "name": title,
            "target": ({"alpha": data.get("alpha"), "ret": data.get("expected_return")}
                       if data.get("kind") == "frontier" else {})}
        st.session_state["_goto_tab"] = markowitz_label
        st.rerun()
    with c.popover(":material/delete: Delete", width="content"):
        st.write(f"Delete '{title}'?")
        if st.button("Delete", key=f"btn_del_{stem}", type="primary"):
            saved_portfolios.delete_allocation(stem)
            st.rerun()


def _import_export(stems: list):
    ss = st.session_state
    # with a key the section stays as it is (open, with its messages) when the
    # list above it changes
    with st.expander(":material/import_export: Import / export portfolios (JSON)", key="pf_io_open",
                     on_change="rerun"):
        # the prepared file goes as soon as a portfolio is saved, imported or deleted
        now = tuple((x, saved_portfolios.summary(x).get("saved_at")) for x in stems)
        if stems and st.button(f"Prepare export of all ({len(stems)})", key="btn_pf_all"):
            ss["_pf_all"] = (now, saved_portfolios.export_json(stems))
        if ss.get("_pf_all") and ss["_pf_all"][0] != now:
            ss.pop("_pf_all")
        if ss.get("_pf_all"):
            st.download_button(f":material/download: All portfolios (JSON, {len(stems)})", ss["_pf_all"][1],
                               "portfolios.json", "application/json", key="dl_pf_all")
        ups = st.file_uploader("Import portfolios (JSON files exported here)", type=["json"],
                               accept_multiple_files=True,
                               key=f"imp_portfolios_{ss.get('_pf_imports', 0)}")
        replace = st.checkbox("Replace portfolios with the same name", key="pf_imp_replace")
        if ups and st.button(f"Import {len(ups)} file(s)", key="btn_pf_import"):
            done, errors = [], []
            for f in ups:
                try:
                    done += saved_portfolios.import_portfolios(saved_portfolios.parse_import(f.getvalue()),
                                                       replace=replace)
                except (ValueError, TimeoutError) as e:
                    errors.append(f"{f.name}: {e}")
            ss["_pf_msg"] = (done, errors)
            if done:                         # an empty uploader: a file is not imported twice
                ss["_pf_imports"] = ss.get("_pf_imports", 0) + 1
            st.rerun()
        done, errors = ss.pop("_pf_msg", ([], []))
        if done:
            st.success("Imported: " + ", ".join(done))
        for e in errors:
            st.error("Not imported — " + e)


def render(markowitz_label: str, bl_label=None):
    st.write("## Saved portfolios")
    stems = saved_portfolios.list_allocations()
    if not stems:
        st.info("No saved portfolio: save one at the end of an optimization tab, "
                "or import a JSON file below.")
    else:
        st.caption(f"**{len(stems)}** saved, private to you. On Streamlit Community Cloud "
                   "export them (JSON here, or the whole workspace in the Cache tab) to keep "
                   "them after a restart.")
    for stem in stems:
        s = saved_portfolios.summary(stem)
        # the date first: a long name wraps after it, never inside it
        exp = st.expander(f":material/work: {fmt_time(s.get('saved_at'))} · {s['name']} — "
                          f"{s.get('objective') or '-'}", key=f"pf_open_{stem}",
                          on_change="rerun")
        if exp.open:                       # the file is read only when opened
            with exp:
                _show(stem, markowitz_label, bl_label)
    _import_export(stems)
