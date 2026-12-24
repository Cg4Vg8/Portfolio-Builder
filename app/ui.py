"""
Helpers shared by the tabs: tables with autofitted columns, the reason of a
failed download, the euro-history note, the ticker view and the editor of
name / type / currency / sector.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import streamlit as st

from data import cache_store as cs

FAIL_REASONS = {
    "invalid": "invalid symbol (use letters, digits and . - ^ = &)",
    "not_found": "not found on Yahoo Finance — wrong or delisted ticker",
    "rate_limited": "Yahoo rate limit reached — retry in a few minutes",
    "no_data": "no data returned by Yahoo Finance",
    "pre_euro": "no data since 2002-01-01 (euro-area tickers are downloaded from 2002)",
}


# --- readable layout and number formats, shared by every tab --------------------------
# Tables use fixed English formats (not the browser locale), like the metrics:
# 1,234.56 for amounts and prices, 12.34% for returns, volatilities and weights.
PCT = "%.2f%%"              # a column in this format is shown ×100 (see show_df)
MONEY = "accounting"        # thousands separators, 2 decimals; negatives in parentheses
DATE_FMT, TIME_FMT = "%Y-%m-%d", "%Y-%m-%d %H:%M"


# Streamlit cuts metric values, metric and widget labels and button labels with
# "…" when they are wider than their column: here they wrap onto the next line
# instead (same font size). Captions are drawn at 60% opacity, 3.9:1 on the light
# theme (below the 4.5:1 of WCAG AA): 80% gives 7.2:1 there (10:1 on the dark
# theme, measured) and still reads as secondary text. The chosen values of a
# multiselect (e.g. the Index filter) sit on one scrolling line, the first ones
# hidden behind a fade, and a long value ends in "…": they wrap onto more lines
# instead, and a long value wraps inside its chip. The page is wide, up to 1320 px, with
# lines of text of at most 54rem (about 110 characters), a compact header and metric
# values one size smaller. The only CSS of the app, with the hidden "200MB per file"
# hint under the file uploaders.
_WRAP = ", ".join(f'[data-testid="{t}"] [data-testid="stMarkdownContainer"]{p}'
                  for t in ("stMetricValue", "stMetricLabel", "stWidgetLabel")
                  for p in ("", " p")) + (', button [data-testid="stMarkdownContainer"], '
                                          'button [data-testid="stMarkdownContainer"] p')
_TAGS = '[data-testid="stMultiSelectTagsContainer"]'
STYLE = (f"<style>{_WRAP}{{white-space:normal;overflow:visible;text-overflow:clip;"
         "overflow-wrap:break-word}"
         f"{_TAGS}{{flex-wrap:wrap;row-gap:4px;height:auto;min-width:0;overflow:visible;"
         "-webkit-mask-image:none;mask-image:none}"
         f"{_TAGS} span{{white-space:normal;text-overflow:clip;height:auto;"
         "overflow-wrap:break-word}"
         f'[data-testid="stMultiSelect"] div:has(> {_TAGS}){{height:auto;max-height:none}}'
         "[data-testid='stCaptionContainer']{opacity:.8}"
         "[data-testid='stMainBlockContainer']{max-width:1320px;padding-top:2.25rem}"
         "@media(min-width:640px){[data-testid='stMainBlockContainer']"
         "{padding-left:2.5rem;padding-right:2.5rem}}"
         ":is([data-testid='stMarkdownContainer'],[data-testid='stCaptionContainer'])"
         ">:is(p,ul,ol){max-width:54rem}"
         "[data-testid='stMarkdownContainer'] h1{font-size:1.9rem;padding:0}"
         "[data-testid='stMarkdownContainer'] h2{font-size:1.6rem;padding:.4rem 0}"
         "[data-testid='stMarkdownContainer'] h3{font-size:1.3rem;padding:.4rem 0}"
         "[data-testid='stMarkdownContainer'] h4{font-size:1.1rem;padding:.3rem 0}"
         "[data-testid='stMetricValue']{font-size:1.5rem}"
         "[data-testid='stFileUploaderDropzoneInstructions']{display:none}</style>")


def apply_styles():
    """The app's few style rules (once per run, before any element)."""
    st.markdown(STYLE, unsafe_allow_html=True)


def pct_col(**kw):
    """A table column of decimals (0.1234) shown as a percentage (12.34%)."""
    return st.column_config.NumberColumn(format=PCT, **kw)


def money_col(**kw):
    """A table column of amounts or prices (1,234.56)."""
    return st.column_config.NumberColumn(format=MONEY, **kw)


def whole_col(**kw):
    """A table column of large numbers, shown without decimals (1,234,567). Not for a
    column that can be edited: `step` cuts what is typed (1.5 became 5)."""
    return st.column_config.NumberColumn(format=MONEY, step=1, **kw)


def flow_row(gap: str = "small"):
    """A row of metrics or buttons that wraps onto the next line when the width
    is short, instead of cutting values or labels (use width="content")."""
    return st.container(horizontal=True, gap=gap, vertical_alignment="bottom")


def metric_row(items, gap: str = "medium", width="stretch"):
    """Metrics side by side, wrapping when the width is short: a value is never
    cut. items: (label, value) or (label, value, help). `width` in pixels: the same
    for all, so that several rows line up."""
    row = flow_row(gap)
    for it in items:
        label, value, hlp = (*it, None)[:3]
        row.metric(label, value, help=hlp, width=width)
    return row


def count(n: int, one: str, many: str | None = None) -> str:
    """A number and its noun: "1 asset", "2 assets", "1 personal history"."""
    return f"{n} {one if n == 1 else many or one + 's'}"


def fmt_time(ts) -> str:
    """A timestamp as YYYY-MM-DD HH:MM ("—" if missing); the time zone, when
    needed, goes in the label."""
    if ts is None or ts == "" or (not isinstance(ts, str) and pd.isna(ts)):
        return "—"
    return pd.Timestamp(ts).strftime(TIME_FMT)


def fail_reason(ticker: str, error: tuple | None = None) -> str:
    """Human-readable reason why `ticker` could not be downloaded (`error`:
    the (kind, detail) of a download job; default: the last one recorded)."""
    kind, detail = error or cs.fetch_error(ticker)
    if kind == "error":
        return f"download error: {detail}" if detail else "download error"
    return FAIL_REASONS.get(kind) or detail or kind.replace("_", " ")


def failed_text(failed: dict) -> str:
    """"GONE (not found on Yahoo Finance...); ..." from the failures of an update
    (market_update.update: {ticker: the words of the source})."""
    return "; ".join(
        f"{t} ({FAIL_REASONS.get(why) or fail_reason(t, cs._classify_failure([why]))})"
        for t, why in failed.items())


def show_outcome(message: str):
    """What the last action did: green, or amber when something failed."""
    bad = re.search(r"(?i)\bfailed(:| \(| [1-9])", message)
    (st.warning if bad else st.success)(message)


@cs.cached_table              # else 80 ms at every click in the Cache tab (300 titles)
def euro_tickers(tickers) -> list:
    """Euro-area tickers (among `tickers`) whose history from Yahoo is cut at 2002."""
    return [t for t in tickers if cs.data_notes(t)["euro_start"]]


def euro_note_text(tickers, most: int = 8):
    """The euro-history note for `tickers` (the first `most` by name), or None
    if no history is cut at 2002."""
    euro = euro_tickers(tickers)
    if not euro:
        return None
    names = ", ".join(euro[:most]) + (f" and {len(euro) - most} more" if len(euro) > most else "")
    return (f"Euro-area history from {cs.EURO_START.date()} (euro cash) for **{names}**: "
            "earlier Yahoo data mixes old-currency dividends (e.g. lire) with euro prices, "
            "which corrupts Adj Close, so it is not requested.")


def show_euro_note(tickers, compact: bool = False):
    """Show the pre-euro note (st.info, or a caption when `compact`)."""
    msg = euro_note_text(tickers)
    if msg:
        (st.caption if compact else st.info)(msg)


def render_download_summary(loaded: list, failed: list, extended: bool, key: str,
                            imported: bool = False):
    """Summary of a multi-ticker download (or of a multi-file CSV import).
    loaded: [(ticker, df or None, source)], failed: [(ticker or file, reason)].
    Lazy: a history given as None is read from the cache only when a panel
    that needs it is opened (the last-day table reads each listed history; a
    Detail panel reads its own) — nothing is read or charted otherwise."""
    st.write("#### Import summary" if imported else "#### Download summary")
    c_ok, c_ko = st.columns(2)
    with c_ok:
        st.success(f"Imported: {len(loaded)}" if imported
                   else f"Downloaded / in cache: {len(loaded)}")
        if loaded:
            st.write(", ".join(t for t, _, _ in loaded))
    with c_ko:
        if failed:
            st.error(f"Not imported: {len(failed)}" if imported
                     else f"Not downloaded: {len(failed)}")
            for t, why in failed:
                st.write(f"- **{t}** — {why}")
        else:
            st.info("No failed tickers")
    show_euro_note([t for t, _, _ in loaded])
    if not loaded:
        return

    def hist(t, df):
        return df if df is not None else cs.load_cache(t)[0]
    tbl = st.expander(f"Last trading day ({len(loaded)})", key=f"{key}_lastday",
                      on_change="rerun")
    if tbl.open:                               # every listed history is read here only
        rows = []
        for t, df, src in loaded:
            df = hist(t, df)
            if df is None or df.empty:
                continue
            last = df.iloc[-1]
            row = {"Ticker": t, "From": df.index[0].strftime("%Y-%m-%d"),
                   "Date": df.index[-1].strftime("%Y-%m-%d"),
                   "Open": last.get("Open"), "High": last.get("High"),
                   "Low": last.get("Low"), "Close": last["Close"]}
            if extended:
                row["Adj Close"] = last["Adj Close"] if "Adj Close" in df else None
            v = last.get("Volume")
            row["Volume"] = int(v) if v is not None and pd.notna(v) else 0
            row["Status"] = LABELS.get(src, src)
            rows.append(row)
        with tbl:
            show_df(pd.DataFrame(rows).set_index("Ticker"), width="stretch",
                    column_config={"Volume": whole_col(), **{
                        c: money_col() for c in ("Open", "High", "Low", "Close", "Adj Close")}})
    for t, df, src in loaded:                  # history read and charts built when opened
        exp = st.expander(f"Detail {t}", key=f"{key}_det_{t}", on_change="rerun")
        if exp.open:
            df = hist(t, df)
            with exp:
                if df is None:
                    st.caption("No longer in the cache.")
                else:
                    show_ticker(t, df, src, extended=extended, key=key)


LABELS = {
    "cache": "From cache (memory)",
    "imported": "Imported from CSV (not on Yahoo Finance)",
    "updated": "Cache updated with new data",
    "downloaded": "Downloaded from scratch",
    "redownloaded": "Re-downloaded in full: Yahoo re-adjusted the history "
                    "(split or dividend)",
    "extended": "Re-downloaded to add Adj Close & Dividends",
    "adjustment_pending": "Yahoo re-adjusted the history but the full re-download "
                          "failed: the stored history is kept unchanged (retried at the "
                          "next update)",
}


def fmt_volume(v) -> str:
    """Volume for display (missing -> 0)."""
    return f"{int(v):,}" if pd.notna(v) else "0"


def autofit_columns(df: pd.DataFrame, config: dict | None = None, index: bool = True,
                    sample: int = 2000, edited=()) -> dict:
    """column_config with each column as wide as its longest value or header
    (so nothing is cut), keeping the formats already in `config`. The index is
    configured under Streamlit's "_index" key. Text lengths are measured on at
    most `sample` rows (the first and last halves): widths are capped anyway.
    `edited`: the columns that can be edited (a pencil before the header)."""
    def longest_text(values) -> int:
        v = pd.Series(values)
        if len(v) > sample:
            v = pd.concat([v.iloc[:sample // 2], v.iloc[-(sample // 2):]])
        return max((len(str(x)) for x in v.dropna().tolist()), default=0)

    config = dict(config or {})
    cols = (["_index"] if index else []) + list(df.columns)
    for c in cols:
        if c == "_index":
            values, header = df.index, (df.index.name or "")
        else:
            values, header = df[c], c
            if isinstance(values, pd.DataFrame):          # duplicated column names
                values = values.iloc[:, 0]
        if pd.api.types.is_bool_dtype(values):
            n = 3
        elif pd.api.types.is_datetime64_any_dtype(values):
            head = pd.DatetimeIndex(values[:50])
            n = 19 if len(head) and ((head.hour != 0) | (head.minute != 0)).any() else 10
        elif pd.api.types.is_integer_dtype(values):
            n = longest_text([f"{v:,}" for v in (values.max(), values.min())]) if len(values) else 0
        elif pd.api.types.is_float_dtype(values):
            vals = pd.Series(values).dropna()
            # the longest formatted value is the largest or the smallest one
            n = max(len(f"{vals.max():,.2f}"), len(f"{vals.min():,.2f}")) + 2 if len(vals)                 else 4                                          # + sign / % / parentheses
        else:
            n = longest_text(values)
        px = int(min(max(n, len(str(header)) + 2 * (c in edited)) * 8 + 32, 420))
        base = config.get(c)
        if base is None:
            config[c] = st.column_config.Column(width=px)
        elif isinstance(base, dict) or hasattr(base, "__setitem__"):
            most = base.get("width")                  # a width in pixels: the most it takes
            config[c] = {**base, "width": min(px, most) if isinstance(most, int) else px}
    return config


def _autofit_kwargs(data, kw: dict, edited=()) -> dict:
    """Add column autofit to the keyword arguments of a table call."""
    from pandas.io.formats.style import Styler
    df = data.data if isinstance(data, Styler) else data
    if isinstance(df, pd.Series):
        df = df.to_frame()
    if isinstance(df, pd.DataFrame):
        kw["column_config"] = autofit_columns(df, kw.get("column_config"),
                                              index=not kw.get("hide_index", False), edited=edited)
    return kw


def _percent_view(data, kw: dict):
    """Columns configured as percentages (PCT) shown ×100, on a copy (the data
    the caller exports or saves is unchanged)."""
    cfg = kw.get("column_config") or {}
    cols = [c for c, v in cfg.items() if isinstance(v, dict)
            and (v.get("type_config") or {}).get("format") == PCT]
    if not cols or not isinstance(data, pd.DataFrame):
        return data
    data = data.copy()
    for c in cols:
        if c in data.columns:
            data[c] = pd.to_numeric(data[c], errors="coerce") * 100
    return data


def show_df(data, **kw):
    """st.dataframe with every column autofitted to its content (wide tables
    scroll sideways: no column is squeezed or cut). A cell without a value is
    empty (Streamlit writes "None")."""
    data = _percent_view(data, kw)
    kw.setdefault("placeholder", "")
    return st.dataframe(data, **_autofit_kwargs(data, kw))


def edit_df(data, **kw):
    """st.data_editor with every column autofitted to its content."""
    kw.setdefault("placeholder", "")
    edited = [c for c in data.columns if c not in (kw.get("disabled") or ())]
    return st.data_editor(data, **_autofit_kwargs(data, kw, edited))


def info_editor(tickers: list, key: str):
    """Editable Name / Type / Currency / Country / Sector / Industry for `tickers` (user values over
    Yahoo's, kept by updates). Values are checked against Yahoo Finance before
    being saved: types and sectors from Yahoo's lists, currencies Yahoo quotes."""
    if not tickers:
        return
    from data import index_groups, indices
    from data import workspace as ws
    wsdata = ws.load()
    group_ids = {g["name"]: g["id"] for g in index_groups.all_groups(wsdata)}
    rows = []
    with cs.composite_read():
        infos = {t: (cs.asset_info(t), cs.asset_info(t, auto_only=True)) for t in tickers}
    for t in tickers:
        eff, auto = infos[t]
        rows.append({"Ticker": t, "Name": eff["name"] or "", "Type": eff["type"],
                     "Currency": eff["currency"], "Country": eff["country"] or "", "Sector": eff["sector"],
                     "Industry": eff["industry"] or "",
                     "Index (official)": indices.membership(t),
                     "My index groups": [index_groups.name_of(g, wsdata)
                                         for g, src in index_groups.groups_of(t, wsdata)
                                         if src == "user"],
                     "Yahoo Finance says": " · ".join(
                         x for x in (auto["type"], auto["currency"], auto["sector"]) if x)
                     or "—"})
    # Ticker is a plain, locked column (an editor's index can be edited)
    src = pd.DataFrame(rows)
    revision = st.session_state.get(f"info_rev_{key}", 0)
    autosave = st.checkbox(
        "Save automatically", value=False, key=f"info_autosave_{key}",
        help="On: every change is checked against Yahoo Finance and saved as soon as you "
             "leave the cell. Off: changes are saved only with *Save changes*.")
    edited = edit_df(
        src, width="stretch", key=f"info_editor_{key}_{revision}_{hash(tuple(tickers))}", hide_index=True,
        num_rows="fixed", disabled=["Ticker", "Index (official)", "Yahoo Finance says"],
        column_config={
            "Ticker": st.column_config.TextColumn("Ticker", disabled=True),
            "Name": st.column_config.TextColumn("Name"),
            "Type": st.column_config.SelectboxColumn("Type", options=cs.ASSET_TYPES),
            "Currency": st.column_config.SelectboxColumn(
                "Currency", options=cs.CURRENCY_CHOICES,
                help="Currencies quoted by Yahoo Finance (GBp = pence)."),
            "Sector": st.column_config.SelectboxColumn(
                "Sector", options=cs.YF_SECTORS, help="Yahoo Finance sectors (stocks)."),
            "Index (official)": st.column_config.TextColumn(
                "Index (official)", disabled=True,
                help="Membership of the shipped indices (cannot be removed)."),
            "My index groups": st.column_config.MultiselectColumn(
                "My index groups", options=list(group_ids),
                help="Your own index memberships (private): shipped indices or your "
                     "groups (*Manage my index groups*). Used by the Index filter and "
                     "by the local CAPM benchmark."),
        })
    edit_cols = ["Name", "Type", "Currency", "Country", "Sector", "Industry"]

    def _groups(v):
        return sorted(x for x in (list(v) if isinstance(v, (list, tuple, np.ndarray))
                                  else []) if x)
    changed = not edited[edit_cols].fillna("").astype(str).equals(
        src[edit_cols].fillna("").astype(str)) or any(
        _groups(a) != _groups(b) for a, b in zip(edited["My index groups"],
                                                 src["My index groups"], strict=True))
    clicked = False if autosave else st.button(":material/save: Save changes", key=f"btn_save_info_{key}")
    if clicked or (autosave and changed):
        saved, notes, errors = [], [], []
        for i, row in edited.iterrows():
            tk = src.at[i, "Ticker"]          # from the original table, never the edited one
            eff, auto = cs.asset_info(tk), cs.asset_info(tk, auto_only=True)
            upd = {}
            for f, col in (("name", "Name"), ("type", "Type"),
                           ("currency", "Currency"), ("country", "Country"), ("sector", "Sector"),
                           ("industry", "Industry")):
                new = row[col] if isinstance(row[col], str) else ""
                new = new.strip()
                if new == (eff[f] or ""):
                    continue                           # unchanged
                ok, msg = cs.validate_info(tk, f, new)
                if not ok:
                    errors.append(f"{tk}: {msg}")
                    continue
                if msg:
                    notes.append(msg)
                # cleared or equal to Yahoo's value -> drop the override
                upd[f] = "" if (not new or new == (auto[f] or "")) else new
            new_groups = _groups(row["My index groups"])
            if new_groups != _groups(src.at[i, "My index groups"]):
                try:
                    index_groups.set_members(tk, [group_ids[n] for n in new_groups
                                                  if n in group_ids])
                    saved.append(tk)
                except ValueError as e:
                    errors.append(f"{tk}: {e}")
            if upd:
                cs.set_user_info(tk, **upd)
                if tk not in saved:
                    saved.append(tk)
        st.session_state[f"info_msgs_{key}"] = (saved, notes, errors)
        st.session_state[f"info_rev_{key}"] = revision + 1
        st.rerun()
    saved, notes, errors = st.session_state.pop(f"info_msgs_{key}", ([], [], []))
    if saved:
        st.success("Saved: " + ", ".join(saved) + ". Kept when the tickers are updated.")
    for n in notes:
        st.warning("Different from Yahoo Finance — " + n)
    for e in errors:
        st.error("Not saved — " + e)
    index_groups_manager(key)


def index_groups_manager(key: str):
    """Create, rename, set the CAPM benchmark of, or delete my own index groups
    (private to my workspace; in the backup)."""
    from data import index_groups
    ss = st.session_state

    def done(gid, text):                       # shown by the next run, with that group selected
        ss[f"grp_done_{key}"] = (gid, text)
        ss[f"info_rev_{key}"] = ss.get(f"info_rev_{key}", 0) + 1
        st.rerun()
    with st.popover(":material/label: Manage my index groups"):
        st.caption("Your own index groups (private). Assign instruments in the "
                   "**My index groups** column. A group's benchmark is used by the local "
                   "CAPM for its members; leave it empty to choose per asset.")
        mine = index_groups.custom_groups()
        saved, said = ss.pop(f"grp_done_{key}", (None, ""))
        if saved is not None:
            ss[f"grp_sel_{key}"] = saved
            for k in ("name", "bench"):                    # as saved, and an empty new group
                ss.pop(f"grp_{k}_{key}_{saved}", None)
                ss.pop(f"grp_{k}_{key}_", None)
        opts = ["", *mine]
        gid = st.selectbox("Group", opts, key=f"grp_sel_{key}",
                           format_func=lambda g: "+ New group" if not g else mine[g]["name"])
        cur = mine.get(gid, {}) if gid else {}
        c1, c2 = st.columns(2)
        name = c1.text_input("Name", value=cur.get("name", ""), key=f"grp_name_{key}_{gid}")
        bench = c2.text_input("Benchmark (optional)", value=cur.get("benchmark", ""),
                              key=f"grp_bench_{key}_{gid}",
                              help="A public Yahoo ticker, e.g. an accumulating index ETF.")
        b1, b2 = st.columns(2)
        if b1.button(":material/save: Save group", key=f"grp_save_{key}"):
            try:
                new = index_groups.save_group(name, bench, gid or None)
            except ValueError as e:
                st.error(str(e))
            else:
                done(new, f"Group '{index_groups.name_of(new)}' saved: assign instruments to it "
                          "in the My index groups column of the table.")
        if gid and b2.button(":material/delete: Delete group", key=f"grp_del_{key}"):
            index_groups.delete_group(gid)
            done("", f"Group '{cur.get('name', gid)}' deleted.")
        if said:
            st.success(said)


CHART_POINTS = 1500


def thin(data, n: int = CHART_POINTS):
    """At most about n evenly spaced rows (first and last kept), for DRAWING a
    chart only: tables and every calculation use the full data."""
    if len(data) <= n:
        return data
    step = -(-len(data) // n)
    keep = list(range(0, len(data), step))
    if keep[-1] != len(data) - 1:
        keep.append(len(data) - 1)
    return data.iloc[keep]


def history_chart(data: pd.DataFrame, colors: list):
    """The columns of `data` over time. The axis always gives the year (the
    default one writes months only under a long history)."""
    import altair as alt
    days = (data.index[-1] - data.index[0]).days
    if days > 3 * 365:
        axis = alt.Axis(format="%Y", tickCount=alt.TimeIntervalStep(
            "year", max(1, round(days / 365 / 10))))
    else:
        axis = alt.Axis(format="%b %Y" if days > 60 else "%d %b %Y", tickCount=6,
                        labelOverlap=True)
    cols = list(data.columns)
    long = thin(data).rename_axis("Date").reset_index().melt("Date", var_name="Series",
                                                            value_name="Price")
    st.altair_chart(alt.Chart(long, height=320).mark_line(strokeWidth=1.5).encode(
        x=alt.X("Date:T", title=None, axis=axis),
        y=alt.Y("Price:Q", title=None),
        color=alt.Color("Series:N", title=None,
                        scale=alt.Scale(domain=cols, range=colors[:len(cols)]),
                        legend=alt.Legend(orient="bottom") if len(cols) > 1 else None),
        tooltip=[alt.Tooltip("Date:T", format="%Y-%m-%d"), alt.Tooltip("Series:N"),
                 alt.Tooltip("Price:Q", format=",.2f")]), width="stretch")


LATE = {"No data yet": "the source has no price for it yet",
        "Update due": "the next update brings it",
        "Stale": "this history is late, load it again",
        "Update failed": "the last update failed, load it again"}


def late_note(ticker: str) -> str:
    """Why a history does not end on the last completed session ("" when it does,
    and for an import or a custom range)."""
    state = cs.freshness(ticker, cs._read_meta_ro(ticker))
    if state not in LATE:
        return ""
    return (f"The last completed session is {cs.expected_last_session(ticker):%Y-%m-%d}: "
            f"{LATE[state]} (*{state}*).")


def show_ticker(ticker: str, df: pd.DataFrame, source: str,
                extended: bool = False, key: str = ""):
    """Show last-day OHLCV + full history for a single ticker.
    `extended`: also show Adj Close (2-line chart) and Dividends, if cached."""
    st.caption(LABELS.get(source, source))
    show_ext = extended and cs.has_extras(df)
    if extended and not show_ext:
        st.info("Adj Close & Dividends are not in the cache for this ticker"
                + (" (the imported file does not have them)."
                   if source == "imported" else ": press **Load** to download them."))
    last_row = df.iloc[-1]
    last_date = df.index[-1]
    st.subheader(f"{ticker} — last trading day: {last_date.strftime('%Y-%m-%d')}")
    _ai = cs.asset_info(ticker)
    _desc = [x for x in (_ai["name"], _ai["type"], _ai["sector"], _ai["industry"],
                         _ai["currency"]) if x]
    if _desc:
        st.caption(" · ".join(_desc))
    late = late_note(ticker)
    if late:
        st.caption(late)
    show_euro_note([ticker])

    metric_row([("Open", f"{last_row['Open']:,.2f}"), ("High", f"{last_row['High']:,.2f}"),
                ("Low", f"{last_row['Low']:,.2f}")])
    metric_row([("Close", f"{last_row['Close']:,.2f}"), ("Volume", fmt_volume(last_row["Volume"])),
                *([("Adj Close", f"{last_row['Adj Close']:,.2f}",
                    "Close adjusted for splits and dividends (total return).")]
                  if show_ext else [])])
    if show_ext:
        last_year = df.loc[df.index > last_date - pd.DateOffset(years=1), "Dividends"]
        st.caption(
            f"Dividends in the last 12 months: **{last_year.sum():.2f}** "
            f"({int((last_year > 0).sum())} payments) · "
            f"total payments in history: {int((df['Dividends'] > 0).sum())}"
        )
        ign = cs.data_notes(ticker)["ignored_dividends"]
        if ign:
            with st.expander(f":material/warning: {len(ign)} Yahoo dividends ignored — Adj Close recomputed"):
                st.write("These dividends are worth half the share price or more, "
                         "so they are treated as data errors (they would make Adj "
                         "Close negative).")
                show_df(pd.DataFrame(ign).rename(columns={
                    "date": "Date", "dividend": "Yahoo dividend",
                    "close_before": "Close before"}).set_index("Date"),
                    width="stretch")

    cols = ["Open", "High", "Low", "Close", "Volume"]
    if show_ext:
        cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends"]
    st.write(f"### Full history ({len(df)} rows)")
    history_chart(df[["Close", "Adj Close"] if show_ext else ["Close"]], ["#4c78a8", "#f58518"])
    st.caption("The cache stores completed sessions only: today's bar appears "
               "after the market closes.")
    table = df[cols].sort_index(ascending=False)
    show_df(table, width="stretch", column_config={
        "_index": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
        "Volume": whole_col(),
        **{c: money_col() for c in cols if c not in ("Volume", "Dividends")}})
    st.download_button(
        f":material/download: Download {ticker}.csv" + (" (OHLCV + Adj Close + Dividends)" if show_ext
                                       else " (OHLCV)"),
        data=df[cols].to_csv(date_format="%Y-%m-%d").encode("utf-8"),
        file_name=f"{ticker}.csv", mime="text/csv", key=f"dl_{key}_{ticker}",
    )




PICK_FILTERS = ("Index", "Country", "Sector", "Currency", "Type", "Cache")


# --- selection: one implementation for Catalog, Cache, Watchlists and Markowitz ------
# The selection is APPLICATION state: a set in st.session_state[key + "_sel"]. The
# table that shows it is a widget whose key changes (key + "_ver") whenever the
# selection is replaced, so the widget is rebuilt from the set and never written
# after it exists. Every button changes the set in an on_click callback (run before
# the script), never after the widgets were drawn.
def selection(key: str) -> set:
    return st.session_state.setdefault(key + "_sel", set())


def set_selection(key: str, tickers):
    """Replace the selection (callbacks, or before the table is drawn)."""
    ss = st.session_state
    ss[key + "_sel"] = set(tickers)
    ss[key + "_ver"] = ss.get(key + "_ver", 0) + 1
    ss.pop(key + "_followed", None)                      # chosen: no longer the filters' one


def _follow_filters(key: str, tickers):
    """Select what the filters show, as *Select all filtered* would, until the selection
    is touched (a tick, a button, another tab): then it is kept when they change."""
    ss, now = st.session_state, frozenset(tickers)
    if ss.get(key + "_followed") == selection(key) != now:
        set_selection(key, now)
        ss[key + "_followed"] = now


def _add_selection(key: str, tickers):
    set_selection(key, selection(key) | set(tickers))


def pick(df: pd.DataFrame, key: str, filters=PICK_FILTERS, initial=None,
         height: int = 300, label: str = "selected", columns=None, search_text=None, filter_defaults=None,
         start_full: bool = False) -> list:
    """The asset selection table: search (ticker or name), multiselect filters
    on the given columns (empty by default = no restriction; any of the values
    within a filter, all the filters together), a Select tick per row, *Select all filtered* (the
    rows matching the filters only) and *Clear selection*. Changing a filter
    keeps the selection. Returns the selection in table order. Works on
    metadata only: nothing is read or downloaded here. `columns`: the columns
    shown (default: all). `start_full`: every filtered row starts selected
    (_follow_filters)."""
    from data import catalog
    ss = st.session_state
    if key + "_sel" not in ss:
        set_selection(key, initial or [])
        if start_full:
            ss[key + "_followed"] = frozenset(selection(key))
    cols = [c for c in filters if c in df.columns]
    text = (st.text_input("Search ticker or name", key=key + "_text")
            if search_text is None else search_text)
    chosen = {}
    # four filters a row (stacked on phones): wide enough for the chosen values
    grid = [g for _ in range(0, len(cols), 4) for g in st.columns(4)]
    for c, place in zip(cols, grid):
        if c == "Index":                                 # market groups: union, fixed order
            chosen[c] = place.multiselect(catalog.GROUP_LABEL, catalog.group_options(df[c]),
                                          key=f"{key}_f_{c}", placeholder="All",
                                          help=catalog.GROUP_HELP)
            continue
        opts = sorted(set(df[c].astype(str)) - {""})       # empty = no restriction, as
        defaults = (filter_defaults or {}).get(c, [])
        opts = sorted(set(opts).union(defaults))
        chosen[c] = place.multiselect(c, opts, default=defaults or None, key=f"{key}_f_{c}",   # in the Cache filters
                                      placeholder="All")
    view = catalog.filter_frame(df, text, **chosen)
    if start_full:
        _follow_filters(key, view["Ticker"])
    return pick_table(view, df, key, height=height, label=label, columns=columns)


def pick_table(view: pd.DataFrame, df: pd.DataFrame, key: str, height: int = 300,
               label: str = "selected", columns=None, column_config=None) -> list:
    """The selectable table of `view` (rows already filtered / sorted by the
    caller; `df` = every row, for the order of the result): Select ticks,
    *Select all filtered*, *Clear selection*."""
    ss = st.session_state
    sel = selection(key)
    sel &= set(df["Ticker"])                             # rows that no longer exist
    b = flow_row()
    b.button(f"Select all filtered ({len(view)})", key=f"btn_{key}_all",
              disabled=view.empty, on_click=_add_selection,
              args=(key, list(view["Ticker"])))
    b.button("Clear selection", key=f"btn_{key}_clear", disabled=not sel,
              on_click=set_selection, args=(key, []))
    shown = view if columns is None else view[[c for c in columns if c in view.columns]]
    shown = shown.assign(Select=view["Ticker"].isin(sel))
    shown = shown[["Select"] + [c for c in shown.columns if c != "Select"]]
    ver = ss.get(key + "_ver", 0)
    cfg = {**(column_config or {}), "Select": st.column_config.CheckboxColumn(width="small")}
    ed = st.data_editor(shown, key=f"ed_{key}_{ver}_{hash(tuple(view['Ticker']))}",
                        hide_index=True, height=height, width="stretch",
                        disabled=[c for c in shown.columns if c != "Select"], placeholder="",
                        column_config=autofit_columns(shown, index=False, config=cfg))
    for t, on in zip(ed["Ticker"], ed["Select"]):        # edits of the visible rows only
        (sel.add if on else sel.discard)(t)
    b.caption(f"**{len(sel)}** {label} · {len(view)} of {len(df)} shown")
    order = {t: i for i, t in enumerate(df["Ticker"])}
    return sorted(sel, key=lambda t: order.get(t, len(order)))


NEW_WATCHLIST = "+ New watchlist…"


def add_to_watchlist(tickers: list, key: str, width="stretch"):
    """Add to watchlist: an existing watchlist or a new one, in one popover."""
    from data import watchlists as wl
    with st.popover(f":material/star: Add to watchlist ({len(tickers)})", disabled=not tickers,
                    width=width):
        names = wl.names()
        target = st.selectbox("Watchlist", [NEW_WATCHLIST] + names, key=f"{key}_wl_target")
        new = (st.text_input("Name of the new watchlist", key=f"{key}_wl_new")
               if target == NEW_WATCHLIST else "")
        name = new.strip() if target == NEW_WATCHLIST else target
        if st.button("Add", key=f"btn_{key}_wl_add", type="primary", disabled=not name):
            try:
                w = wl.add(name, tickers)
                st.success(f"'{w['name']}': {count(len(w['tickers']), 'asset')}.")
            except ValueError as e:
                st.error(str(e))


def coverage_input(key: str):
    """Historical coverage of a download: (label, start, end) for
    cache_store.get_data. Custom date range shows Start date and End date."""
    import datetime
    ss = st.session_state
    ss.setdefault(key, cs.DEFAULT_PERIOD)
    choice = st.selectbox("Historical coverage", cs.COVERAGE_CHOICES, key=key,
                          help="Stored history of new downloads (default 10 years). An "
                               "earlier start, or Full history, extends a stored history; "
                               "a shorter one never truncates it. This is not the period of "
                               "an analysis (chosen in the Markowitz tab).")
    if choice != cs.CUSTOM_RANGE:
        return choice, cs.history_start(choice), None
    today = datetime.date.today()
    ss.setdefault(key + "_start",                                         # set before the
                  (pd.Timestamp(today) - pd.DateOffset(years=10)).date())
    ss.setdefault(key + "_end", today)                                   # widgets: no value=
    c1, c2 = st.columns(2)
    s = c1.date_input("Start date", key=key + "_start", min_value=datetime.date(1950, 1, 1),
                      max_value=today, format="YYYY-MM-DD")
    e = c2.date_input("End date", key=key + "_end", min_value=datetime.date(1950, 1, 1),
                      max_value=today, format="YYYY-MM-DD")
    if s >= e:
        st.error("The start date must be before the end date.")
        return choice, None, None
    return f"{s} → {e}", pd.Timestamp(s), (None if e >= today else pd.Timestamp(e))
