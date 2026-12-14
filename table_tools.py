"""
Excel-like tools for Streamlit tables: multi-level sort and a filter on every
column, all combinable and applied at once.

  sort_widget / apply_sort     sort levels "<column> ↑|↓" in priority order
  column_filters               one filter per column (AND between columns):
                                 text      -> checklist of values (OR within)
                                 numbers   -> range
                                 dates     -> range
                                 yes / no  -> Yes / No
  reset_filters                clears every column filter of a table

Widget keys carry a version number: resetting bumps it, so every filter is
recreated at its default (no stale widget state).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

BLANK = "(blank)"


# --- sort ---------------------------------------------------------------------------------
def sort_options(columns: list) -> list:
    return [f"{c} {d}" for c in columns for d in ("↑", "↓")]


def parse_sort(keys, columns: list) -> list:
    """[(column, ascending)] in priority order. A column chosen twice keeps its
    first position and its LAST direction (picking 'X ↓' after 'X ↑' flips X)."""
    order, direction = [], {}
    for k in keys or []:
        col, _, arrow = str(k).rpartition(" ")
        if col not in columns:
            continue
        if col not in direction:
            order.append(col)
        direction[col] = arrow != "↓"
    return [(c, direction[c]) for c in order]


def apply_sort(df: pd.DataFrame, levels: list) -> pd.DataFrame:
    """Stable multi-level sort; text case-insensitive; blanks last."""
    levels = [(c, a) for c, a in levels if c in df.columns]
    if not levels:
        return df.reset_index(drop=True)

    def _key(c):
        text = pd.api.types.is_string_dtype(c) or c.dtype == object
        return c.astype(str).str.upper() if text else c
    return df.sort_values([c for c, _ in levels], ascending=[a for _, a in levels],
                          na_position="last", key=_key, kind="stable").reset_index(drop=True)


def sort_widget(prefix: str, columns: list, default: list, container=st) -> list:
    """Multiselect of sort levels; returns [(column, ascending)]."""
    key = f"{prefix}_sort"

    def _normalize():
        st.session_state[key] = [f"{c} {'↑' if a else '↓'}"
                                 for c, a in parse_sort(st.session_state.get(key), columns)]
    st.session_state.setdefault(key, list(default))
    container.multiselect(
        "Sort by (levels in order of priority)", sort_options(columns), key=key,
        on_change=_normalize, placeholder=", ".join(default),
        help="Like Excel's Sort: the first level sorts, the next ones break ties. "
             "↑ ascending (A→Z, oldest, smallest), ↓ descending. Choosing the other arrow "
             "of a column already in the list flips it in place.")
    return parse_sort(st.session_state.get(key), columns) or parse_sort(default, columns)


# --- column filters ---------------------------------------------------------------------
def _version(prefix: str) -> int:
    return int(st.session_state.get(f"{prefix}_ver", 0))


def reset_filters(prefix: str):
    """Callback: every column filter of the table back to 'no filter'."""
    for key in st.session_state.pop(f"{prefix}_defaults", {}):
        st.session_state.pop(key, None)
    st.session_state[f"{prefix}_ver"] = _version(prefix) + 1


def _kind(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "bool"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "date"
    if pd.api.types.is_numeric_dtype(s):
        return "number"
    return "text"


def _text_values(s: pd.Series) -> pd.Series:
    return s.astype(object).where(s.notna() & (s.astype(str).str.strip() != ""), BLANK).astype(str)


def column_filters(df: pd.DataFrame, prefix: str, columns: list | None = None,
                   n_cols: int = 3) -> tuple:
    """Render one filter per column (in the current container) and return
    (filtered df, list of active filters as text)."""
    return _filter_columns(df, prefix, columns, st.columns(n_cols))


def active_column_filters(df: pd.DataFrame, prefix: str, columns: list) -> tuple:
    """Apply saved filter values without creating widgets."""
    return _filter_columns(df, prefix, columns, None)


def _filter_columns(df, prefix, columns, grid):
    ver = _version(prefix)
    cols = [c for c in (columns or list(df.columns)) if c in df.columns]
    ss = st.session_state
    previous = ss.get(f"{prefix}_defaults", {})
    if grid is None:
        # Keep active widget values across Streamlit's hidden-widget cleanup.
        active_keys = {k for k, default in previous.items() if _is_active(k, default)}
        for k in active_keys:
            ss[k] = ss[k]
        if not active_keys:
            return df, []
    mask = pd.Series(True, index=df.index)
    active, defaults = [], {}
    for i, c in enumerate(cols):
        s = df[c]
        box = grid[i % len(grid)] if grid is not None else None
        kind = _kind(s)
        key = f"{prefix}_f{ver}_{c}"
        if grid is None and not any(k == key or k.startswith(key + "_") for k in active_keys):
            continue
        if kind == "bool":
            defaults[key] = None
            v = box.segmented_control(c, ["Yes", "No"], key=key) if box is not None else ss.get(key)
            if v:
                mask &= s.fillna(False).astype(bool) == (v == "Yes")
                active.append(f"{c}: {v}")
        elif kind == "date":
            d = s.dropna()
            if d.empty:
                continue
            lo, hi = d.min().date(), d.max().date()
            if hi <= lo:
                continue
            range_key = f"{key}_{lo}_{hi}"
            defaults[range_key] = (lo, hi)
            rng = (box.slider(c, min_value=lo, max_value=hi, value=(lo, hi),
                             key=range_key, format="YYYY-MM-DD")
                   if box is not None else ss.get(range_key, (lo, hi)))
            if tuple(rng) != (lo, hi):
                a, b = pd.Timestamp(rng[0]), pd.Timestamp(rng[1]) + pd.Timedelta(days=1)
                mask &= s.notna() & (s >= a) & (s < b)
                active.append(f"{c}: {rng[0]} → {rng[1]}")
        elif kind == "number":
            d = s.dropna()
            if d.empty:
                continue
            is_int = pd.api.types.is_integer_dtype(d) or bool((d == np.floor(d)).all())
            lo, hi = (int(d.min()), int(d.max())) if is_int else (float(d.min()), float(d.max()))
            if hi <= lo:
                continue
            step = 1 if is_int else max((hi - lo) / 200.0, 1e-6)
            range_key = f"{key}_{lo}_{hi}"
            defaults[range_key] = (lo, hi)
            rng = (box.slider(c, min_value=lo, max_value=hi, value=(lo, hi), step=step,
                             key=range_key)
                   if box is not None else ss.get(range_key, (lo, hi)))
            if tuple(rng) != (lo, hi):
                mask &= s.notna() & (s >= rng[0]) & (s <= rng[1])
                active.append(f"{c}: {rng[0]:g} → {rng[1]:g}")
        elif c == "Index":                    # market groups: membership, union
            import catalog
            import indices
            opts = catalog.group_options(s)
            if box is not None:
                counts = {g: int(catalog.in_groups(s, [g]).sum()) for g in opts}
            defaults[key] = []
            if key in st.session_state:       # earlier group names read as the new ones
                st.session_state[key] = list(dict.fromkeys(
                    g for g in map(indices.group_name, st.session_state[key]) if g in opts))
            chosen = (box.multiselect(catalog.GROUP_LABEL, opts, key=key,
                                     placeholder="All", help=catalog.GROUP_HELP,
                                     format_func=lambda x, counts=counts: f"{x} · {counts[x]}")
                      if box is not None else ss.get(key, []))
            if chosen:
                mask &= catalog.in_groups(s, chosen)
                active.append(f"{catalog.GROUP_LABEL}: " + ", ".join(chosen))
        else:
            vals = _text_values(s)
            counts = vals.value_counts()
            if box is not None:
                opts = sorted(counts.index, key=lambda x: (x == BLANK, str(x).upper()))
            defaults[key] = []
            if key in st.session_state:          # values that no longer exist (deleted,
                st.session_state[key] = [v for v in st.session_state[key] if v in counts.index]
            chosen = (box.multiselect(c, opts, key=key, placeholder="All",
                                     format_func=lambda x, counts=counts: f"{x} · {counts[x]}")
                      if box is not None else ss.get(key, []))
            if chosen:
                mask &= vals.isin(chosen)
                active.append(f"{c}: " + ", ".join(chosen[:3])
                              + (f" +{len(chosen) - 3}" if len(chosen) > 3 else ""))
    if grid is not None:
        ss[f"{prefix}_defaults"] = defaults
    return df[mask], active


def _is_active(key, default):
    value = st.session_state.get(key)
    return value not in (default, None, [], ()) and not (
        isinstance(default, tuple) and tuple(value) == default)


def n_active(prefix: str) -> int:
    """Number of column filters currently set, read from the widget state before
    the widgets are drawn (so a label above them is never one click behind)."""
    defaults = st.session_state.get(f"{prefix}_defaults", {})
    return sum(_is_active(k, d) for k, d in defaults.items())
