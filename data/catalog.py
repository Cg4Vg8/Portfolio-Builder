"""
Asset catalog: every instrument the app knows (catalog/assets.csv), metadata
only — ticker, name, type, index membership, sector, industry, country,
exchange, trading currency and the first date Yahoo has. No price history is
needed to browse it; histories are downloaded on demand (Catalog tab) into
cache/. The core data (exchange rates, risk-free rates, five default benchmark ETFs) ship
in seed/.

Rebuild the file after changing the index lists in indices.py (see
tools/build_catalog.py).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from data import cache_store as cs
from data import indices
from data import workspace as ws

CATALOG = Path(__file__).parents[1] / "catalog" / "assets.csv"
COLUMNS = ["Ticker", "Name", "Type", "Index", "Sector", "Industry", "Country",
           "Exchange", "Currency", "From"]
_MEMO: dict = {}


def load() -> pd.DataFrame:
    """The catalog (read once per file version; the caller must not modify it)."""
    try:
        stamp = CATALOG.stat().st_mtime_ns
    except OSError:
        return pd.DataFrame(columns=COLUMNS)
    if _MEMO.get("stamp") != stamp:
        df = pd.read_csv(CATALOG, keep_default_na=False, dtype=str)
        _MEMO.update(stamp=stamp, df=df[COLUMNS],
                     country=dict(zip(df["Ticker"], df["Country"])))
    return _MEMO["df"]


def country(ticker: str) -> str:
    """The country of a catalog instrument ("" outside the catalog)."""
    if "country" not in _MEMO:
        load()
    return _MEMO.get("country", {}).get(ticker, "")


def bulk_download_info(tickers):
    """Shipped instrument metadata of catalog tickers: their download asks
    Yahoo for the prices only (no Ticker.info request)."""
    fields = ("Name", "Type", "Currency", "Industry", "Sector", "Country", "Exchange")
    rows = load()
    result = {}
    for row in rows[rows.Ticker.isin(tickers)].to_dict("records"):
        if all(row[k] for k in ("Name", "Type", "Currency")):
            result[row["Ticker"]] = {k.lower(): row[k] for k in fields if row[k]}
    return result


MINE = ("Core", "In my cache", "Imported (private)")     # nothing to download for these


def status_of(ticker: str, mine: set, shared: set, core: set, start=None, end=None) -> str:
    """Cache status of one instrument for the current user (metadata only).
    `start` / `end`: the coverage about to be requested.
      Core                 official series shipped with the app
      Imported (private)   my CSV import (never downloaded)
      More history needed  in my cache, but the stored history does not cover
                           the requested range (a longer period, Full history,
                           an earlier custom start): one download extends it
      Update due / No data yet / Stale / Update failed  in my cache, without the
                           last session (cache_store.freshness)
      In my cache          in my cache, covering the request, up to date
      Available (shared) / Partially available  on the server (another user
                           downloaded it), covering / not covering the request
      Not downloaded
    Coverage follows what was REQUESTED (cache_store.covers): a recent IPO
    downloaded with Full history covers any longer request, so it is never
    asked again; days without trading (holidays) do not matter."""
    if ticker in core and ticker in mine:
        return "Core"
    if ticker in mine:
        if cs.is_private(ticker):
            return "Imported (private)"
        if start is not None and not cs.covers(ticker, start, end):
            return "More history needed"
        f = cs.freshness(ticker, cs._read_meta_ro(ticker))
        return f if f in cs.NOT_CURRENT else "In my cache"
    if ticker in shared:
        return ("Available (shared)" if start is None or cs.covers(ticker, start, end)
                else "Partially available")
    return "Not downloaded"


@cs.cached_table
def with_status(df: pd.DataFrame | None = None, start=None, end=None, also=()) -> pd.DataFrame:
    """The catalog plus the instruments only in my cache (added by me), with a
    Cache column (Core · In my cache · More history needed · Update due · No data
    yet · Stale · Update failed · Imported (private) · Available (shared) ·
    Partially available · Not downloaded). `also`: other instruments to list, in
    the catalog or not (those of a watchlist). Only file names and metadata are
    read: no history."""
    cat = load() if df is None else df
    cached = set(cs.cached_tickers())
    extra = sorted((cached | set(also)) - set(cat["Ticker"]))
    if extra:
        rows = []
        for t in extra:
            ai = cs.asset_info(t)
            rows.append({"Ticker": t, "Name": ai["name"] or "", "Type": ai["type"] or "",
                         "Index": "", "Sector": ai["sector"] or "",
                         "Industry": ai["industry"] or "", "Country": ai["country"] or "", "Exchange": "",
                         "Currency": ai["currency"] or "", "From": ""})
        cat = pd.concat([cat, pd.DataFrame(rows, columns=COLUMNS)], ignore_index=True)
    core = set(indices.core_tickers()) | cs.seed_tickers()
    shared = set(cs.shared_tickers())
    out = cat.copy()
    # Private overrides affect filters only in the current workspace.
    labels = ws.load().get("labels", {})
    for field in ("Name", "Type", "Currency", "Country", "Sector", "Industry"):
        overrides = {t: v[field.lower()] for t, v in labels.items() if v.get(field.lower())}
        if overrides:
            out[field] = out["Ticker"].map(overrides).fillna(out[field])
    # Index: official membership plus mine (" (mine)"), from the one resolver
    from data import index_groups
    data = ws.load()
    if data.get("members") or data.get("groups"):
        out["Index"] = [index_groups.label(t, data) for t in out["Ticker"]]
    out["Cache"] = [status_of(t, cached, shared, core, start, end) for t in out["Ticker"]]
    return out


WHOLE_HISTORY = ("Not downloaded", "Partially available", "More history needed")


@cs.cached_table
def _shared_behind() -> list:
    """Histories of the shared storage without the last session."""
    return [t for t in cs.shared_tickers()
            if cs.freshness(t, cs._read_meta_ro(t)) != "Up to date"]


def to_download(tickers, state: dict) -> list:
    """The tickers that need a network request (needs_download); `state`: ticker -> its
    Cache column."""
    behind = set(_shared_behind())
    return [t for t in tickers if needs_download(t, state[t], behind)]


def needs_download(ticker: str, status: str, shared_behind=None) -> bool:
    """A network request is needed to add the instrument to my cache (or bring
    it up to date): not on the server, shorter than requested (WHOLE_HISTORY:
    the whole requested range is downloaded), or without the last session
    (latest sessions only)."""
    if status in (*WHOLE_HISTORY, *cs.NOT_CURRENT):
        return True
    return status == "Available (shared)" and ticker in (
        _shared_behind() if shared_behind is None else shared_behind)


GROUP_LABEL = "Index"                 # the market-group filter, as its column
GROUP_HELP = ("Market groups: S&P 100, DAX 40, FTSE MIB, FTSE 100, and your own groups "
              "(marked (mine) in the table). Instruments in any of the chosen groups (an instrument in two groups is listed once); empty = "
              "no restriction. A filter only: it selects, downloads or computes nothing.")


def group_options(memberships=None) -> list:
    """The market groups, in the order of indices.INDICES, then any other
    membership found in `memberships` (comma-separated texts)."""
    from data import index_groups
    out = list(indices.INDICES)
    if memberships is not None:
        found = {index_groups.plain_name(x) for v in memberships
                 for x in str(v).split(",")} - {"", "nan"}
        out += sorted(found - set(out))
    return out


def in_groups(memberships: pd.Series, groups) -> pd.Series:
    """Rows belonging to ANY of `groups` (union; earlier group names are read as
    the current ones). No group = every row."""
    if not groups:
        return pd.Series(True, index=memberships.index)
    from data import index_groups
    want = {index_groups.plain_name(g) for g in groups}
    return memberships.fillna("").astype(str).map(
        lambda s: not want.isdisjoint(index_groups.plain_name(x) for x in s.split(","))
    ).astype(bool)


def filter_frame(df: pd.DataFrame, text: str = "", **equals) -> pd.DataFrame:
    """Rows whose ticker or name contains `text` (case ignored) and whose
    columns match the chosen values (lists; empty = any). Index: the rows in
    any of the chosen market groups (in_groups)."""
    m = pd.Series(True, index=df.index)
    if text:
        t = text.strip().lower()
        m &= df["Ticker"].str.lower().str.contains(t, regex=False) | \
            df["Name"].str.lower().str.contains(t, regex=False)
    for col, values in equals.items():
        if values:
            if col == "Index":
                m &= in_groups(df["Index"], values)
            else:
                m &= df[col].isin(values)
    return df[m]
