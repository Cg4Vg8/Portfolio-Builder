"""
Asset catalog: every instrument the app knows (catalog/assets.csv), metadata
only — ticker, name, type, index membership, sector, industry, country,
exchange, trading currency and the first date Yahoo has. No price history is
needed to browse it; histories are downloaded on demand (Catalog tab) into
cache/. The core data (index levels, exchange rates, risk-free rates) ship in
seed/.

Rebuild the file after changing the index lists in indices.py (see
tools/build_catalog.py).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import indices

CATALOG = Path(__file__).parent / "catalog" / "assets.csv"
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
        _MEMO.update(stamp=stamp, df=df[COLUMNS])
    return _MEMO["df"]


def with_status(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """The catalog plus the instruments only in the cache (added by the user),
    with a Cache column: Core (shipped in seed/), Cached or Not cached. Only
    file names are listed: no history is read."""
    import cache_store as cs
    cat = load() if df is None else df
    cached = set(cs.cached_tickers())
    extra = sorted(cached - set(cat["Ticker"]))
    if extra:
        rows = []
        for t in extra:
            ai = cs.asset_info(t)
            rows.append({"Ticker": t, "Name": ai["name"] or "", "Type": ai["type"] or "",
                         "Index": "", "Sector": ai["sector"] or "",
                         "Industry": ai["industry"] or "", "Country": "", "Exchange": "",
                         "Currency": ai["currency"] or "", "From": ""})
        cat = pd.concat([cat, pd.DataFrame(rows, columns=COLUMNS)], ignore_index=True)
    core = set(indices.core_tickers())
    out = cat.copy()
    out["Cache"] = ["Core" if t in core and t in cached else
                    "Cached" if t in cached else "Not cached" for t in out["Ticker"]]
    return out


def filter_frame(df: pd.DataFrame, text: str = "", **equals) -> pd.DataFrame:
    """Rows whose ticker or name contains `text` (case ignored) and whose
    columns match the chosen values (lists; empty = any). Index matches a
    membership containing the value."""
    m = pd.Series(True, index=df.index)
    if text:
        t = text.strip().lower()
        m &= df["Ticker"].str.lower().str.contains(t, regex=False) | \
            df["Name"].str.lower().str.contains(t, regex=False)
    for col, values in equals.items():
        if values:
            if col == "Index":
                m &= df["Index"].apply(lambda s, v=values: any(x in s for x in v))
            else:
                m &= df[col].isin(values)
    return df[m]
