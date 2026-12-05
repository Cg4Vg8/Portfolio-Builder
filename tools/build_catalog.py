"""
Rebuild catalog/assets.csv from the lists in indices.py: rows already in the
catalog are kept as they are; a new ticker gets its metadata from the local
cache (if downloaded) or from Yahoo Finance (name, type, sector, industry,
country, exchange, currency) and its first date from Yahoo. Rows of tickers
no longer listed are dropped. Run it after changing indices.py:

    python tools/build_catalog.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

import cache_store as cs  # noqa: E402
import catalog  # noqa: E402
import indices  # noqa: E402


def row(t: str) -> dict:
    if t not in set(cs.cached_tickers()):
        cs.get_data(t, start=cs.history_start("Full history"))     # metadata and first date
    meta, ai = cs._read_meta_ro(t), cs.asset_info(t)
    inf = meta.get("info") or {}
    return {"Ticker": t, "Name": ai["name"] or "", "Type": ai["type"] or "",
            "Index": indices.membership(t), "Sector": ai["sector"] or "",
            "Industry": ai["industry"] or "", "Country": inf.get("country") or "",
            "Exchange": inf.get("exchange") or "", "Currency": ai["currency"] or "",
            "From": meta.get("from") or ""}


def main():
    old = catalog.load().set_index("Ticker")
    rows = []
    for t in indices.catalog_tickers():
        r = old.loc[t].to_dict() | {"Ticker": t} if t in old.index else row(t)
        r["Index"] = indices.membership(t)                 # always from indices.py
        rows.append(r)
    df = pd.DataFrame(rows)[catalog.COLUMNS].sort_values("Ticker")
    catalog.CATALOG.parent.mkdir(exist_ok=True)
    df.to_csv(catalog.CATALOG, index=False, encoding="utf-8")
    print(f"catalog: {len(df)} instruments")


if __name__ == "__main__":
    main()
