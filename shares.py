"""
Shares outstanding, for market capitalizations at a date (Black-Litterman).

Kept apart from the price cache, so a download asks Yahoo for prices only:
  - catalog stocks: catalog/shares.json, shipped with the app and refreshed
    weekly by GitHub Actions (tools/build_shares.py);
  - any other stock: fetched once with its first download (and again on
    request, Black-Litterman "Fetch / refresh"), stored in its cache metadata
    ("shares"), which takes precedence.
Every save of a stock's prices stores its market capitalization at the last
Close in the metadata ("market_cap", latest_cap): shown in the Cache tab.

A record holds the counts AS REPORTED (Yahoo get_shares_full: AAPL 2019 about
4.4 bn) and the stock splits. The stored Close is restated for every split up
to its last date, so a count of date d is put on the same basis by
multiplying it by the ratios of the splits after d and up to that last date:
shares × Close is then the capitalization of d.
"""
from __future__ import annotations

import functools
import json
from pathlib import Path

import numpy as np
import pandas as pd

SPIKE = 1.5                 # beyond x1.5 or /1.5 of its neighbours: a provider error
CHANGE = 0.02               # a count within 2% of the last one kept is not kept...
STALE_DAYS = 91             # ...unless that one is a quarter old
MAX_AGE_DAYS = 400          # an older report is not used for a date
SHIPPED = Path(__file__).parent / "catalog" / "shares.json"
SOURCE = "Yahoo Finance shares outstanding (as reported) and stock splits"


def _days(s) -> pd.Series:
    s = pd.to_numeric(pd.Series(s, dtype="float64"), errors="coerce")
    idx = pd.to_datetime(s.index)
    s.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
    s = s[np.isfinite(s) & (s > 0)]
    return s[~s.index.duplicated(keep="last")].sort_index()


def clean(raw) -> pd.Series:
    """Positive values, one per day (the last), isolated spikes removed
    (beyond x1.5 of the median of their neighbours). Yahoo's daily counts
    oscillate by a percent or two between sources: a value is kept only if it
    differs by over 2% from the last one kept or that one is a quarter old,
    and the last value always (capitalizations within 2%, for a small file)."""
    s = _days(raw)
    if len(s) >= 3:
        med = s.rolling(5, center=True, min_periods=3).median()
        s = s[(s / med).between(1 / SPIKE, SPIKE)]
    keep, last, at = [], None, None
    for i, (d, v) in enumerate(s.items()):
        if (last is None or abs(v / last - 1) > CHANGE or (d - at).days >= STALE_DAYS
                or i == len(s) - 1):
            keep.append(d)
            last, at = v, d
    return s[keep]


def fetch(ticker: str) -> dict | None:
    """Record from Yahoo (two requests), or None if Yahoo refuses or fails."""
    import cache_store as cs
    import yfinance as yf
    try:
        tk = yf.Ticker(ticker)
        cs._yahoo_gate()
        raw = tk.get_shares_full(start="1990-01-01")
        cs._yahoo_gate()
        splits = tk.get_splits()
    except Exception:                                            # noqa: BLE001
        return None
    s = clean(raw if raw is not None else [])
    sp = _days(splits if splits is not None else [])
    return {"history": [[str(d.date()), int(round(v))] for d, v in s.items()],
            "splits": [[str(d.date()), float(v)] for d, v in sp.items()],
            "checked": pd.Timestamp.today().strftime("%Y-%m-%d")}


@functools.lru_cache(maxsize=1)
def _shipped() -> dict:
    try:
        return json.loads(SHIPPED.read_text(encoding="utf-8"))["stocks"]
    except (OSError, ValueError, KeyError):
        return {}


def record(ticker: str, meta: dict | None = None) -> dict | None:
    """The fetched record of the cache (`meta`: its metadata, read if None),
    else the shipped one, else None."""
    if meta is None:
        import cache_store as cs
        meta = cs._read_meta_ro(ticker)
    own = meta.get("shares")
    if own and own.get("history") and "splits" in own:
        return own
    return _shipped().get(ticker)


def refresh(ticker: str) -> bool:
    """Fetch the record of a cached ticker again and store it, with the market
    capitalization it gives. True if stored."""
    import cache_store as cs
    got = fetch(ticker)
    if got is None or not got["history"]:
        return False
    meta = {**cs._read_meta_ro(ticker), "shares": got}
    cs._update_meta(ticker, {"shares": got, "market_cap": latest_cap(ticker, meta)})
    return True


def _count(rec, date, prices_end) -> tuple:
    if not rec or not rec.get("history"):
        return None, "no shares outstanding: press Fetch / refresh market capitalizations"
    d = pd.Timestamp(date).normalize()
    past = [(pd.Timestamp(a), v) for a, v in rec["history"] if pd.Timestamp(a) <= d]
    if not past:
        return None, f"shares outstanding start on {rec['history'][0][0]}, after {d.date()}"
    at, v = past[-1]
    if (d - at).days > MAX_AGE_DAYS:
        return None, f"last shares outstanding report {at.date()} is over a year before {d.date()}"
    end = pd.Timestamp(prices_end).normalize()
    for day, ratio in rec.get("splits") or []:
        if at < pd.Timestamp(day) <= end:
            v *= float(ratio)
    return float(v), at


def on(ticker: str, date, prices_end) -> tuple:
    """(shares, report date) of the last report on or before `date`, on the
    split basis of prices stored up to `prices_end`; or (None, reason)."""
    return _count(record(ticker), date, prices_end)


def major(currency: str, amount: float) -> tuple:
    """(amount, currency) in the major unit (pence -> pounds)."""
    import fx
    unit, factor = fx.MINOR_UNITS.get(currency, (currency, 1.0))
    return amount * factor, unit


def latest_cap(ticker: str, meta: dict) -> dict | None:
    """Market capitalization at the last stored Close, from the metadata of a
    stored history: {"value", "currency" (major unit), "date", "shares_date"},
    or None (not a stock, an import, no shares outstanding)."""
    info = meta.get("info") or {}
    ccy = info.get("currency") or meta.get("currency")
    if (meta.get("imported") or info.get("type") != "Stock" or not ccy
            or not meta.get("to") or not meta.get("last_close")):
        return None
    n, at = _count(record(ticker, meta), meta["to"], meta["to"])
    if n is None:
        return None
    value, unit = major(ccy, n * float(meta["last_close"]))
    if not np.isfinite(value) or value <= 0:
        return None
    return {"value": value, "currency": unit, "date": str(meta["to"]),
            "shares_date": str(at.date())}
