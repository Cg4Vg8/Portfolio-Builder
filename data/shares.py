"""
Market capitalizations of stored stocks, ETFs and funds, at any date.

  - stock: shares outstanding of the last report on or before the date × Close;
  - ETF / fund: fund size (total net assets) × Close(date) / Close(size date),
    i.e. the size moved with the price, flows in between ignored.

Kept apart from the prices, so a download of a catalog instrument asks Yahoo
for prices only:
  - catalog instruments: catalog/shares.json, shipped with the app and rebuilt
    weekly by GitHub Actions (tools/build_shares.py);
  - any other: fetched once with its first download or update (ensure; again
    at most monthly while missing), stored in its cache metadata ("shares",
    "fund_assets"), which takes precedence.
Every save of prices stores the capitalization at the last Close in the
metadata ("market_cap"): shown in the Cache tab, read by Black-Litterman.

Share records hold the counts AS REPORTED (Yahoo get_shares_full: AAPL 2019
about 4.4 bn) and the stock splits. The stored Close is restated for every
split up to its last date, so a count of date d is multiplied by the ratios of
the splits after d and up to that last date: shares × Close is then the
capitalization of d.
"""
from __future__ import annotations

import functools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

SPIKE = 1.5                 # beyond x1.5 or /1.5 of its neighbours: a provider error
CHANGE = 0.02               # a count within 2% of the last one kept is not kept...
STALE_DAYS = 91             # ...unless that one is a quarter old
MAX_AGE_DAYS = 400          # an older report or fund size is not used for a date
RETRY_DAYS = 30             # a missing record is asked for again at most monthly
PRICE_DAYS = 7              # the Close used is at most a week before the date
FUNDS = ("ETF", "Fund")
CAP_VERSION = 2             # of the stored "market_cap" (2: fund prices in the fund currency)
SHIPPED = Path(__file__).parents[1] / "catalog" / "shares.json"
SOURCE = ("Yahoo Finance shares outstanding (as reported), stock splits and fund "
          "total assets")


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


def _today() -> str:
    return pd.Timestamp.today().strftime("%Y-%m-%d")


# --- records from Yahoo -----------------------------------------------------------------
def fetch(ticker: str) -> dict | None:
    """Share record from Yahoo (two requests), or None if Yahoo refuses or fails."""
    import yfinance as yf

    from data import cache_store as cs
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
            "checked": _today()}


def fund_currency(name: str, quote_currency: str) -> str:
    """Currency of a fund's total assets: the share-class currency in its name
    ("... USD (Acc)"), else the quote currency in its major unit."""
    m = re.search(r"\b(USD|EUR|GBP|CHF|JPY|CAD|AUD|SEK|NOK|DKK)\b", name or "")
    return m.group(1) if m else major(quote_currency, 1.0)[1]


def fetch_fund(ticker: str) -> dict | None:
    """Fund size from Yahoo (Ticker.info totalAssets): {"assets", "currency",
    "date"}; None if Yahoo has none or fails."""
    import yfinance as yf

    from data import cache_store as cs
    try:
        cs._yahoo_gate()
        info = yf.Ticker(ticker).info or {}
    except Exception:                                            # noqa: BLE001
        return None
    v = info.get("totalAssets") or info.get("netAssets")
    if not v or not np.isfinite(float(v)) or float(v) <= 0:
        return None
    name = info.get("longName") or info.get("shortName") or ""
    return {"assets": float(v), "currency": fund_currency(name, info.get("currency") or ""),
            "date": _today(), "source": "Yahoo Finance total assets"}


# --- where a record comes from -----------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _doc() -> dict:
    try:
        return json.loads(SHIPPED.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _shipped() -> dict:
    return _doc().get("stocks", {})


def _shipped_funds() -> dict:
    return _doc().get("funds", {})


def record(ticker: str, meta: dict | None = None) -> dict | None:
    """The fetched share record of the cache (`meta`: its metadata, read if
    None), else the shipped one, else None."""
    if meta is None:
        from data import cache_store as cs
        meta = cs._read_meta_ro(ticker)
    own = meta.get("shares")
    if own and own.get("history") and "splits" in own:
        return own
    return _shipped().get(ticker)


def fund_record(ticker: str, meta: dict) -> dict | None:
    own = meta.get("fund_assets")
    return own if own and own.get("assets") else _shipped_funds().get(ticker)


def _type(meta: dict) -> str:
    return (meta.get("info") or {}).get("type") or ""


def _own_age(meta: dict, kind: str):
    """Days since the cache's own record was retrieved (None: no own record)."""
    own = meta.get("shares") if kind == "Stock" else meta.get("fund_assets")
    when = (own or {}).get("checked" if kind == "Stock" else "date")
    if not own or not when:
        return None
    return (pd.Timestamp.today().normalize() - pd.Timestamp(when).normalize()).days


def ensure(ticker: str, meta: dict, force: bool = False) -> dict:
    """Metadata updates that give a stored stock, ETF or fund a record when it
    has none, or renew its own record (not in the catalog) once it is a quarter
    old (STALE_DAYS). One Yahoo request or two; while Yahoo has nothing, asked
    again at most monthly (RETRY_DAYS, "cap_checked"); a failed renewal keeps
    the last valid record. Catalog instruments use the shipped data, renewed
    weekly by GitHub Actions. `force`: now. {} if nothing to do."""
    kind = _type(meta)
    if meta.get("imported") or (kind != "Stock" and kind not in FUNDS):
        return {}
    has = record(ticker, meta) if kind == "Stock" else fund_record(ticker, meta)
    age = _own_age(meta, kind)
    due = not has or (age is not None and age >= STALE_DAYS)
    checked = pd.to_datetime(meta.get("cap_checked"), errors="coerce")
    recent = pd.notna(checked) and (pd.Timestamp.today() - checked).days < RETRY_DAYS
    if not force and (not due or recent):
        return {}
    out = {"cap_checked": _today()}
    if kind == "Stock":
        got = fetch(ticker)
        if got and got["history"]:
            out["shares"] = got
    else:
        got = fetch_fund(ticker)
        if got:
            out["fund_assets"] = got
    return out


# --- capitalization ----------------------------------------------------------------------
def major_currency_code(currency) -> str:
    """Major unit of a currency code ('GBp' -> 'GBP'), '' if not a 3-letter code."""
    from engine import fx
    c = fx.major_currency(str(currency).strip() if currency else None)[0] or ""
    return c if re.fullmatch(r"[A-Z]{3}", c) else ""


def major(currency: str, amount: float) -> tuple:
    """(amount, currency) in the major unit (pence -> pounds)."""
    from engine import fx
    unit, factor = fx.MINOR_UNITS.get(currency, (currency, 1.0))
    return amount * factor, unit


def _count(rec, date, prices_end) -> tuple:
    if not rec or not rec.get("history"):
        return None, "no shares outstanding"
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


def _cached_rate(symbol: str):
    from data import cache_store as cs
    c = cs.load_column(symbol, "Close")
    return None if c is None or c.empty else c


def _in_fund_currency(prices: dict, quote: str, fund: str, load_rate) -> tuple:
    """{day: price} converted from the quote currency (major unit) into the
    fund currency, each at the rate of its own day (fx.resolve_rate, carried
    forward at most fx.FFILL_DAYS); (None, reason) if a rate is missing."""
    from engine import fx
    if quote == fund:
        return prices, None
    days = pd.DatetimeIndex(sorted(prices))
    rate, how = fx.resolve_rate(quote, fund, load_rate or _cached_rate, dates=days)
    if rate is None or rate.reindex(days).isna().any():
        return None, (f"no {quote}→{fund} exchange rate in the cache on "
                      f"{', '.join(str(d.date()) for d in days)}: download or update that "
                      "FX series, or enter the capitalization manually")
    return {d: p * float(rate[d]) for d, p in prices.items()}, None


def cap_at(ticker: str, date, close: pd.Series, meta: dict, currency: str,
           available: bool = False, load_rate=None) -> tuple:
    """(capitalization, None) at `date` from the stored Close series, or
    (None, reason). Capitalization: {"value", "currency" (major unit), "date"
    (of the Close used), "basis" (text)}.

    ETF / fund: the size is moved with the price IN THE FUND CURRENCY (a quote
    in EUR of a GBP fund is converted at the rate of each day), from the price
    date of the size (its provider "as_of" if any, else the date it was
    retrieved) to the Close used. `available`: only a size retrieved on or
    before `date` (what was known then, as Black-Litterman needs); otherwise a
    size retrieved later (up to MAX_AGE_DAYS) is moved back with the prices.
    load_rate(symbol): FX Close series (default: the cache)."""
    kind = _type(meta)
    if meta.get("imported") or (kind != "Stock" and kind not in FUNDS):
        return None, "not a stock, ETF or fund: enter its capitalization manually"
    if close is None or close.dropna().empty:
        return None, "no stored prices"
    close = close.dropna()
    d = pd.Timestamp(date).normalize()
    upto = close[close.index <= d]
    if upto.empty or (d - upto.index[-1]).days > PRICE_DAYS:
        return None, f"no stored Close within {PRICE_DAYS} days before {d.date()}"
    day, price = upto.index[-1], float(upto.iloc[-1])
    if kind == "Stock":
        if not currency:
            return None, "unknown quote currency"
        n, at = _count(record(ticker, meta), day, close.index[-1])
        if n is None:
            return None, at
        value, unit = major(currency, n * price)
        basis = f"Shares {at.date()} × Close {day.date()} (Yahoo)"
    else:
        rec = fund_record(ticker, meta)
        if not rec:
            return None, "no fund size"
        known = pd.Timestamp(rec["date"]).normalize()               # retrieved on
        at = pd.Timestamp(rec.get("as_of") or rec["date"]).normalize()   # refers to
        if available and known > d:
            return None, (f"fund size retrieved on {known.date()}, after {d.date()}: not "
                          "known at that date; enter its capitalization manually")
        if abs((day - at).days) > MAX_AGE_DAYS:
            return None, f"fund size of {at.date()} is over a year from {day.date()}"
        unit = major_currency_code(rec.get("currency"))
        quote = major_currency_code(currency)
        if not unit or not quote:
            return None, "unknown fund or quote currency: enter its capitalization manually"
        ref = close[close.index <= at]
        if ref.empty or (at - ref.index[-1]).days > PRICE_DAYS:
            return None, f"no stored Close within {PRICE_DAYS} days before the fund size date {at.date()}"
        ref_day = ref.index[-1]
        scale, _ = major(currency, 1.0)
        conv, why = _in_fund_currency({day: price * scale, ref_day: float(ref.iloc[-1]) * scale},
                                      quote, unit, load_rate)
        if conv is None:
            return None, why
        value = rec["assets"] * conv[day] / conv[ref_day]
        src = rec.get("source") or "Yahoo Finance total assets"
        moved = "" if day == ref_day else (
            f" × Close {day.date()} / Close {ref_day.date()}"
            + (f" (in {unit} at the rate of each day)" if quote != unit else "")
            + ", flows ignored")
        basis = f"Fund size {at.date()} ({src}){moved}"
    if not np.isfinite(value) or value <= 0:
        return None, "non-finite capitalization"
    return {"value": float(value), "currency": unit, "date": str(day.date()),
            "basis": basis}, None


def latest_cap(ticker: str, meta: dict, close: pd.Series | None = None) -> dict | None:
    """Capitalization at the last stored Close (`close`: the stored Close
    series, read if None), or None."""
    if meta.get("imported") or (_type(meta) != "Stock" and _type(meta) not in FUNDS):
        return None
    has = record(ticker, meta) if _type(meta) == "Stock" else fund_record(ticker, meta)
    if not meta.get("to") or not has:
        return None
    if close is None:
        from data import cache_store as cs
        close = cs.load_column(ticker, "Close")
    ccy = (meta.get("info") or {}).get("currency") or meta.get("currency") or ""
    cap, _ = cap_at(ticker, meta["to"], close, meta, ccy)
    return {**cap, "v": CAP_VERSION} if cap else None
