"""
Currency conversion of price series into a base currency.

A price P in currency CCY is converted with the daily exchange rate
X_t = units of BASE per 1 CCY (Yahoo symbol "<CCY><BASE>=X", e.g. USDEUR=X):

    P^base_t = P_t * X_t   =>   1 + r^base_t = (1 + r_t)(1 + r^X_t)

so the return in the base currency includes the exchange-rate return.
Minor units (GBp = pence, ZAc, ILA) are first divided by 100.

Every rate is cleaned before use (clean_rate): numeric, finite and strictly
positive values only — 0, negative, inf, NaN or text are dropped, never
replaced by 1 or by a later value —, one value per date (the last), sorted.
A date without a valid rate at most FFILL_DAYS old is left without a price
(NaN) and counted in the Status; nothing is filled backward.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

# analysis currencies offered by the Markowitz tab
BASE_CURRENCIES = ["EUR", "USD", "GBP", "CHF", "JPY"]
MINOR_UNITS = {"GBp": ("GBP", 0.01), "GBX": ("GBP", 0.01), "ZAc": ("ZAR", 0.01),
               "ILA": ("ILS", 0.01)}
FFILL_DAYS = 7           # an FX rate is carried forward at most 7 calendar days


def clean_rate(rate) -> pd.Series:
    """Valid exchange rates only: numeric, finite, > 0; duplicated dates keep
    the last value; sorted by date."""
    if rate is None:
        return pd.Series(dtype=float)
    r = pd.to_numeric(pd.Series(rate), errors="coerce").astype(float)
    r = r[np.isfinite(r.to_numpy()) & (r.to_numpy() > 0)]
    return r[~r.index.duplicated(keep="last")].sort_index()


def as_of(rate: pd.Series, dates: pd.Index) -> pd.Series:
    """Rate on `dates` using the latest PAST valid value at most FFILL_DAYS
    calendar days old (holidays); NaN otherwise. Never looks forward, and the
    limit is in calendar days, not rows: a rate that stopped years ago is not
    reused. Invalid values (0, negative, inf) are skipped (clean_rate)."""
    rate = clean_rate(rate)
    if rate.empty:
        return pd.Series(float("nan"), index=dates)
    return rate.reindex(dates, method="ffill", tolerance=pd.Timedelta(days=FFILL_DAYS))


def major_currency(ccy: str | None):
    """(major currency, scale): 'GBp' -> ('GBP', 0.01), 'USD' -> ('USD', 1.0)."""
    if ccy in MINOR_UNITS:
        return MINOR_UNITS[ccy]
    return (ccy.upper() if ccy else None), 1.0


def fx_symbol(ccy: str, base: str) -> str:
    """Yahoo symbol of the rate BASE per 1 CCY."""
    return f"{ccy}{base}=X"


CROSS = ("USD", "GBP")      # a cross rate goes through one of these, in this order


def rate_symbols(ccy: str, base: str) -> set:
    """Every Yahoo symbol resolve_rate may read for the rate BASE per 1 CCY."""
    pairs = [(ccy, base)] + [p for via in CROSS if via not in (ccy, base)
                             for p in ((ccy, via), (via, base))]
    return {s for a, b in pairs for s in (fx_symbol(a, b), fx_symbol(b, a))}


def _ok(s):
    return s is not None and not clean_rate(s).empty


def resolve_rate(ccy: str, base: str, load_rate: Callable[[str], pd.Series | None], dates=None):
    """Daily rate BASE per 1 CCY, from one of these paths, in order of preference:
      1. direct     CCYBASE=X
      2. inverse    1 / BASECCY=X
      3. cross USD  CCYUSD=X x USDBASE=X  (each leg direct or inverse)
      4. cross GBP  the same through GBP: EUR and USD into CHF or JPY with the
                    core series only (GBPEUR, GBPUSD, GBPCHF, GBPJPY)
    With `dates`, the path that covers the most of them wins (a non-empty
    direct series that stops before the requested dates no longer hides a
    valid inverse or cross rate); paths are never mixed, so switching paths
    creates no artificial jump. A later path is only loaded when the earlier
    ones do not cover every date. load_rate(symbol) returns the series from
    the cache or downloads it from Yahoo. Returns (series, how) or (None, reason)."""
    if ccy == base:
        one = pd.Series(1.0, index=pd.DatetimeIndex(dates if dates is not None else []))
        return one, "1"
    loaded = {}

    def load(sym):
        if sym not in loaded:
            loaded[sym] = load_rate(sym)
        return loaded[sym]

    def legs(a, b):
        if a == b:
            yield pd.Series(dtype=float), "1"
            return
        s = load(fx_symbol(a, b))
        if _ok(s):
            yield clean_rate(s), fx_symbol(a, b)
        s = load(fx_symbol(b, a))
        if _ok(s):
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                inv = clean_rate(1.0 / clean_rate(s))
            if not inv.empty:
                yield inv, f"1/{fx_symbol(b, a)}"

    def paths():
        yield from legs(ccy, base)
        for via in CROSS:
            if via in (ccy, base):
                continue
            for s1, h1 in legs(ccy, via):
                for s2, h2 in legs(via, base):
                    at = s1.index.union(s2.index) if dates is None else dates
                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        cross = as_of(s1, at) * as_of(s2, at)
                    yield clean_rate(cross).reindex(at), f"{h1} × {h2}"

    best = None
    for s, how in paths():
        if dates is None:
            if s.notna().any():
                return s, how
            continue
        aligned = s if "×" in how else as_of(s, dates)
        aligned = aligned.reindex(dates)
        n = int(aligned.notna().sum())
        if best is None or n > best[0]:
            best = (n, aligned, how)
        if n == len(dates):
            break
    if best is not None:
        return best[1], best[2]
    return None, f"no Yahoo rate for {ccy}→{base} (direct, inverse, via USD or via GBP)"


def convert_prices(prices: pd.DataFrame, currencies: dict, base: str,
                   load_rate: Callable[[str], pd.Series | None]):
    """Convert every column of `prices` into `base`.

    currencies: {column: currency or None}; load_rate(symbol) -> rate series
    (index = dates) or None if unavailable.
    Returns (prices on the input dates - NaN where a series has no price or its
             rate is not available; nothing is dropped here, the caller decides
             the common dates after excluding unusable series -,
             info DataFrame indexed by Ticker: Currency, FX rate, Status, In base).

    Rates are aligned to the price dates using past values only (a rate is
    carried forward for at most FFILL_DAYS calendar days over holidays; never
    backward - see as_of()).

    "In base" is True only for the columns that really are in `base` (converted,
    or already in it). Columns with an unknown currency or without an FX rate
    are returned UNCONVERTED with In base = False: callers must not treat them
    as if they were in the base currency (see unconverted())."""
    out, rows = {}, []
    resolved = {}                 # one rate per currency: every column has the same dates
    for col in prices.columns:
        ccy, scale = major_currency(currencies.get(col))
        px = prices[col] * scale
        if ccy is None:
            out[col] = px
            rows.append((col, "?", "", "currency unknown: not converted", False))
        elif ccy == base:
            out[col] = px
            rows.append((col, ccy, "", "already in " + base, True))
        else:
            if ccy not in resolved:
                resolved[ccy] = resolve_rate(ccy, base, load_rate, dates=prices.index)
            rate, sym = resolved[ccy]
            if rate is None:
                out[col] = px
                rows.append((col, ccy, "", f"not converted: {sym}", False))
                continue
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                conv = px * rate
                before, after = px.to_numpy(float), conv.to_numpy(float)
                bad = ~np.isnan(after) & (~np.isfinite(after) | ((before > 0) & (after <= 0)))
            if bad.any():
                out[col] = conv.mask(bad)
                rows.append((col, ccy, sym, "invalid arithmetic in currency conversion", False))
                continue
            out[col] = conv
            lost = int((~np.isnan(before) & np.isnan(after)).sum())
            note = f"converted {ccy} → {base}"
            if lost:
                last = clean_rate(rate).index.max()
                note += (f" ({lost} date{'s' if lost != 1 else ''} without a rate within "
                         f"{FFILL_DAYS} days: no price there"
                         + (f"; latest rate {last.date()}" if pd.notna(last) and last < px.dropna().index.max()
                            - pd.Timedelta(days=FFILL_DAYS) else "") + ")")
            rows.append((col, ccy, sym, note, True))
    info = pd.DataFrame(rows, columns=["Ticker", "Currency", "FX rate", "Status", "In base"]) \
        .set_index("Ticker")
    return pd.DataFrame(out, index=prices.index), info


def unconverted(info: pd.DataFrame) -> dict:
    """{ticker: status} of the columns NOT in the base currency."""
    bad = info[~info["In base"].astype(bool)]
    return dict(zip(bad.index, bad["Status"]))
