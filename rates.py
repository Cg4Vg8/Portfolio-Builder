"""
Risk-free rate series, their quoting conventions and the choice of r_f.

Series (RATE_SERIES)
  ESTR   euro short-term rate, ECB data portal (overnight, simple, act/360, % p.a.)
  ^IRX   13-week US Treasury bill, Yahoo Finance (bank discount yield, 91 days,
         act/360, % p.a.)
Rates are series of RATES, not investable prices: money-market ETFs remain
ordinary assets.

Conventions. Every quote is converted to an annual EFFECTIVE rate:
  overnight act/360   r_eff = (1 + r/360)^365 - 1      (daily compounding)
  discount, 91 days   P = 1 - d * 91/360,  r_eff = (1/P)^(365/91) - 1
  manual input        taken as annual effective
The optimizer's mu is the arithmetic mean of daily returns x 252, so r_f is
used on the same scale:  r_f = ((1 + r_eff)^(1/252) - 1) x 252.

Value of r_f from a series: the latest value available on or before the end
date (default), the average over the analysis period, or the average over the
last X years up to the end date - never a later value.
"""
from __future__ import annotations

import io
import json
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

import cache_store as cs

PERIODS_PER_YEAR = 252
ECB_ESTR_URL = ("https://data-api.ecb.europa.eu/service/data/EST/B.EU000A2X2A25.WT"
                "?format=csvdata")


@dataclass(frozen=True)
class RateSeries:
    key: str
    name: str
    currency: str
    convention: str           # "overnight_act360" | "discount_91d"
    source: str


RATE_SERIES = {
    "ESTR": RateSeries("ESTR", "€STR — euro short-term rate", "EUR", "overnight_act360",
                       "ECB data portal"),
    "^IRX": RateSeries("^IRX", "13-week US Treasury bill (^IRX)", "USD", "discount_91d",
                       "Yahoo Finance"),
}
AUTO_BY_CURRENCY = {"EUR": "ESTR", "USD": "^IRX"}
CONVENTION_TEXT = {
    "overnight_act360": "overnight rate, simple interest act/360 → effective (1 + r/360)^365 − 1",
    "discount_91d": "bank discount yield on 91-day bills, act/360 → effective "
                    "(1/(1 − d·91/360))^(365/91) − 1",
    "effective": "annual effective rate (as entered)",
}


# --- conventions ---------------------------------------------------------------------
def to_effective(quote_pct, convention: str):
    """Annual effective rate (fraction) from a quote in % p.a."""
    r = np.asarray(quote_pct, float) / 100.0
    if convention == "overnight_act360":
        out = (1.0 + r / 360.0) ** 365 - 1.0
    elif convention == "discount_91d":
        out = (1.0 / (1.0 - r * 91.0 / 360.0)) ** (365.0 / 91.0) - 1.0
    elif convention == "effective":
        out = r
    else:
        raise ValueError(f"Unknown rate convention: {convention}")
    return out if out.ndim else float(out)


def effective_to_arithmetic(r_eff: float, ppy: int = PERIODS_PER_YEAR) -> float:
    """Annual effective -> the arithmetic scale of mu (daily rate x 252)."""
    return ((1.0 + r_eff) ** (1.0 / ppy) - 1.0) * ppy


def daily_rate(r_eff: pd.Series | float, days) -> pd.Series | float:
    """Return over `days` calendar days at the annual effective rate r_eff."""
    return (1.0 + r_eff) ** (np.asarray(days, float) / 365.0) - 1.0


# --- data ------------------------------------------------------------------------------
def _rates_dir() -> Path:
    d = Path(cs.CACHE_DIR) / "rates"
    d.mkdir(parents=True, exist_ok=True)
    return d


def ecb_download(url: str = ECB_ESTR_URL, timeout: float = 20.0) -> pd.Series:
    """€STR from the ECB data portal (TIME_PERIOD, OBS_VALUE in % p.a.)."""
    req = urllib.request.Request(url, headers={"User-Agent": "portfolio-optimizer"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:        # noqa: S310
        raw = resp.read().decode("utf-8")
    df = pd.read_csv(io.StringIO(raw), usecols=["TIME_PERIOD", "OBS_VALUE"])
    s = pd.Series(df["OBS_VALUE"].astype(float).to_numpy(),
                  index=pd.to_datetime(df["TIME_PERIOD"]), name="ESTR").sort_index()
    return s[~s.index.duplicated(keep="last")].dropna()


def load_estr(force: bool = False, downloader: Callable[[], pd.Series] | None = None):
    """€STR quotes (% p.a.), cached in cache/rates/ESTR.parquet and refreshed at
    most once a day. Returns (series or None, message)."""
    pq, meta_p = _rates_dir() / "ESTR.parquet", _rates_dir() / "ESTR.json"
    today = pd.Timestamp.today().normalize()
    cached = None
    if pq.exists():
        try:
            cached = pd.read_parquet(pq)["ESTR"]
        except Exception:
            cached = None
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    fresh = meta.get("fetched") == today.strftime("%Y-%m-%d")
    if cached is not None and fresh and not force:
        return cached, "from cache"
    try:
        s = (downloader or ecb_download)()
        if s is None or s.empty:
            raise ValueError("empty series")
        s.to_frame("ESTR").to_parquet(pq)
        meta_p.write_text(json.dumps({"fetched": today.strftime("%Y-%m-%d"),
                                      "source": RATE_SERIES["ESTR"].source}))
        return s, "downloaded from the ECB"
    except Exception as e:                                           # noqa: BLE001
        if cached is not None:
            return cached, f"ECB not reachable ({e}): cached data used"
        return None, f"ECB not reachable ({e})"


def cached_quotes(key: str) -> pd.Series | None:
    """Quotes (% p.a.) of a rate series as kept in the cache; nothing is downloaded."""
    if key == "ESTR":
        pq = _rates_dir() / "ESTR.parquet"
        try:
            return pd.read_parquet(pq)["ESTR"].dropna() if pq.exists() else None
        except Exception:                                            # noqa: BLE001
            return None
    df, _ = cs.load_cache(key)
    return None if df is None or df.empty else df["Close"].dropna()


def overview() -> pd.DataFrame:
    """One row per currency with a rate series (AUTO_BY_CURRENCY): the series in
    the cache, its dates and latest value, and the r_f it gives on the scale of mu."""
    rows = []
    for ccy, key in AUTO_BY_CURRENCY.items():
        rs = RATE_SERIES[key]
        q = cached_quotes(key)
        ok = q is not None and not q.empty
        eff = to_effective(float(q.iloc[-1]), rs.convention) if ok else None
        rows.append({
            "Currency": ccy, "Series": rs.name, "Source": rs.source,
            "From": q.index[0].date() if ok else None,
            "To": q.index[-1].date() if ok else None,
            "Latest quote (% p.a.)": float(q.iloc[-1]) if ok else None,
            "Effective (% p.a.)": eff * 100 if ok else None,
            "r_f (% p.a., scale of μ)": effective_to_arithmetic(eff) * 100 if ok else None,
            "In cache": "✓" if ok else "✗ (downloaded when needed)",
        })
    return pd.DataFrame(rows)


def load_series(key: str, yahoo_loader: Callable[[str], pd.Series | None],
                force: bool = False, ecb_downloader=None):
    """Quotes (% p.a.) of a rate series. Returns (series or None, message)."""
    if key == "ESTR":
        return load_estr(force, ecb_downloader)
    s = yahoo_loader(key)
    return (s, "Yahoo Finance") if s is not None and not s.dropna().empty \
        else (None, f"{key} not available on Yahoo Finance")


# --- choice of r_f -----------------------------------------------------------------------
VALUE_RULES = {"latest": "Latest available as of the end date",
               "period": "Average over the analysis period",
               "years": "Average over the last X years"}


@dataclass
class RiskFree:
    rate: float                      # arithmetic annual, the scale of mu (used everywhere)
    effective: float                 # annual effective
    source: str                      # "manual" or a RATE_SERIES key
    currency: str | None
    asof: pd.Timestamp | None        # last quote used
    rule: str                        # "manual" or a VALUE_RULES key
    convention: str
    notes: list = field(default_factory=list)
    series_eff: pd.Series | None = None   # effective rates by date (for the backtest)

    def describe(self) -> str:
        if self.source == "manual":
            return f"manual input: {self.effective:.2%} p.a. effective"
        rs = RATE_SERIES[self.source]
        how = {"latest": f"latest value ({self.asof.date()})",
               "period": "average over the analysis period",
               "years": "average over the last years"}.get(self.rule, self.rule)
        return (f"{rs.name}, {rs.source}, {rs.currency} · {how}, up to {self.asof.date()} · "
                f"{self.effective:.2%} p.a. effective · {CONVENTION_TEXT[rs.convention]}")


def manual(rate_eff: float) -> RiskFree:
    return RiskFree(effective_to_arithmetic(rate_eff), rate_eff, "manual", None, None,
                    "manual", "effective")


def from_series(key: str, quotes: pd.Series, end, start=None, rule: str = "latest",
                years: float = 1.0, base: str | None = None,
                stale_days: int = 10) -> RiskFree:
    """r_f from the quotes (% p.a.) of RATE_SERIES[key]. Only values on or before
    `end` are used. Raises ValueError if there is no value in the window."""
    rs = RATE_SERIES[key]
    q = quotes.dropna().sort_index()
    end = pd.Timestamp(end)
    q = q[q.index <= end]
    if q.empty:
        raise ValueError(f"No {rs.name} value on or before {end.date()}.")
    eff = pd.Series(to_effective(q.to_numpy(), rs.convention), index=q.index)
    if rule == "latest":
        window = eff.iloc[-1:]
    elif rule == "period":
        window = eff[eff.index >= pd.Timestamp(start)] if start is not None else eff
    elif rule == "years":
        window = eff[eff.index > end - pd.Timedelta(days=365.25 * float(years))]
    else:
        raise ValueError(f"Unknown rule {rule}")
    if window.empty:
        raise ValueError(f"No {rs.name} value in the chosen window.")
    r_eff = float(window.mean())
    notes = []
    if window.index[-1] < end - pd.Timedelta(days=stale_days):
        notes.append(f"The last {rs.name} value ({window.index[-1].date()}) is more than "
                     f"{stale_days} days before the end date ({end.date()}).")
    if base and rs.currency != base:
        notes.append(f"{rs.name} is a {rs.currency} rate while the analysis is in {base}: "
                     f"it is not riskless for a {base} investor.")
    return RiskFree(effective_to_arithmetic(r_eff), r_eff, key, rs.currency,
                    window.index[-1], rule, rs.convention, notes, eff)


def auto_key(base: str | None) -> str | None:
    """Automatic series for the base currency (None if there is none)."""
    return AUTO_BY_CURRENCY.get(base or "")



# --- Causal use of a rate series (backtest, historical Sharpe) --------------------------------
def effective_series(key: str, quotes: pd.Series) -> pd.Series:
    rs = RATE_SERIES[key]
    q = quotes.dropna().sort_index()
    return pd.Series(to_effective(q.to_numpy(), rs.convention), index=q.index)


def daily_cash_returns(index: pd.DatetimeIndex, key: str | None, quotes: pd.Series | None,
                       fallback_eff: float):
    """Cash return of each date of `index`: the annual effective rate KNOWN ON
    THE PREVIOUS DATE (latest quote at most 7 calendar days old on that date),
    compounded over the calendar days in between. Where no quote is known (e.g.
    before the start of €STR, 2019-10-01) the explicit fallback `fallback_eff`
    (the user's manual rate, an assumption, not data) is used and reported.
    Without a series (manual input) the manual rate is used on every date, with
    no note (the choice is already explicit). Returns (series, note or None)."""
    idx = pd.DatetimeIndex(index)
    days = idx.to_series().diff().dt.days.fillna(0).to_numpy()
    if quotes is None or key not in RATE_SERIES or quotes.dropna().empty:
        return pd.Series(daily_rate(np.full(len(idx), float(fallback_eff)), days),
                         index=idx), None
    import fx
    eff = effective_series(key, quotes)
    known = fx.as_of(eff, idx).shift(1)                # rate known on the previous date
    missing = known.isna()
    missing.iloc[0] = False                             # the first date earns nothing
    note = None
    if missing.any():
        gap = idx[missing.to_numpy()]
        name = RATE_SERIES[key].name if key in RATE_SERIES else "no rate series"
        note = (f"Cash return: no {name} quote known for {int(missing.sum())} date(s) "
                f"({gap[0].date()} → {gap[-1].date()}): the manual rate "
                f"{fallback_eff:.2%} (effective) is used there.")
    known = known.fillna(fallback_eff)
    return pd.Series(daily_rate(known.to_numpy(), days), index=idx), note


def rate_at(d, key: str | None, quotes: pd.Series | None, rule: str, years: float,
            window_start, fallback_eff: float):
    """r_f (arithmetic, scale of mu) to use in a signal at the close of date d,
    from quotes dated STRICTLY BEFORE d (the euro short-term rate of day d is
    published the next morning; the same rule is applied to every series).
    Rules: 'latest' = last quote before d; 'period' = average over the
    estimation window [window_start, d) of THIS signal; 'years' = average over
    the last `years` years before d. Without a quote: the manual fallback,
    reported in the second element (None otherwise)."""
    if quotes is not None and key in RATE_SERIES:
        try:
            r = from_series(key, quotes, end=pd.Timestamp(d) - pd.Timedelta(days=1),
                            start=window_start, rule=rule or "latest", years=years or 1.0)
            return r.rate, None
        except ValueError as e:
            return effective_to_arithmetic(fallback_eff), f"{pd.Timestamp(d).date()}: {e}"
    return effective_to_arithmetic(fallback_eff), None
