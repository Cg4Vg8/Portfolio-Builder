"""
Risk-free rate series, their quoting conventions and the choice of r_f.

Series (RATE_SERIES)
  ESTR   euro short-term rate, ECB data portal (overnight, simple, act/360, % p.a.)
  SONIA  sterling overnight index average, Bank of England database, series
         IUDSOIA (overnight, simple, act/365, % p.a.)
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
import urllib.request
from dataclasses import dataclass, field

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
    "SONIA": RateSeries("SONIA", "SONIA — sterling overnight index average", "GBP",
                        "overnight_act365", "Bank of England"),
}
CONVENTION_TEXT = {
    "overnight_act360": "overnight rate, simple interest act/360 → effective (1 + r/360)^365 − 1",
    "overnight_act365": "overnight rate, simple interest act/365 → effective (1 + r/365)^365 − 1",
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
    elif convention == "overnight_act365":
        out = (1.0 + r / 365.0) ** 365 - 1.0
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


# --- data ------------------------------------------------------------------------------
def ecb_download(url: str = ECB_ESTR_URL, timeout: float = 20.0) -> pd.Series:
    """€STR from the ECB data portal (TIME_PERIOD, OBS_VALUE in % p.a.)."""
    req = urllib.request.Request(url, headers={"User-Agent": "portfolio-optimizer"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    df = pd.read_csv(io.StringIO(raw), usecols=["TIME_PERIOD", "OBS_VALUE"])
    s = pd.Series(df["OBS_VALUE"].astype(float).to_numpy(),
                  index=pd.to_datetime(df["TIME_PERIOD"]), name="ESTR").sort_index()
    return s[~s.index.duplicated(keep="last")].dropna()


BOE_SONIA_URL = ("https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp"
                 "?csv.x=yes&Datefrom=01/Jan/1997&Dateto=now&SeriesCodes=IUDSOIA&CSVF=TN"
                 "&UsingCodes=Y&VPD=Y&VFD=N")


def boe_download(url: str = BOE_SONIA_URL, timeout: float = 30.0) -> pd.Series:
    """SONIA from the Bank of England database (DATE, IUDSOIA in % p.a.)."""
    req = urllib.request.Request(url, headers={"User-Agent": "portfolio-optimizer"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    df = pd.read_csv(io.StringIO(raw))
    s = pd.Series(pd.to_numeric(df["IUDSOIA"], errors="coerce").to_numpy(),
                  index=pd.to_datetime(df["DATE"], format="%d %b %Y"), name="SONIA")
    s = s.sort_index()
    return s[~s.index.duplicated(keep="last")].dropna()


OFFICIAL_DOWNLOADS = {"ESTR": "ecb_download", "SONIA": "boe_download"}


def load_estr(force: bool = False):
    """€STR quotes (% p.a.), kept in the cache as the history ESTR (Close =
    quote) and updated like the other histories. Returns (series or None, message)."""
    try:
        df, src = cs.get_data("ESTR", force=force)
    except Exception as e:                                           # noqa: BLE001
        df, src = cs.load_cache("ESTR")[0], f"ECB not reachable ({e})"
    if df is None or df.empty:
        kind, detail = cs.fetch_error("ESTR")
        return None, f"ECB not reachable ({detail or kind})"
    how = {"cache": "from the cache"}.get(src, "ECB data portal, kept in the cache")
    return df["Close"].dropna(), how


# --- choice of r_f -----------------------------------------------------------------------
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


def manual(rate_eff: float) -> RiskFree:
    """A custom annual effective rate. It must be finite and above -100%: the
    conversion to the arithmetic scale, ((1 + r)^(1/252) - 1) x 252, needs
    1 + r > 0."""
    r = float(rate_eff)
    if not np.isfinite(r) or r <= -1.0:
        raise ValueError(f"The custom rate must be a finite number above -100% (got {r:.2%}).")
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
    eff = pd.Series(to_effective(q.to_numpy(float), rs.convention), index=q.index)
    eff = eff[np.isfinite(eff.to_numpy(float)) & (eff.to_numpy(float) > -1.0)]
    if eff.empty:                  # only valid observations count (finite, above -100%)
        raise ValueError(f"No valid {rs.name} value on or before {end.date()}.")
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
                    window.index[-1], rule, rs.convention, notes)
