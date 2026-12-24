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
from functools import lru_cache

import numpy as np
import pandas as pd
from dateutil.relativedelta import MO
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    EasterMonday,
    GoodFriday,
    Holiday,
    next_monday,
    next_monday_or_tuesday,
)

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
class _TargetCalendar(AbstractHolidayCalendar):
    rules = [
        Holiday("New Year's Day", month=1, day=1),
        GoodFriday,
        EasterMonday,
        Holiday("Labour Day", month=5, day=1),
        Holiday("Christmas Day", month=12, day=25),
        Holiday("Boxing Day", month=12, day=26),
    ]


class _LondonCalendar(AbstractHolidayCalendar):
    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=next_monday),
        GoodFriday,
        EasterMonday,
        Holiday("Early May bank holiday", month=5, day=1, offset=pd.DateOffset(weekday=MO(1))),
        Holiday("Spring bank holiday", month=5, day=31, offset=pd.DateOffset(weekday=MO(-1))),
        Holiday("Summer bank holiday", month=8, day=31, offset=pd.DateOffset(weekday=MO(-1))),
        Holiday("Christmas Day", month=12, day=25, observance=next_monday),
        Holiday("Boxing Day", month=12, day=26, observance=next_monday_or_tuesday),
    ]


@lru_cache(maxsize=32)
def publication_holidays(key: str, first_year: int, last_year: int) -> np.ndarray:
    """Weekdays without a publication of the provider (TARGET for €STR, London
    for SONIA) from `first_year` to the first days after `last_year`."""
    calendar = _TargetCalendar() if key == "ESTR" else _LondonCalendar()
    holidays = calendar.holidays(f"{first_year}-01-01", f"{last_year + 1}-01-10")
    if key == "SONIA":
        replaced = pd.to_datetime(["2002-05-27", "2012-05-28", "2020-05-04", "2022-05-30"])
        extra = pd.to_datetime([
            "1999-12-31", "2002-06-03", "2002-06-04", "2011-04-29",
            "2012-06-04", "2012-06-05", "2020-05-08", "2022-06-02",
            "2022-06-03", "2022-09-19", "2023-05-08",
        ])
        holidays = holidays.difference(replaced).union(extra)
    return holidays.to_numpy(dtype="datetime64[D]")


def publication_dates(key: str, observation_dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Daily availability of cached quotes on the calendar of their provider.

    €STR is released on the next TARGET day. The free SONIA database used by
    this app carries reformed SONIA one London business day after first
    publication, two after observation. Before the reform, the same-day
    18:00 release followed the European close, so use the next London day.
    The Yahoo Treasury-bill quote is dated by its market session.
    """
    dates = pd.DatetimeIndex(observation_dates)
    if not len(dates) or key not in {"ESTR", "SONIA"}:
        return dates
    values = dates.to_numpy(dtype="datetime64[D]")
    if key == "ESTR":
        lag = 1
    else:
        lag = np.where(values < np.datetime64("2018-04-23"), 1, 2)
    holidays = publication_holidays(key, int(dates.year.min()), int(dates.year.max()))
    available = np.busday_offset(values, lag, roll="backward", holidays=holidays)
    return pd.DatetimeIndex(available, name=dates.name)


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
                stale_days: int = 10, *, published: bool = False) -> RiskFree:
    """r_f from cached quotes (% p.a.). With published=True, filter by the
    provider's availability date. The result retains the observation date."""
    rs = RATE_SERIES[key]
    q = quotes.dropna().sort_index()
    end = pd.Timestamp(end)
    available = publication_dates(key, q.index) if published else q.index
    q = q[available <= end]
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
