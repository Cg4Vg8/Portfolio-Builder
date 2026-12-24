"""
Long-only Markowitz frontier: data preparation and calculation (no Streamlit).

Question answered: given these titles, which fully invested long-only
portfolio has the lowest estimated risk, and how much more risk must be
accepted for a higher estimated return?

1. Returns (prepare_returns / build_panel)
   Adjusted Close prices from the local cache, converted into the analysis
   currency with fx.convert_prices (rate as of each date, past values only,
   at most 7 days old), aligned on the dates on which EVERY title has a
   price, then simple returns between consecutive common dates:
       r[i,t] = P[i,t] / P[i,t-1] - 1
   Nothing is filled or replaced: a title without Adjusted Close, without a
   usable exchange rate or without prices in the period stops the
   calculation with the title and the problem (DataError).

2. Estimates (estimate), annualised once, decimals:
       mu    = 252 x arithmetic mean of the daily returns of each title
       Sigma = 252 x sample covariance of the daily returns (denominator T-1)
   Portfolio:  mu_p = w'mu,  sigma_p^2 = w'Sigma w,  sigma_p = sqrt(w'Sigma w).

3. Frontier (compute_frontier), constraints  sum w = 1,  w >= 0:
     * global minimum variance (GMV):  min w'Sigma w;
     * for each target m of a grid from mu_GMV to max(mu):
           min w'Sigma w  s.t.  w'mu = m;
     * the last point: minimum variance among the titles whose estimated
       return equals max(mu) (several titles may share it).
   Each point is solved with SciPy SLSQP, then polished on its support by
   solving the KKT system exactly (active set), and VERIFIED: finite weights,
   |sum w - 1| <= SUM_TOL, w_i >= -NEG_TOL, |w'mu - m| <= TARGET_TOL. The KKT
   conditions (non-negative multipliers of the excluded titles) certify the
   global optimum of this convex problem; when they cannot be established
   (singular Sigma on the titles held, e.g. identical series) the weights are
   flagged as possibly not unique. Sigma is never modified. Return and
   volatility are recomputed from the returned weights.

4. Risk-free rate and the optimal portfolio (max_sharpe, risk_free)
   r_f: the latest value of the rate series of the analysis currency in the
   cache (EUR: euro short-term rate, USD: ^IRX) on or before the end date, or a
   manual rate; quotes are converted to an annual effective rate and then to the
   scale of mu (arithmetic, x252): r_f = ((1 + r_eff)^(1/252) - 1) x 252.
   The optimal portfolio maximises the Sharpe ratio (w'mu - r_f) / sqrt(w'Sigma w)
   under sum w = 1, w >= 0 (tangency portfolio). It is solved exactly through
   the convex problem  min y'Sigma y  s.t. (mu - r_f 1)'y = 1, y >= 0,
   w = y / sum(y)  (same SLSQP + KKT polish and checks); it exists only when some
   title has an estimated return above r_f. The capital market line
   mu = r_f + SR* sigma joins r_f to it.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from data import workspace as ws
from engine import fx, rates

PPY = 252                 # trading days per year (annualisation, applied once)
MIN_RETURNS = 20          # fewer common daily returns: the calculation is refused
N_POINTS = 51             # frontier grid, both ends included
SUM_TOL = 1e-9            # |sum w - 1|
NEG_TOL = 1e-12           # w_i >= -NEG_TOL (tiny negatives are then set to 0)
TARGET_TOL = 1e-9         # |w'mu - m|, annual return as a decimal
KKT_TOL = 1e-10           # multipliers of the excluded titles >= -KKT_TOL x scale
RET_TOL = 1e-10           # returns closer than this are treated as equal
COND_MAX = 1e12           # KKT matrix condition number above which it is singular
COVER_TOL_DAYS = 31       # a history covers the period within this tolerance


class DataError(ValueError):
    """The selected data cannot be used: {title: problem} in .problems."""

    def __init__(self, message: str, problems: dict | None = None):
        self.problems = dict(problems or {})
        self.message = message                      # without the list of problems
        if self.problems:
            message += " " + "; ".join(f"{t}: {p}" for t, p in self.problems.items()) + "."
        super().__init__(message)


class FrontierError(RuntimeError):
    """The minimum-variance portfolio could not be computed."""


# --- 1. returns -----------------------------------------------------------------------------
@dataclass
class Panel:
    prices: pd.DataFrame           # analysis currency, common dates only, columns = titles
    R: pd.DataFrame                # T x n simple returns between consecutive common dates
    base: str
    requested: tuple               # (start, end) asked for
    fx: pd.DataFrame               # per title: Currency, FX rate (symbol or "")
    notes: list = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)     # see alignment_diagnostics

    @property
    def titles(self) -> list:
        return list(self.R.columns)

    @property
    def T(self) -> int:
        return len(self.R)


def is_title(ticker: str) -> bool:
    """A risky title: not an exchange rate and not an index (indices are not investable)."""
    from data import cache_store as cs
    return cs.asset_info(ticker)["type"] not in ("Index", "Currency", "Risk-free")


def cache_rate(symbol: str):
    """FX Close from the local cache (None if not cached). Nothing is downloaded."""
    from data import cache_store as cs
    c = cs.load_column(symbol, "Close")
    return None if c is None or c.empty else c


def load_adjusted(tickers: list, adj_only: bool = True):
    """(Adjusted Close on the union of dates, {title: currency}, {title: problem})
    from the local cache. With adj_only=False (the user's choice "Use Adjusted
    Close only" switched off) a title without Adjusted Close uses its Close
    (price only: dividends not included); those titles are listed in
    prices.attrs["close_used"]. Adjusted Close is always preferred."""
    from data import cache_store as cs
    with cs.composite_read():         # one snapshot, one lock for all the titles
        return _load_adjusted(tickers, adj_only)


def _load_adjusted(tickers: list, adj_only: bool):
    from data import cache_store as cs
    cols, ccys, problems, close_used = {}, {}, {}, []
    for t in tickers:                 # only the Adj Close column is read from each file
        adj = cs.load_column(t, "Adj Close")
        if (adj is None or not adj.notna().any()) and not adj_only:
            adj = cs.load_column(t, "Close")
            if adj is not None and adj.notna().any():
                close_used.append(t)
        if adj is None or not adj.notna().any():
            dates = cs.load_dates(t)
            problems[t] = ("no history in the cache" if dates is None or not len(dates) else
                           "no Adjusted Close in the cache (download it with 'Also download "
                           "Adj Close & Dividends', or switch off 'Use Adjusted Close only')")
            continue
        cols[t] = adj
        ccys[t] = cs.ticker_currency(t)
    if cols:                          # one union of the dates, then aligned columns
        union = pd.DatetimeIndex(np.unique(np.concatenate(
            [s.index.values for s in cols.values()])), name=next(iter(cols.values())).index.name)
        prices = pd.DataFrame({t: s[~s.index.duplicated()].reindex(union)
                               for t, s in cols.items()}, index=union)
    else:
        prices = pd.DataFrame()
    prices.attrs["close_used"] = close_used
    return prices, ccys, problems


def prepare_returns(prices: pd.DataFrame, currencies: dict, base: str, load_rate,
                    start=None, end=None, min_returns: int = MIN_RETURNS) -> Panel:
    """Common-date return panel in `base` (see the module docstring).
    prices: Adjusted Close, columns = titles (NaN where a title has no price)."""
    start = pd.Timestamp(start) if start is not None else None
    end = pd.Timestamp(end) if end is not None else None
    p = prices.sort_index()
    if start is not None:
        p = p[p.index >= start]
    if end is not None:
        p = p[p.index <= end]
    problems = {}
    for t in p.columns:
        s = p[t].dropna()
        if s.empty:
            problems[t] = "no Adjusted Close price in the chosen period"
        elif not np.isfinite(s.to_numpy(float)).all() or (s <= 0).any():
            problems[t] = "non-positive or non-finite prices in the period"
        elif len(s) > 1 and (jump := np.abs(np.diff(np.log(s.to_numpy(float))))).max() \
                >= np.log(UNIT_JUMP):
            d = s.index[int(jump.argmax()) + 1].date()
            problems[t] = (f"the price changes by a factor of {np.exp(jump.max()):.0f} on "
                           f"{d}: probably a unit error in the source (e.g. pence GBp vs "
                           "pounds GBP); choose a start date after it")
        elif fx.major_currency(currencies.get(t))[0] is None:
            problems[t] = "currency unknown (set it in the Cache tab)"
    if problems:
        raise DataError("The data cannot be used:", problems)

    conv, info = fx.convert_prices(p, currencies, base, load_rate)
    for t, status in fx.unconverted(info).items():
        ccy = info.loc[t, "Currency"]
        problems[t] = (f"prices in {ccy}, no {ccy}→{base} exchange rate in the cache "
                       f"(download {fx.fx_symbol(ccy, base)} in the Download tab)")
    for t in conv.columns:
        if t not in problems and conv[t].dropna().empty:
            problems[t] = (f"the exchange rate {info.loc[t, 'FX rate']} has no value "
                           "within 7 days of its prices in the period")
    if problems:
        raise DataError("The data cannot be used:", problems)

    own = {t: (p[t].first_valid_index(), p[t].last_valid_index()) for t in p.columns}
    span = {t: (conv[t].first_valid_index(), conv[t].last_valid_index()) for t in conv.columns}

    def why(t, at_start):
        d = span[t][0] if at_start else span[t][1]
        o = own[t][0] if at_start else own[t][1]
        sym = info.loc[t, "FX rate"]
        if sym and d != o:
            return f"{t} (exchange rate {sym} {'from' if at_start else 'until'} {d.date()})"
        return f"{t} ({'first' if at_start else 'last'} price {d.date()})"

    common = conv.dropna(how="any")
    if len(common) - 1 < min_returns:
        late = max(span.values(), key=lambda fl: fl[0])[0]
        early = min(span.values(), key=lambda fl: fl[1])[1]
        lim = [why(t, True) for t, (f, _) in span.items() if f == late] + \
              [why(t, False) for t, (_, l) in span.items() if l == early]
        raise DataError(f"Only {max(len(common) - 1, 0)} daily returns are common to all "
                        f"assets in the period (at least {min_returns} are needed). Limited by: "
                        + ", ".join(dict.fromkeys(lim)) + ".")
    notes = []
    s0, s1 = common.index[0], common.index[-1]
    first_any = min(f for f, _ in span.values())
    last_any = max(l for _, l in span.values())
    if s0 > first_any + pd.Timedelta(days=7):
        notes.append(f"The common sample starts on {s0.date()}, limited by "
                     + ", ".join(why(t, True) for t, (f, _) in span.items() if f == s0) + ".")
    if s1 < last_any - pd.Timedelta(days=7):
        notes.append(f"The common sample ends on {s1.date()}, limited by "
                     + ", ".join(why(t, False) for t, (_, l) in span.items() if l == s1) + ".")
    inside = conv.loc[s0:s1]
    gaps = inside[inside.isna().any(axis=1)]
    if len(gaps):
        per = gaps.isna().sum()
        notes.append(f"{len(gaps)} date(s) between {s0.date()} and {s1.date()} lack a price for "
                     "at least one asset (" + ", ".join(f"{t}: {int(n)}" for t, n in per[per > 0]
                                                       .sort_values(ascending=False).items())
                     + "), e.g. different market holidays: they are left out for every asset, "
                     "never filled, so the return across such a gap spans more than one day.")
    # linear returns between consecutive common dates; missing prices are never filled
    R = common.sort_index().pct_change(fill_method=None).dropna(how="any")
    fx_tab = info[["Currency", "FX rate"]].copy()
    diag = alignment_diagnostics(common.sort_index(), conv.loc[s0:s1])
    notes += diag.pop("warnings")
    return Panel(prices=common, R=R, base=base, requested=(start, end), fx=fx_tab, notes=notes,
                 diagnostics=diag)


PERIODS_PER_YEAR = 252        # the annualisation of the estimates (unchanged)


def alignment_diagnostics(common: pd.DataFrame, own: pd.DataFrame) -> dict:
    """How regular the common-date sample is. Each return spans the interval
    between two consecutive common dates; the estimates are annualised x252,
    which assumes one return per trading day. Intervals are counted in
    business days (Monday-Friday, numpy.busday_count): 1 = consecutive
    sessions; k > 1 = a multi-session interval (k - 1 weekdays without a
    common price: holidays of one market, missing data).
      aligned_dates, returns, years, per_year (returns per year),
      intervals {1: n, 2: n, "3+": n}, missing_sessions, longest_interval,
      median_interval, frequency ("daily" / "irregular" / "weekly or longer"),
      coverage_lost {title: share of its own prices in the window left out by
      the alignment}, warnings (texts, empty when regular)."""
    idx = common.index
    d = idx.values.astype("datetime64[D]")
    gaps = np.busday_count(d[:-1], d[1:]) if len(d) > 1 else np.array([], dtype=int)
    gaps = np.maximum(gaps, 1)                  # a weekend-dated price counts as 1
    n = len(gaps)
    years = max((idx[-1] - idx[0]).days / 365.25, 1e-9) if len(idx) > 1 else float("nan")
    per_year = n / years if n else float("nan")
    med = float(np.median(gaps)) if n else float("nan")
    multi = int((gaps > 1).sum())
    lost = {}
    for t in own.columns:
        have = int(own[t].notna().sum())
        if have:
            lost[t] = 1.0 - len(idx) / have if have > len(idx) else 0.0
    freq = ("daily" if med == 1 and multi <= 0.05 * max(n, 1)
            else "weekly or longer" if med >= 5 else "irregular")
    warnings = []
    if n and not 0.85 * PERIODS_PER_YEAR <= per_year <= 1.1 * PERIODS_PER_YEAR:
        warnings.append(
            f"About {per_year:.0f} returns per year in the common sample, not ~"
            f"{PERIODS_PER_YEAR}: the annualisation (×{PERIODS_PER_YEAR}) assumes one return "
            "per trading day, so the annual return and volatility are distorted (returns over "
            "longer intervals are treated as daily). Check the assets with the most missing "
            "dates, or choose assets from markets with similar calendars.")
    if n and multi > 0.05 * n:
        warnings.append(
            f"{multi} of {n} returns ({multi / n:.0%}) span more than one session "
            f"(longest {int(gaps.max())} business days): the sample is irregular.")
    worst = max(lost.items(), key=lambda kv: kv[1], default=(None, 0.0))
    if worst[1] > 0.10:
        warnings.append(f"The alignment leaves out {worst[1]:.0%} of the prices of {worst[0]} "
                        "in the common period (dates on which another asset has no price).")
    return {"aligned_dates": len(idx), "returns": n, "years": years, "per_year": per_year,
            "intervals": {"1": int((gaps == 1).sum()), "2": int((gaps == 2).sum()),
                          "3+": int((gaps >= 3).sum())},
            "missing_sessions": int((gaps - 1).sum()), "longest_interval": int(gaps.max())
            if n else 0, "median_interval": med, "frequency": freq, "coverage_lost": lost,
            "warnings": warnings}


CLOSE_NOTE = "Close used instead of Adjusted Close (price only, dividends not included)"


@ws.consistent_read
def build_panel(tickers: list, start, end, base: str, adj_only: bool = True) -> Panel:
    """Return panel of `tickers` from the local cache (no download); see
    load_adjusted for `adj_only`."""
    from data import cache_store as cs
    with cs.snapshot():
        prices, ccys, problems = load_adjusted(tickers, adj_only)
    if problems:
        raise DataError("The data cannot be used:", problems)
    close_used = list(prices.attrs.get("close_used", []))
    panel = prepare_returns(prices[list(tickers)], ccys, base, cache_rate, start, end)
    panel.diagnostics["close_used"] = close_used
    if close_used:
        panel.notes.append(f"{CLOSE_NOTE}: {', '.join(close_used)}.")
    return panel


FX_MIN_COVER = 0.95      # share of a title's dates with an exchange rate


@ws.consistent_read
def universe_status(tickers: list, start, end, base: str, adj_only: bool = True) -> pd.DataFrame:
    """Eligibility of the selected titles for an analysis on [start, end] in
    `base` — one rule set for Markowitz and Black–Litterman — from metadata,
    the dates and the exchange rates only (no prices read): Status
    "Eligible" or "Excluded" and the reason (incompatible analysis period,
    insufficient historical data, no Adjusted Close (Close is never used
    instead), currency unknown, missing FX conversion or an exchange rate that
    does not cover the title's dates in the period);
    eligible titles that start after the start date get a note (they shorten
    the common sample). Invalid prices are found when the frontier is
    calculated. Nothing is excluded for its returns or Sharpe ratio."""
    from data import cache_store as cs
    with cs.snapshot():
        return _universe_status(cs, tickers, start, end, base, adj_only)


def _day(text):
    """A metadata date ('YYYY-MM-DD') as a Timestamp, NaT when missing (no
    format guessing: much faster than pd.to_datetime on one string)."""
    try:
        return pd.Timestamp(text) if text else pd.NaT
    except (TypeError, ValueError):
        return pd.NaT


def _universe_status(cs, tickers, start, end, base, adj_only) -> pd.DataFrame:
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    tol = pd.Timedelta(days=COVER_TOL_DAYS)
    # pass 1: metadata and the dates in the period, read from the price column
    # the panel will use (Adj Close, else Close when allowed), so Calculate
    # finds it already read
    info = {}
    for t in tickers:
        meta = cs._read_meta_ro(t)
        first, last = _day(meta.get("from")), _day(meta.get("to"))
        ccy = fx.major_currency(cs.ticker_currency(t))[0]
        days = None
        if not (pd.isna(first) or first > end or last < start):
            has_adj = "Adj Close" in (meta.get("columns") or ["Adj Close"])
            col = cs.load_column(t, "Adj Close" if has_adj or adj_only else "Close")
            idx = col.index if col is not None else cs.load_dates(t)
            days = (pd.DatetimeIndex([]) if idx is None
                    else idx[(idx >= start) & (idx <= end)])
        info[t] = (meta, first, last, ccy, days)
    # one exchange rate per currency, on the union of its titles' dates (the
    # rate of a date does not depend on the other dates)
    rates = {}
    for c in {i[3] for i in info.values() if i[3] not in (None, base) and i[4] is not None}:
        parts = [i[4] for i in info.values() if i[3] == c and i[4] is not None]
        union = parts[0].append(parts[1:]).unique().sort_values() if parts else None
        rates[c] = fx.resolve_rate(c, base, cache_rate, dates=union)[0]
    rows = []
    for t in tickers:
        meta, first, last, ccy, days = info[t]
        status, why = "Eligible", ""
        if days is None:
            status, why = "Excluded", "Incompatible analysis period (no data in it)"
        else:
            n = len(days)
            fx_cover = None
            if n > MIN_RETURNS and ccy is not None and ccy != base:
                rate = rates.get(ccy)
                fx_cover = None if rate is None else float(rate.reindex(days).notna().mean())
            if n <= MIN_RETURNS:
                status, why = "Excluded", f"Insufficient historical data ({n} prices in the period)"
            elif adj_only and "Adj Close" not in (meta.get("columns") or ["Adj Close"]):
                status, why = "Excluded", (
                    "No Adjusted Close (" + ("not in the imported file: import it again with "
                                             "that column" if meta.get("imported") else
                                             "fetch it in the Cache tab")
                    + ", or switch off 'Use Adjusted Close only')")
            elif ccy is None:
                status, why = "Excluded", "Currency unknown (set it in the Cache tab)"
            elif ccy != base and fx_cover is None:
                status, why = "Excluded", (f"Missing FX conversion {ccy}→{base} (download "
                                           f"{fx.fx_symbol(ccy, base)} in the Catalog)")
            elif ccy != base and fx_cover < FX_MIN_COVER:
                status, why = "Excluded", (f"The {ccy}→{base} rate covers only "
                                           f"{fx_cover:.0%} of the asset's dates in the period "
                                           f"(update {fx.fx_symbol(ccy, base)})")
            elif first > start + tol:
                why = f"starts {first.date()}: shortens the common sample"
            elif last < end - tol:
                why = f"ends {last.date()}: shortens the common sample"
        if (status == "Eligible" and not why and not adj_only
                and "Adj Close" not in (meta.get("columns") or ["Adj Close"])):
            why = "uses Close: price only, dividends not included"
        rows.append({"Ticker": t, "Status": status, "Reason": why,
                     "From": None if pd.isna(first) else str(first.date()),
                     "To": None if pd.isna(last) else str(last.date())})
    return pd.DataFrame(rows, columns=["Ticker", "Status", "Reason", "From", "To"])


# --- 2. estimates -------------------------------------------------------------------------------
def estimate(R: pd.DataFrame):
    """(mu, Sigma), annualised x252, decimals: historical mean and sample
    covariance (T - 1) of the daily returns. Same title order as R."""
    mu = R.mean() * PPY                              # arithmetic mean x 252
    Y = R - R.mean()
    return mu, (Y.T @ Y) / (len(R) - 1) * PPY        # sample covariance (T - 1) x 252


# --- 2b. covariance frequency (non-synchronous closing times) -------------------------------------
# Markets close at different times (New York 16:00 = 22:00 CET, Europe 17:30
# CET, Asia hours earlier): a daily close-to-close return of a US title and
# one of a European title cover different 24-hour windows, so their daily
# covariance is biased towards zero (news after the European close shows up
# in the European return the NEXT day). Over a week the windows overlap almost
# entirely: weekly returns remove most of the bias (e.g. AAPL vs an S&P 500
# ETF listed in Frankfurt: daily correlation 0.32, weekly 0.59).
REGION_OF_SUFFIX = {
    **dict.fromkeys(("", "TO", "V", "NE", "MX", "SA"), "Americas"),
    **dict.fromkeys(("DE", "F", "BE", "DU", "HM", "MU", "SG", "MI", "PA", "AS", "BR", "MC", "LS",
                     "SW", "VI", "L", "IL", "IR", "HE", "ST", "CO", "OL", "WA", "PR", "AT"),
                    "Europe"),
    **dict.fromkeys(("T", "HK", "AX", "NZ", "SS", "SZ", "KS", "KQ", "TW", "TWO", "SI", "BO",
                     "NS", "JK", "BK", "KL"), "Asia-Pacific"),
}
WEEKLY_PPY = 52
MIN_WEEKLY_AUTO = 52          # Automatic uses weekly returns only with at least a year of them


def closing_region(ticker: str) -> str:
    """Closing-time group of a title from its Yahoo exchange suffix (no
    suffix: a US listing). Unknown suffixes form a group of their own."""
    t = str(ticker)
    suffix = t.rsplit(".", 1)[1].upper() if "." in t and not t.startswith("^") else ""
    return REGION_OF_SUFFIX.get(suffix, f".{suffix}")


def last_full_day(now=None) -> pd.Timestamp:
    """The latest calendar day that is over on every exchange: the UTC day
    before `now` (New York, the last market to close, ends by 21:00 UTC)."""
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    return now.tz_localize(None).normalize() - pd.Timedelta(days=1)


def complete_period_prices(prices: pd.Series | pd.DataFrame, rule: str, end=None):
    """Last available price in each period that has ended by the cutoff `end`
    (default: the last price). The period in progress is left out: with today,
    a Friday, as the end date, Thursday's price does not complete the week. Its
    last day counts once it has a price (only closed sessions are stored) or is
    over (then it was a holiday)."""
    p = prices.sort_index()
    if p.empty:
        return p
    cutoff = p.index[-1].normalize()
    if end is not None:
        cutoff = min(pd.Timestamp(end).normalize(), max(cutoff, last_full_day()))
    ends = p.index.to_period(rule).asi8              # the dates are sorted: so are the periods
    last = pd.Period(cutoff, rule)
    done = last.ordinal if last.end_time.normalize() <= cutoff else last.ordinal - 1
    return p.iloc[np.flatnonzero((np.diff(ends, append=ends[-1] + 1) != 0) & (ends <= done))]


def period_returns(prices: pd.DataFrame, rule: str = "W-FRI", *, end=None) -> pd.DataFrame:
    """Returns between prices of consecutive complete calendar periods."""
    last = complete_period_prices(prices, rule, end)
    if last.empty:
        return last
    k = last.index.to_period(rule).asi8
    R = last.pct_change(fill_method=None)
    keep = np.r_[False, np.diff(k) == 1]
    return R[keep].dropna(how="any")


@dataclass
class Estimates:
    mu: pd.Series                 # daily arithmetic mean x 252 (always daily: means are not
                                  # biased by asynchronous closes, and r_f uses that scale)
    sigma: pd.DataFrame           # annualised covariance
    frequency: str                # "Daily" or "Weekly" (the returns behind sigma)
    observations: int             # returns behind sigma
    method: str                   # covariance estimator
    intensity: float | None = None
    regions: dict = field(default_factory=dict)      # region -> titles
    notes: list = field(default_factory=list)
    reason: str = ""              # why this frequency
    index_map: dict = field(default_factory=dict)    # index model: title -> index
    betas: dict = field(default_factory=dict)        # index model: title -> beta


MIN_INDEX_COVER = 0.9     # share of the panel dates on which every index has a price


def index_prices(panel: Panel, indices: list, adj_only: bool = True) -> pd.DataFrame:
    """Adjusted prices of the index-model indices in the panel currency, on
    the panel dates (NaN where an index has no price). An index that is also a
    title is taken from the panel. Nothing is downloaded."""
    from data import cache_store as cs
    from engine import fx
    own = [b for b in indices if b in panel.prices.columns]
    need = [b for b in indices if b not in own]
    out = panel.prices[own].copy()
    if need:
        with cs.snapshot():
            p, ccys, problems = load_adjusted(need, adj_only)
        if problems:
            raise DataError("Index history unavailable (add the index to the cache from the "
                            "Catalog tab):", problems)
        conv, info = fx.convert_prices(p, ccys, panel.base, cache_rate)
        bad = fx.unconverted(info)
        if bad:
            raise DataError("Index prices cannot be converted:", bad)
        out = out.join(conv[need].reindex(panel.prices.index))
    return out[list(indices)]


def cov_frequency(titles, choice: str = "Automatic", weekly_obs: int | None = None):
    """("Daily" | "Weekly", reason) for the covariance of these titles."""
    regions = {}
    for t in titles:
        regions.setdefault(closing_region(t), []).append(t)
    if choice in ("Daily", "Weekly"):
        return choice, regions, f"{choice.lower()} returns (chosen)"
    if len(regions) <= 1:
        return "Daily", regions, "daily returns: all assets close at the same time"
    where = "; ".join(f"{r}: {', '.join(ts[:4])}{'…' if len(ts) > 4 else ''}"
                      for r, ts in regions.items())
    if weekly_obs is not None and weekly_obs < MIN_WEEKLY_AUTO:
        return "Daily", regions, (f"daily returns although the assets close at different "
                                  f"times ({where}): only {weekly_obs} weekly returns in the "
                                  "sample (fewer than a year), so the daily cross-market "
                                  "covariances are biased towards zero — choose a longer period")
    return "Weekly", regions, (f"weekly returns: the assets close at different times ({where}), "
                               "so daily cross-market covariances would be biased towards zero")


def estimate_panel(panel: Panel, frequency: str = "Automatic", method: str | None = None,
                   index_map: dict | None = None, adj_only: bool = True) -> Estimates:
    """μ (daily mean x 252) and Σ (sample, Ledoit–Wolf or index model, from
    daily returns x 252 or weekly returns x 52) of a return panel.
    `frequency`: Automatic (weekly when the titles close at different times,
    see cov_frequency), Daily or Weekly. Σ from weekly returns is annualised
    x52 (sample covariance, T - 1). Index model: `index_map` {title: index};
    titles and indices use the same dates (those of the panel on which every
    index has a price), so the betas pair synchronous returns."""
    from engine.covariance import ESTIMATORS, INDEX_MODELS, SAMPLE, index_model
    method = method or SAMPLE
    if method != SAMPLE and method not in ESTIMATORS and method not in INDEX_MODELS:
        raise ValueError("Unknown covariance estimator.")
    mu = panel.R.mean() * PPY
    prices, indices, notes = panel.prices, [], []
    if method in INDEX_MODELS:
        if not index_map or set(index_map) != set(panel.titles):
            raise ValueError("The index model needs one index per asset.")
        indices = list(dict.fromkeys(index_map[t] for t in panel.titles))
        idx = index_prices(panel, indices, adj_only)
        joint = pd.concat([panel.prices, idx.drop(columns=[b for b in indices
                                                           if b in panel.prices.columns])],
                          axis=1).dropna()
        if len(joint) < MIN_INDEX_COVER * len(panel.prices):
            short = [b for b in indices if idx[b].notna().mean() < MIN_INDEX_COVER]
            raise DataError("The index model needs index prices on the dates of the assets:",
                            {b: f"prices on {idx[b].notna().mean():.0%} of the sample dates"
                             for b in short or indices})
        prices = joint
    W = period_returns(prices, end=panel.requested[1]) if frequency != "Daily" else None
    freq, regions, why = cov_frequency(panel.titles + [b for b in indices
                                                       if b not in panel.titles],
                                       frequency, None if W is None else len(W))
    if freq == "Weekly":
        R, ppy = W, WEEKLY_PPY
        if len(R) < MIN_RETURNS:
            raise DataError(f"Only {len(R)} weekly returns are common to all assets in the "
                            f"period (at least {MIN_RETURNS} are needed for a weekly covariance): "
                            "choose a longer period or daily returns.")
        if len(R) <= 2 * len(panel.titles) and method == SAMPLE:
            notes.append(f"Σ is estimated from {len(R)} weekly returns for {len(panel.titles)} "
                         "assets: few observations per asset, so the sample covariance is "
                         "noisy (singular below one per asset) — Ledoit–Wolf or an index "
                         "model is advisable.")
    else:
        R, ppy = (panel.R if method not in INDEX_MODELS
                  else prices.pct_change(fill_method=None).iloc[1:]), PPY
        if len(R) < MIN_RETURNS:
            raise DataError(f"Only {len(R)} daily returns of the assets and their indices are "
                            "common to the period: choose a longer period.")
    betas = {}
    if method == SAMPLE:
        Y = R[panel.titles] - R[panel.titles].mean()
        sigma, intensity = (Y.T @ Y) / (len(R) - 1) * ppy, None
    elif method in INDEX_MODELS:
        sigma, b = index_model(R[panel.titles], R[indices], index_map, ppy)
        intensity, betas = None, {t: float(v) for t, v in b.items()}
    else:
        sigma, intensity = ESTIMATORS[method](R[panel.titles], ppy)
    sigma = sigma.loc[panel.titles, panel.titles]
    if freq == "Daily" and len(regions) > 1 and frequency == "Daily":
        notes.append("The assets close at different times (" + ", ".join(regions)
                     + "): daily cross-market covariances are biased towards zero "
                       "(non-synchronous closes); weekly returns avoid most of it.")
    if frequency == "Automatic" and freq == "Daily" and len(regions) > 1:
        notes.append("Covariance from " + why + ".")
    return Estimates(mu, sigma, freq, len(R), method, intensity, regions, notes, why,
                     dict(index_map or {}) if method in INDEX_MODELS else {}, betas)


NEAR_RISKLESS_VOL = 0.01      # estimated annual volatility below 1%: almost riskless


def near_riskless(mu: pd.Series, sigma: pd.DataFrame) -> list:
    """Titles with an estimated annual volatility below NEAR_RISKLESS_VOL (e.g. a
    money-market ETF): they make the low end of the frontier almost a straight
    line. [(title, estimated return, volatility)]."""
    vol = np.sqrt(np.maximum(np.diag(sigma.to_numpy(float)), 0.0))
    return [(t, float(mu[t]), float(v)) for t, v in zip(sigma.index, vol)
            if v < NEAR_RISKLESS_VOL]


def structure_notes(sigma: pd.DataFrame) -> list:
    """Facts about Sigma that make weights non-unique (Sigma is not modified)."""
    S = sigma.to_numpy(float)
    names = list(sigma.index)
    v = np.diag(S)
    notes = []
    zero = [names[i] for i in range(len(v)) if v[i] <= 1e-14]
    if zero:
        notes.append("Zero estimated variance (constant price in the sample): "
                     + ", ".join(zero) + ".")
    sd = np.sqrt(np.where(v > 1e-14, v, np.nan))
    corr = S / np.outer(sd, sd)
    pairs = [(names[i], names[j], corr[i, j]) for i in range(len(v)) for j in range(i + 1, len(v))
             if np.isfinite(corr[i, j]) and abs(corr[i, j]) >= 1 - 1e-10]
    if pairs:
        notes.append("Perfectly correlated assets (identical or proportional returns): "
                     + ", ".join(f"{a} / {b} (ρ = {r:+.6f})" for a, b, r in pairs)
                     + ". Portfolios that only move weight between such assets can have the same "
                       "variance, so the weights shown may be one of several solutions.")
    ev = np.linalg.eigvalsh((S + S.T) / 2)
    if ev.min() <= 1e-12 * max(ev.max(), 1e-300):
        rank = int((ev > 1e-12 * max(ev.max(), 1e-300)).sum())
        notes.append(f"The covariance matrix Σ is singular (rank {rank} of {len(v)}): some "
                     "combination of assets has zero estimated variance. Σ is used as estimated, "
                     "not modified; minimum-variance weights may not be unique.")
    return notes


# --- 3. frontier --------------------------------------------------------------------------------
@dataclass
class Point:
    target: float                      # m (for the GMV: its own estimated return)
    weights: pd.Series | None          # full precision, sum 1, >= 0
    ret: float                         # w'mu, recomputed from the weights
    vol: float                         # sqrt(w'Sigma w), recomputed from the weights
    ok: bool
    message: str = ""
    certified: bool = False            # KKT conditions verified: global optimum
    unique: bool | None = None         # False: other weights give the same variance
    checks: dict = field(default_factory=dict)
    method: str = ""

    def sharpe(self, rf: float) -> float:
        """(mu_p - r_f) / sigma_p (nan when the volatility is zero)."""
        return (self.ret - rf) / self.vol if self.vol > 1e-12 else float("nan")


@dataclass
class Frontier:
    mu: pd.Series
    sigma: pd.DataFrame
    points: list                       # GMV first, then increasing targets
    notes: list = field(default_factory=list)
    single_note: str | None = None     # why the frontier has a single point
    rf: float | None = None            # risk-free rate, scale of mu
    tangency: Point | None = None      # max-Sharpe portfolio (also among the points)
    tangency_note: str | None = None   # why there is none
    limits: object = None              # constraints.Limits (None: long-only engine)
    path: object = None                # critical_line.Path: exact frontier (None: point-by-point solvers)
    # what a page remembers of this result (id() is given again to a later one)
    tag: str = field(default_factory=lambda: uuid.uuid4().hex, init=False, compare=False,
                     repr=False)

    @property
    def gmv(self) -> Point:
        return self.points[0]

    @property
    def tangency_index(self) -> int | None:
        """Index of the max-Sharpe portfolio among ok_points (None if undefined)."""
        if self.tangency is None:
            return None
        return next(i for i, p in enumerate(self.ok_points) if p is self.tangency)

    @property
    def ok_points(self) -> list:
        return [p for p in self.points if p.ok]

    @property
    def failed(self) -> list:
        return [p for p in self.points if not p.ok]

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([{"Target": p.target, "Return": p.ret, "Volatility": p.vol,
                              "OK": p.ok, "Certified": p.certified, "Unique": p.unique,
                              "Message": p.message} for p in self.points])


def _slsqp(S, mu, target, allowed, w0, a=None, upper=1.0):
    """min w'Sw  s.t. a'w = 1 (a = 1: fully invested), [mu'w = target], w >= 0."""
    from scipy.optimize import minimize
    n = len(mu)
    a = np.ones(n) if a is None else np.asarray(a, float)
    bounds = [(0.0, upper) if ok else (0.0, 0.0) for ok in allowed]
    cons = [{"type": "eq", "fun": lambda w: a @ w - 1.0, "jac": lambda w: a}]
    if target is not None:
        cons.append({"type": "eq", "fun": lambda w: mu @ w - target, "jac": lambda w: mu})
    if w0 is None:
        w0 = allowed / allowed.sum()
    res = minimize(lambda w: w @ S @ w, np.asarray(w0, float), jac=lambda w: 2.0 * S @ w,
                   method="SLSQP", bounds=bounds, constraints=cons,
                   options={"maxiter": 1000, "ftol": 1e-15})
    return np.asarray(res.x, float), bool(res.success), str(res.message)


def _kkt(S, mu, target, allowed, w, a=None, bulk_drops: int = 0):
    """Active-set polish from the SLSQP point: solve the KKT system on the
    support exactly, drop titles that would go negative, add excluded titles
    whose multiplier is negative. Equality a'w = 1 (default a = 1). Returns
    {"w", "strict"} (optimality certified), {"degenerate": True} (singular
    system) or None (no settle). bulk_drops: during the first iterations,
    drop every title that would go negative at once (a start from the
    unconstrained solution holds many such titles); afterwards one at a time,
    the classical rule, so the method cannot cycle."""
    n = len(mu)
    a = np.ones(n) if a is None else np.asarray(a, float)
    sup = allowed & (w > 1e-9)
    if not sup.any():
        sup = allowed & (w >= w[allowed].max())
    for it in range(3 * n + 3):
        idx = np.flatnonzero(sup)
        k = len(idx)
        if k == 0:
            return None
        use_t = target is not None and np.ptp(mu[idx]) > RET_TOL
        if target is not None and not use_t and abs(mu[idx][0] - target) > TARGET_TOL:
            return None                       # this support cannot reach the target
        m = 2 if use_t else 1
        K = np.zeros((k + m, k + m))
        K[:k, :k] = 2.0 * S[np.ix_(idx, idx)]
        K[:k, k] = -a[idx]
        K[k, :k] = a[idx]
        rhs = np.zeros(k + m)
        rhs[k] = 1.0
        if use_t:
            K[:k, k + 1] = -mu[idx]
            K[k + 1, :k] = mu[idx]
            rhs[k + 1] = target
        if np.linalg.cond(K) > COND_MAX:
            return {"degenerate": True}
        sol = np.linalg.solve(K, rhs)
        wS = sol[:k]
        if wS.min() < -NEG_TOL:
            if it < bulk_drops and (wS >= -NEG_TOL).any():
                sup[idx[wS < -NEG_TOL]] = False
            else:
                sup[idx[int(np.argmin(wS))]] = False
            continue
        w_new = np.zeros(n)
        w_new[idx] = np.maximum(wS, 0.0)
        lam, gam = sol[k], (sol[k + 1] if use_t else 0.0)
        grad = 2.0 * S @ w_new
        nu = grad - lam * a - gam * mu                 # multipliers of w_i >= 0
        out = np.flatnonzero(allowed & ~sup)
        tol = KKT_TOL * max(1.0, float(np.abs(grad).max()))
        if len(out) and nu[out].min() < -tol:
            sup[out[int(np.argmin(nu[out]))]] = True
            continue
        return {"w": w_new, "strict": bool(len(out) == 0 or nu[out].min() > tol),
                "degenerate": False}
    return None


def _check(w, mu, target, allowed) -> dict:
    c = {"finite": bool(np.isfinite(w).all()),
         "sum error": float(abs(w.sum() - 1.0)) if np.isfinite(w).all() else np.inf,
         "min weight": float(w.min()) if np.isfinite(w).all() else -np.inf,
         "target error": float(abs(mu @ w - target)) if target is not None else 0.0,
         "outside": float(np.abs(w[~allowed]).max()) if (~allowed).any() else 0.0}
    c["ok"] = (c["finite"] and c["sum error"] <= SUM_TOL and c["min weight"] >= -NEG_TOL
               and c["target error"] <= TARGET_TOL and c["outside"] == 0.0)
    return c


def min_variance(mu: pd.Series, sigma: pd.DataFrame, target: float | None = None,
                 allowed=None, w0=None) -> Point:
    """Long-only minimum-variance portfolio (sum w = 1, w >= 0), with w'mu =
    target when given; `allowed` restricts the titles (others fixed at 0)."""
    names = list(mu.index)
    m = mu.to_numpy(float)
    S = sigma.loc[names, names].to_numpy(float)
    n = len(m)
    allowed = np.ones(n, bool) if allowed is None else np.asarray(allowed, bool)
    tgt = None if target is None else float(target)

    def fail(msg):
        return Point(target=np.nan if tgt is None else tgt, weights=None, ret=np.nan,
                     vol=np.nan, ok=False, message=msg)

    def done(w, chk, certified, unique, how, method):
        w = np.where(w < 0, 0.0, w)                   # only -NEG_TOL <= w < 0 can be here
        ret, vol = float(m @ w), float(np.sqrt(max(w @ S @ w, 0.0)))
        return Point(target=ret if tgt is None else tgt, weights=pd.Series(w, index=names),
                     ret=ret, vol=vol, ok=True, message=how, certified=certified,
                     unique=unique, checks=chk, method=method)
    # 1. warm start along the frontier: the active set of the previous point,
    #    polished to an exact KKT point (accepted only if certified and verified)
    if w0 is not None:
        k = _kkt(S, m, tgt, allowed, np.where(allowed, np.asarray(w0, float), 0.0))
        if k is not None and not k["degenerate"]:
            chk = _check(k["w"], m, tgt, allowed)
            if chk["ok"]:
                return done(k["w"], chk, True, k["strict"], "", "active set from the "
                            "previous point (KKT)")
    # 1b. no warm start, no target (the GMV): the same active-set method from the
    #     whole allowed set — exact and far faster than SLSQP on many titles;
    #     accepted only when the KKT conditions hold, otherwise SLSQP below
    elif tgt is None and allowed.sum() > 1:
        start = np.where(allowed, 1.0 / allowed.sum(), 0.0)
        idx = np.flatnonzero(allowed)
        try:                          # the unconstrained GMV: its positive weights are
            u = np.linalg.solve(S[np.ix_(idx, idx)], np.ones(len(idx)))   # a close guess
            if np.isfinite(u).all() and (u > 0).any():
                start = np.zeros(n)
                start[idx] = np.maximum(u, 0.0)
        except np.linalg.LinAlgError:
            pass
        k = _kkt(S, m, None, allowed, start, bulk_drops=8)
        if k is not None and not k["degenerate"]:
            chk = _check(k["w"], m, None, allowed)
            if chk["ok"]:
                return done(k["w"], chk, True, k["strict"], "", "active set (KKT)")
    # 2. SLSQP, then the same exact polish
    try:
        x, success, msg = _slsqp(S, m, tgt, allowed, w0)
    except Exception as e:                                           # noqa: BLE001
        return fail(f"solver error: {e}")
    if not np.isfinite(x).all():
        return fail("the solver returned non-finite weights")
    x[~allowed] = 0.0                                 # titles fixed at zero stay exactly zero
    w, certified, unique, how, method = x, False, None, "", "SLSQP"
    k = _kkt(S, m, tgt, allowed, x)
    if k is not None and not k["degenerate"]:
        cand = k["w"]
        if _check(cand, m, tgt, allowed)["ok"] and cand @ S @ cand <= x @ S @ x + 1e-14:
            w, certified, unique, method = cand, True, k["strict"], "SLSQP + KKT polish"
    elif k is not None and k["degenerate"]:
        unique = False
        how = ("the covariance of the assets held is singular: the weights are one of "
               "several solutions with the same variance")
    chk = _check(w, m, tgt, allowed)
    if not chk["ok"]:
        bad = []
        if not chk["finite"]:
            bad.append("non-finite weights")
        if chk["sum error"] > SUM_TOL:
            bad.append(f"weights sum to 1 {'+' if w.sum() > 1 else '−'} {chk['sum error']:.1e}")
        if chk["min weight"] < -NEG_TOL:
            bad.append(f"negative weight {chk['min weight']:.1e}")
        if chk["target error"] > TARGET_TOL:
            bad.append(f"return misses the target by {chk['target error']:.1e}")
        return fail("verification failed: " + ", ".join(bad) + f" (solver: {msg})")
    if not certified and not success:
        how = (how + "; " if how else "") + f"solver did not report convergence ({msg})"
    return done(w, chk, certified, unique, how, method)


def max_sharpe(mu: pd.Series, sigma: pd.DataFrame, rf: float) -> Point:
    """Long-only max-Sharpe (tangency) portfolio, through the convex problem
    min y'Sigma y  s.t. (mu - r_f)'y = 1, y >= 0;  w = y / sum(y)."""
    names = list(mu.index)
    m = mu.to_numpy(float)
    S = sigma.loc[names, names].to_numpy(float)
    n = len(m)
    e = m - float(rf)

    def fail(msg):
        return Point(target=np.nan, weights=None, ret=np.nan, vol=np.nan, ok=False,
                     message=msg)
    if e.max() <= RET_TOL:
        return fail(f"no asset has an estimated annual return above the risk-free rate "
                    f"({rf:.2%}; highest {m.max():.2%}): every portfolio has a Sharpe ratio "
                    "≤ 0, so there is no tangency portfolio")
    allowed = np.ones(n, bool)
    sd = np.sqrt(np.maximum(np.diag(S), 0.0))
    ratio = np.where(e > 0, e / np.maximum(sd, 1e-300), -np.inf)
    y0 = np.zeros(n)
    i = int(np.argmax(ratio))
    y0[i] = 1.0 / e[i]                               # best single title: feasible start
    y, certified, unique, method, how = None, False, None, "", ""
    k = _kkt(S, m, None, allowed, y0, a=e)
    if k is not None and not k["degenerate"]:
        y, certified, unique, method = k["w"], True, k["strict"], "active set (KKT)"
    else:
        try:
            x, success, msg = _slsqp(S, m, None, allowed, y0, a=e, upper=None)
        except Exception as ex:                                      # noqa: BLE001
            return fail(f"solver error: {ex}")
        if not np.isfinite(x).all() or x.sum() <= 0:
            return fail("the solver returned unusable weights")
        y, method = np.maximum(x, 0.0), "SLSQP"
        k = _kkt(S, m, None, allowed, x, a=e)
        if k is not None and not k["degenerate"]:
            y, certified, unique, method = k["w"], True, k["strict"], "SLSQP + KKT polish"
        elif k is not None:
            unique, how = False, ("the covariance of the assets held is singular: the "
                                  "weights are one of several solutions")
        if not certified and not success:
            how = (how + "; " if how else "") + f"solver did not report convergence ({msg})"
    w = y / y.sum()
    chk = _check(w, m, None, allowed)
    if not chk["ok"]:
        return fail("verification failed (weights do not sum to 1 or are negative)")
    w = np.where(w < 0, 0.0, w)
    ret, vol = float(m @ w), float(np.sqrt(max(w @ S @ w, 0.0)))
    if vol <= 1e-12:
        how = "zero estimated volatility: the Sharpe ratio is unbounded"
    return Point(target=ret, weights=pd.Series(w, index=names), ret=ret, vol=vol, ok=True,
                 message=how, certified=certified, unique=unique, checks=chk, method=method)


UNIT_JUMP = 20.0       # a daily price ratio this large is a data/unit error, not a return
STALE_RATE_DAYS = 7           # a cached rate series ending earlier than this before the
                              # end date is updated on "Calculate frontier"


def rate_quotes(key: str, end=None, download: bool = False):
    """(quotes in % p.a. or None, where they come from). The series are
    histories of the cache, of type Risk-free: ESTR (ECB), SONIA (Bank of England), ^IRX (
    Yahoo Finance). Only the cache is read, unless `download` (an explicit user
    action) AND the cached series is missing or ends more than STALE_RATE_DAYS
    before `end`: then it is updated first (on failure the cached data is used)."""
    from data import cache_store as cs
    q = cs.load_column(key, "Close")
    have = q is not None and not q.dropna().empty
    end = pd.Timestamp(end) if end is not None else pd.Timestamp.today().normalize()
    stale = not have or q.dropna().index.max() < end - pd.Timedelta(days=STALE_RATE_DAYS)
    if download and stale:
        src = ("the " + cs.CB_SERIES[key]) if key in cs.CB_SERIES else "Yahoo Finance"
        try:
            with cs.own_job() as job:
                df, _ = cs.get_data(key)
            why = job.errors.get(key)              # a failed request gives the stored history
            if df is not None and not df.empty and why is None:
                return df["Close"], f"{key} updated from {src}"
            note = (why or ("", ""))[1] or f"no data from {src}"
        except Exception as e:                                       # noqa: BLE001
            note = f"{src} not reachable ({e})"
        if not have:
            return None, note
        return q, f"{key} in the cache; update failed: {note}"
    if not have:
        return None, f"{key} is not in the cache"
    return q, f"{key} in the cache"


CUSTOM_RF = "custom"


def rf_choices(base: str, end) -> list:
    """The risk-free series available locally (cache/seed histories of type
    Risk-free with a known quoting convention), each with its latest value on or
    before `end` (causal). Default first: the series of the base currency.
    Nothing is downloaded. [{key, name, currency, rate (RiskFree or None),
    asof, default}]."""
    from data import cache_store as cs
    out = []
    for t in cs.cached_tickers():
        if t not in rates.RATE_SERIES or cs.asset_info(t).get("type") != "Risk-free":
            continue
        rs = rates.RATE_SERIES[t]
        q = cs.load_column(t, "Close")
        r = None
        if q is not None and not q.dropna().empty:
            try:
                r = rates.from_series(t, q, end=end, rule="latest", base=base, published=True)
            except ValueError:
                r = None
        out.append({"key": t, "name": rs.name.split(" — ")[0], "currency": rs.currency,
                    "rate": r, "asof": r.asof if r is not None else None,
                    "default": rs.currency == base and r is not None})   # usable only
    return sorted(out, key=lambda c: (not c["default"], c["currency"], c["key"]))


def risk_free_of(key: str | None, base: str, end, manual_eff: float, download: bool = False):
    """(rates.RiskFree or None, description) for the series `key` (latest value
    on or before `end`) or, with key None / CUSTOM_RF, the custom rate (annual
    effective). None when the series has no usable value: no silent fallback.
    `download`: see rate_quotes (only on an explicit user action)."""
    if key in (None, CUSTOM_RF):
        try:
            r = rates.manual(manual_eff)
        except (TypeError, ValueError) as ex:
            return None, str(ex)
        return r, f"r_f = {r.rate:.2%} p.a. (custom: {manual_eff:.2%} effective)."
    name = rates.RATE_SERIES[key].name.split(" — ")[0]
    q, how = rate_quotes(key, end, download)
    if q is None or q.dropna().empty:
        return None, (f"{name} is not available ({how}). Choose another rate or a custom "
                      "rate.")
    try:
        r = rates.from_series(key, q, end=end, rule="latest", base=base, published=True)
    except ValueError as ex:
        return None, f"{ex} Choose another rate or a custom rate."
    txt = (f"r_f = {r.rate:.2%} p.a.: {name}, latest value up to the end date "
           f"({r.asof.date()}), {r.effective:.2%} effective ({how}).")
    return r, " ".join([txt] + list(r.notes))


def rf_history(rf, end=None):
    """Annual arithmetic rates (the scale of mu) by date of the series behind
    `rf` (a rates.RiskFree), indexed by provider availability. None stands for
    a custom rate. An unavailable market history returns an empty series."""
    from data import cache_store as cs
    key = getattr(rf, "source", None)
    if key not in rates.RATE_SERIES:
        return None
    q = cs.load_column(key, "Close")
    if q is None or q.dropna().empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]), name=key)
    q = q.dropna().sort_index()
    q.index = rates.publication_dates(key, q.index)
    if end is not None:
        q = q[q.index <= pd.Timestamp(end)]
    eff = np.asarray(rates.to_effective(q.to_numpy(float), rates.RATE_SERIES[key].convention),
                     float)
    ok = np.isfinite(eff) & (eff > -1.0)
    out = pd.Series(rates.effective_to_arithmetic(eff[ok]), index=q.index[ok], name=key)
    return out[~out.index.duplicated(keep="last")]


def _check_inputs(mu: pd.Series, sigma: pd.DataFrame, rf):
    """Finite μ, finite symmetric Σ with a non-negative diagonal, a finite r_f:
    otherwise a clear FrontierError instead of a failure inside a solver."""
    m = np.asarray(mu, dtype=float)
    S = np.asarray(sigma, dtype=float)
    if not np.isfinite(m).all():
        raise FrontierError("Expected returns contain missing or infinite values: "
                            + ", ".join(map(str, mu.index[~np.isfinite(m)])) + ".")
    if S.shape != (len(m), len(m)) or not np.isfinite(S).all():
        raise FrontierError("The covariance matrix has missing or infinite values.")
    if (not np.allclose(S, S.T, rtol=0, atol=1e-12 * max(1.0, float(np.abs(S).max())))
            or (np.diag(S) < 0).any()):
        raise FrontierError("The covariance matrix is not symmetric with non-negative "
                            "variances.")
    if rf is not None and not np.isfinite(float(rf)):
        raise FrontierError("The risk-free rate is not a finite number.")


def compute_frontier(mu: pd.Series, sigma: pd.DataFrame, n_points: int = N_POINTS,
                     rf: float | None = None, limits=None) -> Frontier:
    """GMV, then the efficient branch on a grid of targets from mu_GMV to max(mu);
    with r_f, also the max-Sharpe portfolio, inserted among the points.
    `limits` (constraints.Limits): weight limits / short selling; None or the
    defaults (0 <= w <= 1) use the long-only engine below, unchanged."""
    _check_inputs(mu, sigma, rf)
    box = limits is None or limits.is_default or (limits.gross is None
                                                  and not limits.borrow_cost)
    if box and len(mu) >= 2:
        front = _cla_frontier(mu, sigma, n_points, rf, limits)
        if front is not None:
            return front
    if limits is not None and not limits.is_default:
        from engine import constraints
        if len(mu) < 2:
            raise FrontierError("At least two assets are needed.")
        return constraints.compute(mu, sigma, limits, n_points, rf)
    front = _frontier(mu, sigma, n_points)
    if rf is None:
        return front
    front.rf = float(rf)
    tp = max_sharpe(mu, sigma, rf)
    if not tp.ok:
        front.tangency_note = tp.message
        return front
    pts = front.points
    same = next((p for p in pts if p.ok and abs(p.ret - tp.ret) <= 1e-9
                 and float((p.weights - tp.weights).abs().max()) <= 1e-7), None)
    if same is not None:                       # already a point of the grid (e.g. the GMV)
        front.tangency = same
        return front
    pos = next((i for i, p in enumerate(pts) if i > 0 and (p.ret if p.ok else p.target) > tp.ret),
               len(pts))
    pts.insert(pos, tp)
    front.tangency = tp
    return front


CLA_METHOD = "critical line algorithm (exact corner portfolios)"


def _cla_frontier(mu: pd.Series, sigma: pd.DataFrame, n_points: int, rf, limits):
    """The frontier from the critical line (critical_line.py): the GMV from the
    existing certified solver, then the whole efficient branch exactly; grid
    points, the tangency portfolio and later targets are interpolations of
    corner portfolios. None when the path cannot be certified (singular Σ on
    the titles held, a single-point frontier, numerical trouble): the caller
    then uses the point-by-point solvers."""
    from engine import critical_line
    if list(sigma.index) != list(mu.index) or list(sigma.columns) != list(mu.index):
        raise FrontierError("μ and Σ are not aligned on the same assets.")
    names = list(mu.index)
    m = mu.to_numpy(float)
    S = sigma.loc[names, names].to_numpy(float)
    n = len(m)
    default = limits is None or limits.is_default
    lim = None if default else limits
    lo = np.zeros(n) if default else np.array(lim.lo, float)
    hi = np.ones(n) if default else np.array(lim.hi, float)
    if default:
        gmv = min_variance(mu, sigma)
    else:
        from engine import constraints
        if constraints.feasibility(lim, names):
            return None                       # the generic path reports why
        gmv = constraints.point(mu, sigma, lim)
    if not gmv.ok or gmv.weights is None:
        return None
    try:
        P = critical_line.path(m, S, lo, hi, gmv.weights.to_numpy(float))
    except (critical_line.CLAError, np.linalg.LinAlgError, FloatingPointError):
        return None
    if P.ret[-1] - P.ret[0] <= RET_TOL or len(P.ret) < 2:
        return None
    if default:
        top = float(m.max())
    else:
        from engine import constraints
        top, _ = constraints.max_return(m, lim)
        if top is None:
            return None
    if abs(P.ret[-1] - top) > 1e-8 * max(1.0, abs(top)):
        return None                           # the path must end at the highest return

    def make(w, target=None, gmv_point=None):
        if gmv_point is not None:
            return gmv_point
        ret, vol = float(m @ w), float(np.sqrt(max(w @ S @ w, 0.0)))
        if default:
            chk = _check(w, m, target, np.ones(n, bool))
            ok = chk["ok"]
        else:
            from engine import constraints
            chk = constraints.check(w, lim, m, target)
            ok = chk["ok"]
        stat, signs = critical_line.kkt_residual(w, m, S, lo, hi)
        chk["stationarity"], chk["multiplier signs"] = stat, signs
        if not ok or not signs or stat > 1e-6:
            raise FrontierError("verification failed")
        return Point(target=ret if target is None else float(target),
                     weights=pd.Series(w, index=names), ret=ret, vol=vol, ok=True,
                     message="", certified=True, unique=True if P.pd else None, checks=chk,
                     method=CLA_METHOD)
    try:
        targets = np.linspace(P.ret[0], P.ret[-1], max(int(n_points), 2))
        pts = [gmv] + [make(P.at_return(t), target=t) for t in targets[1:]]
        pts[-1].target = float(P.ret[-1])
    except FrontierError:
        return None
    notes = structure_notes(sigma) + ([] if default else ["Weight " + lim.describe() + "."])
    front = Frontier(mu, sigma, pts, notes, limits=lim, path=P)
    if rf is None:
        return front
    front.rf = float(rf)
    w_t, sr = P.max_sharpe(float(rf))
    if w_t is None:
        front.tangency_note = (
            f"no asset has an estimated annual return above the risk-free rate ({rf:.2%}; "
            f"highest {m.max():.2%}): every portfolio has a Sharpe ratio ≤ 0, so there is no "
            "tangency portfolio" if default else
            "no portfolio allowed by the limits has an estimated return above the risk-free "
            "rate: there is no tangency portfolio")
        return front
    try:
        tp = make(w_t)
    except FrontierError:
        return None
    same = next((p for p in pts if p.ok and abs(p.ret - tp.ret) <= 1e-9
                 and float((p.weights - tp.weights).abs().max()) <= 1e-7), None)
    if same is not None:
        front.tangency = same
        return front
    pos = next((i for i, p in enumerate(pts) if i > 0 and p.ret > tp.ret), len(pts))
    pts.insert(pos, tp)
    front.tangency = tp
    return front


def _frontier(mu: pd.Series, sigma: pd.DataFrame, n_points: int = N_POINTS) -> Frontier:
    """GMV, then the efficient branch on a grid of targets from mu_GMV to max(mu)."""
    if len(mu) < 2:
        raise FrontierError("At least two assets are needed.")
    if list(sigma.index) != list(mu.index) or list(sigma.columns) != list(mu.index):
        raise FrontierError("μ and Σ are not aligned on the same assets.")
    gmv = min_variance(mu, sigma)
    if not gmv.ok:
        raise FrontierError("The global minimum-variance portfolio could not be computed: "
                            + gmv.message)
    notes = structure_notes(sigma)
    m = mu.to_numpy(float)
    m_max = float(m.max())
    if m_max - gmv.ret <= RET_TOL:
        if np.ptp(m) <= RET_TOL:
            why = (f"All assets have the same estimated annual return ({m_max:.2%}): every "
                   "fully invested portfolio has that return, so the efficient frontier is the "
                   "single global minimum-variance portfolio and the target has one value.")
        else:
            why = (f"The global minimum-variance portfolio already has the highest estimated "
                   f"annual return attainable ({m_max:.2%}): the efficient frontier is that "
                   "single portfolio and the target has one value.")
        return Frontier(mu, sigma, [gmv], notes, why)
    top = m >= m_max - RET_TOL                         # titles sharing the highest return
    targets = np.linspace(gmv.ret, m_max, max(int(n_points), 2))
    points, prev = [gmv], gmv.weights.to_numpy()
    for t in targets[1:-1]:
        p = min_variance(mu, sigma, target=t, w0=prev)
        points.append(p)
        if p.ok:
            prev = p.weights.to_numpy()
    end = min_variance(mu, sigma, allowed=top)
    if end.ok:
        end.target = m_max
    else:
        end.target = m_max
        end.message = "highest-return end: " + end.message
    points.append(end)
    return Frontier(mu, sigma, points, notes)


# --- 5. portfolios on the capital market line ----------------------------------------------------
@dataclass
class CMLPoint:
    """alpha in the max-Sharpe portfolio and 1 - alpha at r_f (cash; negative =
    borrowing at r_f). Return and volatility recomputed from the weights."""
    alpha: float
    weights: pd.Series                 # risky titles: alpha x w*
    cash: float                        # 1 - alpha
    ret: float
    vol: float

    @property
    def target(self) -> float:
        return self.ret

    def sharpe(self, rf: float) -> float:
        return (self.ret - rf) / self.vol if self.vol > 1e-12 else float("nan")


# --- 6. prices for share quantities ---------------------------------------------------------------
def end_prices(tickers: list, end, base: str):
    """Close (not Adj Close) of each title on its last date on or before `end`,
    converted to `base` with the cached FX rate as of that date
    (allocation.end_prices). Nothing is downloaded."""
    from data import cache_store as cs
    with cs.composite_read():
        return _end_prices(tickers, end, base)


def _end_prices(tickers: list, end, base: str):
    from data import cache_store as cs
    from engine import allocation as alloc
    close = {}
    for t in tickers:
        c = cs.load_column(t, "Close")
        if c is not None and not c.empty:
            close[t] = c
    cur = {t: cs.ticker_currency(t) for t in tickers}
    out = alloc.end_prices(pd.DataFrame(close), end, cur, base, cache_rate)
    for t in tickers:
        if t not in close:
            out.missing[t] = "no Close in the cache"
    return out


def price_provenance(panel: Panel) -> dict:
    """Price fields actually used to build the return panel."""
    close_used = set(panel.diagnostics.get("close_used", ()))
    columns = {t: "Close" if t in close_used else "Adj Close" for t in panel.titles}
    kinds = set(columns.values())
    return {"price_column": next(iter(kinds)) if len(kinds) == 1 else "Mixed",
            "price_columns": columns}


def fingerprint(R: pd.DataFrame) -> str:
    """SHA-256 of the return panel (titles, dates in ns, values): same data, same print."""
    import hashlib
    h = hashlib.sha256()
    h.update("|".join(map(str, R.columns)).encode())
    h.update(np.asarray(pd.DatetimeIndex(R.index).as_unit("ns").asi8).tobytes())
    h.update(np.ascontiguousarray(R.to_numpy(float)).tobytes())
    return h.hexdigest()[:16]


# --- 7. a point for an exact target (typed values) ------------------------------------------------
def cml_bounds(front: Frontier):
    """(alpha_max, sigma*, mu*) of the capital market line, or None without it."""
    t, rf = front.tangency, front.rf
    if t is None or rf is None or t.ret <= rf:
        return None
    lim = front.limits
    if lim is not None and lim.gross is not None:
        a_max = 1.0                    # no borrowing: Σ|α w| ≤ L for the whole allocation
    elif lim is not None:
        top = max(p.ret for p in front.ok_points)
        a_max = max(1.0, (top - rf) / (t.ret - rf))
    else:
        a_max = max(1.0, (float(front.mu.max()) - rf) / (t.ret - rf))
    return a_max, t.vol, t.ret


def cml_point(front: Frontier, alpha: float) -> CMLPoint:
    """The portfolio alpha x (max-Sharpe portfolio) + (1 - alpha) at r_f, for any
    alpha in [0, alpha_max]. Return and volatility are those of the max-Sharpe
    portfolio scaled by alpha (its return is net of any short borrow cost), so
    alpha = 1 is exactly that portfolio."""
    t, rf = front.tangency, front.rf
    a = float(alpha)
    w = a * t.weights.reindex(front.mu.index).to_numpy(float)
    if a == 1.0:
        return CMLPoint(alpha=1.0, weights=t.weights.reindex(front.mu.index).copy(),
                        cash=0.0, ret=float(t.ret), vol=float(t.vol))
    return CMLPoint(alpha=a, weights=pd.Series(w, index=front.mu.index), cash=1.0 - a,
                    ret=float(a * t.ret + (1.0 - a) * rf), vol=float(abs(a) * t.vol))


def frontier_point(front: Frontier, target: float) -> Point:
    """Minimum-variance long-only portfolio for an exact estimated return in
    [mu_GMV, max mu] (warm start from the nearest computed point)."""
    pts = front.ok_points
    m = float(np.clip(target, pts[0].ret, pts[-1].ret))
    near = min(pts, key=lambda p: abs(p.ret - m))
    if abs(near.ret - m) <= 1e-12:
        return near
    if front.path is not None:
        return _path_point(front, front.path.at_return(m), target=m)
    if front.limits is not None:
        from engine import constraints
        return constraints.point(front.mu, front.sigma, front.limits, target=m,
                                 w0=near.weights.to_numpy())
    return min_variance(front.mu, front.sigma, target=m, w0=near.weights.to_numpy())


def frontier_point_for_vol(front: Frontier, vol: float) -> Point:
    """The efficient portfolio with an exact estimated volatility (bisection on
    the target return: on the efficient branch volatility grows with it)."""
    pts = front.ok_points
    v = float(np.clip(vol, pts[0].vol, pts[-1].vol))
    lo = max((p for p in pts if p.vol <= v), key=lambda p: p.vol)
    hi = min((p for p in pts if p.vol >= v), key=lambda p: p.vol)
    if abs(lo.vol - v) <= 1e-12:
        return lo
    if abs(hi.vol - v) <= 1e-12:
        return hi
    if front.path is not None:
        return _path_point(front, front.path.at_vol(v))
    a, b, best = lo.ret, hi.ret, lo
    for _ in range(80):
        mid = 0.5 * (a + b)
        p = frontier_point(front, mid)
        if not p.ok:
            break
        best = p
        if abs(p.vol - v) <= 1e-12:
            break
        a, b = (mid, b) if p.vol < v else (a, mid)
    return best


def _path_point(front: Frontier, w: np.ndarray, target: float | None = None) -> Point:
    """A verified Point on the exact frontier (interpolated corner portfolios)."""
    names = list(front.mu.index)
    m = front.mu.to_numpy(float)
    S = front.sigma.loc[names, names].to_numpy(float)
    if front.limits is None:
        chk = _check(w, m, target, np.ones(len(m), bool))
    else:
        from engine import constraints
        chk = constraints.check(w, front.limits, m, target)
    from engine import critical_line
    P = front.path
    stat, signs = critical_line.kkt_residual(w, m, S, P.lo, P.hi)
    chk["stationarity"], chk["multiplier signs"] = stat, signs
    ret, vol = float(m @ w), float(np.sqrt(max(w @ S @ w, 0.0)))
    if not chk["ok"] or not signs or stat > 1e-6:
        return Point(target=np.nan if target is None else float(target), weights=None,
                     ret=np.nan, vol=np.nan, ok=False, message=f"verification failed {chk}")
    return Point(target=ret if target is None else float(target),
                 weights=pd.Series(w, index=names), ret=ret, vol=vol, ok=True, message="",
                 certified=True, unique=True if front.path.pd else None, checks=chk,
                 method=CLA_METHOD)


# --- 8. out-of-sample check -------------------------------------------------------------------------
OOS_TRAIN_SHARE = 0.7          # first 70% of the common dates estimate, the rest evaluates
OOS_MIN_TEST = 60              # daily returns needed in the evaluation part


def split_panel(panel: Panel, share: float = OOS_TRAIN_SHARE):
    """(training Panel, evaluation returns) split by date: the training part
    holds the first `share` of the common dates, the evaluation part the
    returns AFTER its last date (no overlap, no look-ahead)."""
    n = len(panel.prices)
    k = int(np.floor(n * float(share)))
    if k - 1 < MIN_RETURNS or n - k < OOS_MIN_TEST:
        raise DataError(f"The sample is too short for an out-of-sample check ({n} dates: at "
                        f"least {MIN_RETURNS + 1} to estimate and {OOS_MIN_TEST} to evaluate).")
    cut = panel.prices.index[k - 1]
    train = Panel(prices=panel.prices.loc[:cut], R=panel.R.loc[:cut], base=panel.base,
                  requested=(panel.prices.index[0], cut), fx=panel.fx)
    return train, panel.R.loc[panel.R.index > cut]


def same_rule_weights(front: Frontier, kind: str, alpha=None, target=None):
    """The portfolio of `front` chosen by the same rule as the selection:
    'ms' the max-Sharpe portfolio, 'gmv' the minimum-variance one, 'cml' the
    same share alpha in the max-Sharpe portfolio, 'other' the same target
    return (clipped to this frontier). (Point or CMLPoint, None) or (None, why)."""
    if kind in ("ms", "cml") and front.tangency is None:
        return None, ("no max-Sharpe portfolio on the estimation part: "
                      + (front.tangency_note or "—"))
    if kind == "ms":
        return front.tangency, None
    if kind == "gmv":
        return front.gmv, None
    if kind == "cml":
        a_max = cml_bounds(front)[0]
        return cml_point(front, float(np.clip(alpha, 0.0, a_max))), None
    p = frontier_point(front, float(target))
    return (p, None) if p.ok else (None, p.message)
