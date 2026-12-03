"""
Markowitz workflow without Streamlit: data preparation, validation, risk
measures and checks used by the Markowitz tab of ohlcv_app.py.

  prepare_panel()     prices -> return panel in one currency (+ local-currency
                      estimates), with explicit exclusions
  validate_panel()    blocking errors vs warnings on the estimation inputs
  var_cvar()          historical VaR / CVaR
  comparison_checks() sanity checks on a comparison portfolio
  changed_params()    which inputs changed since a computation

Estimation and optimisation live in optimizer.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

import fx
import optimizer as op

MIN_OBS = 252                  # below this the annualised estimates are unreliable
COND_WARN = 1e8                # covariance condition number: ill-conditioned above this
COND_SINGULAR = 1e12           # ... numerically singular above this
CORR_DUP = 0.995               # |correlation| above this: near-duplicate assets


class PanelError(ValueError):
    """The data cannot be used for estimation (blocking)."""


@dataclass
class Diagnostics:
    errors: list = field(default_factory=list)      # block the optimisation
    warnings: list = field(default_factory=list)    # shown, do not block

    @property
    def ok(self) -> bool:
        return not self.errors


@dataclass
class Panel:
    """Return panel used for estimation. All columns of R (and rB) are in the
    same currency: `base`, or each asset's own currency when base is None
    (explicit 'no conversion' mode; `mixed` then lists the currencies)."""
    R: pd.DataFrame                      # T x n daily linear returns of the assets
    rB: pd.Series | None                 # benchmark returns on the same dates
    bench: str | None
    prices: pd.DataFrame                 # asset prices on the panel dates
    base: str | None
    fx_info: pd.DataFrame | None = None
    excluded: dict = field(default_factory=dict)   # ticker -> reason (FX, data)
    notes: list = field(default_factory=list)      # warnings about the preparation
    info: list = field(default_factory=list)       # neutral facts (e.g. dropped dates)
    mu_local: pd.Series | None = None    # annualised, local currency, same dates
    vol_local: pd.Series | None = None
    mixed: dict = field(default_factory=dict)      # ticker -> ccy if mixed, no conversion
    R_local: pd.DataFrame | None = None  # same dates, each asset in its own currency
    rB_local: pd.Series | None = None
    fx_coverage: pd.DataFrame | None = None   # converted series: FX rate, From, To
    bench_prices: pd.Series | None = None     # benchmark on the common dates (base ccy)
    requested: tuple = (None, None)      # (start, end) asked by the user

    @property
    def assets(self) -> list:
        return list(self.R.columns)


def _first_last(df: pd.DataFrame) -> dict:
    return {c: (df[c].first_valid_index(), df[c].last_valid_index()) for c in df.columns}


def prepare_panel(prices: pd.DataFrame, assets: list, bench: str | None,
                  base: str | None, currencies: dict,
                  load_rate: Callable[[str], pd.Series | None],
                  start=None, end=None) -> Panel:
    """Build the return panel from prices (columns = assets [+ bench]; NaN where
    a series has no price - the frame need not be aligned).

    Order of the steps (so that an excluded series never shortens the sample):
      1. period filter, then price validation: zero, negative or infinite
         prices are an error for an asset, and drop the benchmark;
      2. currency conversion (base not None): series that cannot be expressed
         in `base` - unknown currency, no FX rate, or a rate with no date in
         common with the prices - are EXCLUDED (listed in `excluded`), never
         mixed unconverted with the others;
      3. common dates = dates where EVERY remaining series has a price. Missing
         prices are never filled: such a date is dropped for all series and the
         next return spans the gap (reported in `info`). Series whose coverage
         starts late / ends early (also because of a partial FX rate) and so
         limit the sample are reported in `notes`;
      4. returns between consecutive common dates, in base and local currency.
    Raises PanelError when fewer than 2 assets or 3 common dates remain."""
    notes, info, excluded = [], [], {}
    if start is not None:
        prices = prices[prices.index >= pd.Timestamp(start)]
    if end is not None:
        prices = prices[prices.index <= pd.Timestamp(end)]
    cols = [c for c in assets if c in prices] + ([bench] if bench and bench in prices
                                                 and bench not in assets else [])
    prices = prices[cols].sort_index().dropna(how="all")
    if prices.empty:
        raise PanelError("No prices in the selected period.")
    bench = bench if bench and bench in prices else None

    # 1. prices must be positive and finite where present (NaN = missing)
    vals = prices.to_numpy(float)
    bad = [c for k, c in enumerate(prices.columns)
           if (~np.isfinite(vals[:, k]) & ~np.isnan(vals[:, k])).any()
           or (vals[:, k] <= 0).any()]
    if bench in bad:
        notes.append(f"Benchmark {bench} has zero, negative or non-finite prices: "
                     "continuing without benchmark.")
        bad.remove(bench)
        prices, bench = prices.drop(columns=[bench]), None
    if bad:
        raise PanelError("Prices with zeros, negative or non-finite values for: "
                         + ", ".join(bad) + ". Fix or remove these series.")

    # 2. currency
    local, fx_info, mixed = prices, None, {}
    if base:
        conv, fx_info = fx.convert_prices(prices, currencies, base, load_rate)
        for t, why in fx.unconverted(fx_info).items():
            excluded[t] = f"not in {base}: {why}"
        for t in conv.columns:
            if t not in excluded and prices[t].notna().any() and conv[t].isna().all():
                excluded[t] = (f"not in {base}: FX rate {fx_info.loc[t, 'FX rate']} has no "
                               "date in common with its prices in the period")
        if bench in excluded:
            notes.append(f"Benchmark {bench} cannot be converted to {base} "
                         f"({excluded[bench]}): continuing without benchmark.")
            bench = None
        conv = conv.drop(columns=list(excluded))
    else:
        conv = prices
        ccy = {t: (fx.major_currency(currencies.get(t))[0] or "?") for t in prices.columns}
        if len(set(ccy.values())) > 1:
            mixed = ccy

    # 3. common dates of the series actually used
    kept = list(conv.columns)
    span = _first_last(conv)
    common = conv.dropna(how="any")
    a = [t for t in assets if t in kept]
    if len(a) < 2 or len(common) < 3:
        late = max(span.values(), key=lambda fl: fl[0] or pd.Timestamp.min)[0] if span else None
        raise PanelError(
            f"Not enough data: {len(a)} usable assets, {len(common)} dates on which every "
            "series has a price" + (f" (the latest-starting series begins {late.date()})"
                                    if late is not None else "") + ".")
    s0, s1 = common.index[0], common.index[-1]
    first_any = min(f for f, _ in span.values())
    last_any = max(l for _, l in span.values())

    def why_short(t, at_start):
        own = local[t].first_valid_index() if at_start else local[t].last_valid_index()
        got = span[t][0] if at_start else span[t][1]
        if base and t in conv and own is not None and got is not None and own != got:
            return f"{t} (FX rate {fx_info.loc[t, 'FX rate']} " + \
                (f"from {got.date()})" if at_start else f"until {got.date()})")
        return f"{t} (" + (f"from {got.date()})" if at_start else f"until {got.date()})")
    if s0 > first_any + pd.Timedelta(days=7):
        lim = [t for t, (f, _) in span.items() if f == s0]
        notes.append(f"The common sample starts on {s0.date()}, limited by "
                     + ", ".join(why_short(t, True) for t in lim) + ".")
    if s1 < last_any - pd.Timedelta(days=7):
        lim = [t for t, (_, l) in span.items() if l == s1]
        notes.append(f"The common sample ends on {s1.date()}, limited by "
                     + ", ".join(why_short(t, False) for t in lim) + ".")
    inside = conv.loc[s0:s1]
    gaps = inside[inside.isna().any(axis=1)]
    if len(gaps):
        per = gaps.isna().sum().sort_values(ascending=False)
        info.append(f"{len(gaps)} date(s) in the sample lack a price for at least one series ("
                    + ", ".join(f"{t}: {int(n)}" for t, n in per[per > 0].items())
                    + "), e.g. different market holidays. They are dropped for all series, "
                    "never filled: the return across such a gap covers more than one day.")

    # 4. returns on the common dates (base and local currency, same dates)
    R_all = op.returns_panel(common)
    rB = R_all[bench] if bench else None
    if rB is not None and not (rB.var() > 1e-18):
        notes.append(f"Benchmark {bench} has zero variance in the sample: beta undefined, "
                     "continuing without benchmark.")
        rB, bench = None, None
    mu_loc = vol_loc = R_loc = None
    fx_cov = None
    if base and fx_info is not None:
        rows = []
        for t in kept:
            sym = fx_info.loc[t, "FX rate"] if t in fx_info.index else ""
            if sym:
                f, l = span[t]
                rows.append({"Ticker": t, "FX rate": sym, "Converted from": f.date(),
                             "Converted to": l.date()})
        fx_cov = pd.DataFrame(rows).set_index("Ticker") if rows else None
    if base:
        R_loc = op.returns_panel(local.loc[common.index, kept])
        mu_loc, s_loc = op.sample_estimates(R_loc)
        vol_loc = pd.Series(np.sqrt(np.diag(s_loc.to_numpy(float))), index=mu_loc.index)
    return Panel(R=R_all[a], rB=rB, bench=bench, prices=common[a], base=base,
                 bench_prices=common[bench] if bench else None,
                 fx_info=fx_info, excluded=excluded, notes=notes, info=info,
                 mu_local=mu_loc, vol_local=vol_loc, mixed=mixed,
                 R_local=None if R_loc is None else R_loc[a],
                 rB_local=None if (R_loc is None or not bench) else R_loc[bench],
                 fx_coverage=fx_cov, requested=(start, end))


def validate_panel(R: pd.DataFrame, sigma: pd.DataFrame | None = None,
                   cov_method: str = "sample", R_cov: pd.DataFrame | None = None,
                   min_obs: int | None = None) -> Diagnostics:
    """Checks on the estimation inputs for the chosen covariance estimator.
    Errors block the optimisation; warnings are shown. With T <= n the sample
    (and EWMA) covariance is singular - an error -, while Ledoit-Wolf shrinkage
    stays invertible - a warning."""
    d = Diagnostics()
    if R_cov is not None:                     # Sigma from another frequency (weekly)
        R = R_cov
    T, n = R.shape
    min_obs = MIN_OBS if min_obs is None else int(min_obs)
    if not np.isfinite(R.to_numpy(float)).all():
        d.errors.append("Returns contain NaN or infinite values.")
        return d
    if T <= n and cov_method != "ledoit_wolf":
        d.errors.append(f"Only T = {T} common returns for n = {n} assets (T ≤ n): the "
                        "covariance matrix Σ̂ is singular. Use a longer period, fewer assets or "
                        "Ledoit-Wolf shrinkage.")
    elif T <= n:
        d.warnings.append(f"Only T = {T} common returns for n = {n} assets: Σ̂ is invertible "
                          "only thanks to the shrinkage, the estimates are unreliable.")
    elif T < min_obs:
        d.warnings.append(f"Only T = {T} common returns (< {min_obs}): μ̂ and Σ̂ are "
                          "annualised from a short sample and unreliable.")
    flat = [c for c in R.columns if not (R[c].var() > 1e-18)]
    if flat:
        d.errors.append("Zero variance (constant price) in the sample: " + ", ".join(flat)
                        + ". Σ̂ is singular: remove them.")
    if sigma is None:
        sigma = op.sample_estimates(R)[1]
    sigma = sigma.loc[R.columns, R.columns]
    if not flat and (T > n or cov_method == "ledoit_wolf"):
        ev = np.linalg.eigvalsh(sigma.to_numpy(float))
        cond = ev.max() / ev.min() if ev.min() > 0 else np.inf
        if not np.isfinite(cond) or cond > COND_SINGULAR:
            d.errors.append("The covariance matrix Σ̂ is numerically singular (some assets "
                            "are linear combinations of others): remove duplicated or "
                            "redundant assets.")
        elif cond > COND_WARN:
            d.warnings.append(f"The covariance matrix Σ̂ is ill-conditioned (condition number "
                              f"{cond:.1e}): optimal weights are very sensitive to the data.")
    if n > 1 and T > 2:
        C = R.corr().to_numpy(float)
        iu = np.triu_indices(n, 1)
        pairs = [(R.columns[i], R.columns[j], C[i, j]) for i, j in zip(*iu)
                 if np.isfinite(C[i, j]) and abs(C[i, j]) > CORR_DUP]
        if pairs:
            d.warnings.append("Nearly identical assets (|ρ| > 0.995): " + ", ".join(
                f"{a}–{b} ({r:.3f})" for a, b, r in pairs[:5])
                + ("…" if len(pairs) > 5 else "") + ".")
    return d


# --- Risk --------------------------------------------------------------------------------
def var_cvar(returns: pd.Series, confidence: float = 0.95):
    """Historical (non-parametric) 1-day VaR and CVaR of a return series.

    Assumptions: the past daily returns are the scenarios (equal probability),
    the portfolio weights are constant (rebalanced daily to the target), and
    returns are not demeaned. Returns (var, cvar, quantile): VaR and CVaR as
    positive losses, quantile = the cutoff return. None if no returns."""
    returns = pd.Series(returns).dropna()
    if returns.empty:
        return None
    alpha = 1.0 - confidence
    q = float(returns.quantile(alpha))           # cutoff return (usually negative)
    tail = returns[returns <= q]
    var = -q
    cvar = -float(tail.mean()) if not tail.empty else var
    return var, cvar, q


def scale_to_horizon(x: float, days: int) -> float:
    """Square-root-of-time scaling of a 1-day VaR/CVaR: an APPROXIMATION.

    Independence alone does not make it exact: the h-day return is a sum of h
    daily returns, and quantiles of a sum scale by sqrt(h) only if the daily
    returns are i.i.d. NORMAL (more generally: i.i.d. from a stable law with
    index 2) and have zero mean; compounding is also ignored (linear returns
    added). With fat tails, a non-zero mean, autocorrelation or volatility
    clustering it can be off in either direction. The 1-day figures themselves
    are historical (see var_cvar); only the horizon scaling uses this rule."""
    return float(x) * float(days) ** 0.5


# --- Comparison portfolio -----------------------------------------------------------------
def comparison_checks(weights: pd.Series, universe: list,
                      saved: dict | None = None, tol: float = 1e-4) -> list:
    """Warnings about a comparison portfolio on `universe`: weights not
    summing to 100%, and (for a saved allocation) assets outside the current
    universe, which are dropped, and universe assets it does not contain."""
    msgs = []
    if saved is not None:
        out = {a: float(v) for a, v in saved.items() if a not in universe and abs(v) > 0}
        if out:
            msgs.append("Assets of the saved allocation not in the current universe (left "
                        "out): " + ", ".join(f"{a} ({v:.2%})" for a, v in out.items())
                        + f" — {sum(out.values()):.2%} of its weight.")
        missing = [a for a in universe if a not in saved]
        if missing:
            msgs.append("Not in the saved allocation (weight 0): " + ", ".join(missing) + ".")
    total = float(weights.reindex(universe).fillna(0.0).sum())
    if abs(total - 1.0) > tol:
        msgs.append(f"The comparison weights sum to {total:.2%}, not 100%: its return and "
                    "risk are those of this (not fully invested) portfolio.")
    return msgs


# --- Stale results -------------------------------------------------------------------------
PARAM_LABELS = {"assets": "assets", "bench": "benchmark", "rf": "risk-free rate",
                "rf_src": "risk-free source", "bench_asset": "benchmark as asset",
                "mean": "expected-return estimator", "cov": "covariance estimator",
                "half_life": "half-life", "rf_series": "risk-free series",
                "rf_rule": "risk-free value rule", "rf_years": "risk-free years",
                "rf_manual": "manual risk-free rate", "target": "target",
                "cash": "cash allocation", "budgets": "risk budgets",
                "base": "base currency", "start": "start date", "end": "end date",
                "price_col": "Adj Close / Close", "objective": "objective",
                "cons": "constraints"}


def changed_params(used: dict, now: dict) -> list:
    """Labels of the parameters whose value differs between `used` (stored with
    a result) and `now` (current inputs)."""
    return [PARAM_LABELS.get(k, k) for k in used if k in now and used[k] != now[k]]


# --- Portfolio return series, drawdown, tracking error --------------------------------
def portfolio_returns(R: pd.DataFrame, weights: pd.Series, cash_weight: float = 0.0,
                      cash_daily: float = 0.0) -> pd.Series:
    """Daily returns of a portfolio with CONSTANT weights (rebalanced daily):
    r_p = sum_i w_i r_i + w_cash r_cash. `weights` are weights of the whole
    portfolio (they sum to 1 - cash_weight)."""
    w = weights.reindex(R.columns).fillna(0.0).astype(float)
    return R @ w + cash_weight * cash_daily


def max_drawdown(values: pd.Series) -> float:
    """Largest peak-to-trough fall of a value (or price) series, as a positive
    fraction."""
    v = values.dropna()
    if len(v) < 2:
        return float("nan")
    return float(-(v / v.cummax() - 1.0).min())


def tracking_error(r_p: pd.Series, r_b: pd.Series, ppy: int = op.PERIODS_PER_YEAR) -> float:
    """Annualised standard deviation of the active return r_p - r_b."""
    d = (r_p - r_b.reindex(r_p.index)).dropna()
    return float(d.std() * np.sqrt(ppy)) if len(d) > 2 else float("nan")


def turnover(w_a: pd.Series, w_b: pd.Series) -> float:
    """Allocation difference 1/2 sum_i |w_a,i - w_b,i| (0 = same, 1 = disjoint)."""
    idx = w_a.index.union(w_b.index)
    return float(0.5 * (w_a.reindex(idx).fillna(0) - w_b.reindex(idx).fillna(0)).abs().sum())


# --- VaR / CVaR -------------------------------------------------------------------------
VAR_METHODS = {"historical": "Historical simulation", "parametric": "Parametric normal"}
HORIZON_METHODS = {"overlapping": "Overlapping historical h-day returns",
                   "sqrt": "1-day figures × √h (approximation)"}
MIN_INDEPENDENT = 50           # below this many non-overlapping periods: warn


@dataclass
class VarResult:
    var: float                  # positive loss, fraction
    cvar: float
    threshold: float            # return at the VaR quantile
    returns: pd.Series          # the h-day (or 1-day) returns used
    n_obs: int
    n_independent: int
    notes: list = field(default_factory=list)


def var_report(r_daily: pd.Series, confidence: float = 0.95, horizon: int = 1,
               method: str = "historical", horizon_method: str = "overlapping") -> VarResult:
    """VaR and CVaR of a daily return series over `horizon` days.

    historical  empirical quantile / tail mean of the returns
    parametric  normal with the sample mean and standard deviation:
                VaR = -(m + z_a s), CVaR = -(m - s phi(z_a) / a)
    horizon     'overlapping': compounded h-day returns over rolling windows
                (consecutive windows share h-1 days, so they are correlated and
                the independent observations are about n/h); 'sqrt': 1-day
                figures x sqrt(h), an approximation (see scale_to_horizon)."""
    from scipy.stats import norm
    r = pd.Series(r_daily).dropna()
    h = int(horizon)
    notes = []
    if h > 1 and horizon_method == "overlapping":
        x = np.exp(np.log1p(r).rolling(h).sum()).dropna() - 1.0
        n_ind = len(r) // h
        if n_ind < MIN_INDEPENDENT:
            notes.append(f"Only about {n_ind} non-overlapping {h}-day periods in the sample "
                         f"(< {MIN_INDEPENDENT}): the {h}-day VaR/CVaR are imprecise.")
    else:
        x, n_ind = r, len(r)
    if len(x) < 2:
        raise ValueError("Not enough returns for VaR / CVaR.")
    a = 1.0 - confidence
    if method == "parametric":
        m, sd = float(x.mean()), float(x.std())
        z = norm.ppf(a)
        q = m + z * sd
        var, cvar = -q, -(m - sd * norm.pdf(z) / a)
    else:
        q = float(x.quantile(a))
        tail = x[x <= q]
        var = -q
        cvar = -float(tail.mean()) if not tail.empty else var
    if h > 1 and horizon_method == "sqrt":
        var, cvar, q = (scale_to_horizon(var, h), scale_to_horizon(cvar, h),
                        -scale_to_horizon(-q, h))
        notes.append("√h scaling is an approximation (exact only for i.i.d. normal returns "
                     "with zero mean).")
    return VarResult(float(var), float(cvar), float(q), x, len(x), int(n_ind), notes)


# --- Stability: other estimation windows ------------------------------------------------
COVER_TOL_DAYS = 31


def window_assets(prices: pd.DataFrame, assets: list, start, end) -> tuple:
    """Assets whose history covers [start, end] (within COVER_TOL_DAYS):
    (kept, {ticker: reason})."""
    kept, out = [], {}
    for t in assets:
        s = prices[t].dropna() if t in prices else pd.Series(dtype=float)
        if s.empty:
            out[t] = "no data"
        elif s.index.min() > pd.Timestamp(start) + pd.Timedelta(days=COVER_TOL_DAYS):
            out[t] = f"starts {s.index.min().date()}"
        elif s.index.max() < pd.Timestamp(end) - pd.Timedelta(days=COVER_TOL_DAYS):
            out[t] = f"ends {s.index.max().date()}"
        else:
            kept.append(t)
    return kept, out


# --- Reproducibility --------------------------------------------------------------------
CALC_VERSION = "3.0"   # 3.0: corrected backtest engine, causal r_f, fingerprint in ns


def fingerprint(R: pd.DataFrame) -> str:
    """SHA-256 of the return panel actually used (dates, tickers, values). Dates
    are hashed as nanoseconds whatever the resolution of the index (the cache
    stores milliseconds, other sources may not): same data, same fingerprint."""
    import hashlib
    h = hashlib.sha256()
    h.update("|".join(map(str, R.columns)).encode())
    h.update(np.asarray(pd.DatetimeIndex(R.index).as_unit("ns").asi8).tobytes())
    h.update(np.ascontiguousarray(R.to_numpy(float)).tobytes())
    return h.hexdigest()[:16]


# --- One entry point for every objective ----------------------------------------------
OBJECTIVES = ["Max Sharpe ratio", "Min volatility", "Target return", "Target volatility",
              "Risk parity"]


def optimize(mu: pd.Series, sigma: pd.DataFrame, rf: float, cons: op.Constraints,
             objective: str, target: float | None = None, budgets: dict | None = None,
             cash: float = 0.0, betas: pd.Series | None = None, warm=None,
             starts: int | None = None):
    """Weights of the RISKY portfolio (sum 100%) for `objective`.

    Portfolio-level limits and targets refer to the COMBINED allocation
    (1 - cash) risky + cash at r_f: max volatility, min expected return, beta
    range and the Target return / Target volatility are translated into limits
    on the risky part (optimizer.risky_constraints_for_cash). Weight bounds,
    groups, gross exposure and sum w = 100% apply to the risky portfolio.
    warm: weights (Series) tried first as a starting point (e.g. the previous
    rebalance); starts: random starting points per solve (fewer = faster).
    Returns (weights Series, SolveStatus, MeanVariance)."""
    rc = op.risky_constraints_for_cash(cons, cash, rf)
    mv = op.MeanVariance(mu, sigma, rf=rf, cons=rc, betas=betas)
    if starts is not None:
        mv.n_starts = int(starts)
    if warm is not None:
        w0 = pd.Series(warm, dtype=float).reindex(mu.index).fillna(0.0)
        if w0.sum() > 0:
            mv.warm = [(w0 / w0.sum()).to_numpy()]
    k = 1.0 - cash
    if objective == "Max Sharpe ratio":
        w = mv.max_sharpe()
    elif objective == "Min volatility":
        w = mv.min_volatility()
    elif objective == "Target return":
        w = mv.target_return((float(target) - cash * rf) / k)
    elif objective == "Target volatility":
        w = mv.target_volatility(float(target) / k)
    elif objective == "Risk parity":
        w = mv.risk_parity(budgets)
    else:
        raise ValueError(f"Unknown objective {objective}")
    return mv.as_series(w), mv.last_status, mv


def combined_metrics(w: pd.Series, mu: pd.Series, sigma: pd.DataFrame, rf: float,
                     cash: float = 0.0, betas: pd.Series | None = None) -> dict:
    """Expected return, volatility, Sharpe and beta of (1 - cash) w + cash at r_f."""
    w = w.reindex(mu.index).fillna(0.0)
    k = 1.0 - cash
    r_r = float(mu @ w)
    v_r = float(np.sqrt(max(w @ sigma.loc[mu.index, mu.index] @ w, 0.0)))
    ret, vol = k * r_r + cash * rf, k * v_r
    return {"Expected return": ret, "Volatility": vol,
            "Sharpe ratio": (ret - rf) / vol if vol > 0 else float("nan"),
            "Beta": None if betas is None else k * float(betas.reindex(mu.index) @ w)}



# --- Weekly returns -------------------------------------------------------------------------
MIN_OBS_WEEKLY = 52


def weekly_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Weekly linear returns from prices observed on COMMON dates (every column
    has a price on every row: the output of prepare_panel / a window with
    dropna). Rule:
      * week = calendar week ending on Friday (W-FRI);
      * the endpoint of a week is its LAST common date (Thursday when Friday is
        a holiday); a week without any common date is skipped, so the next
        return spans two weeks (rare);
      * the last week is kept only if it is complete, i.e. its last date is a
        Friday; otherwise it is dropped (a partial week would be a shorter
        return). Only dates up to the last row are ever used.
    Asset and benchmark returns built from the same frame share the endpoints."""
    p = prices.dropna(how="any").sort_index()
    if p.empty:
        return p
    ends = p.groupby(p.index.to_period("W-FRI")).tail(1)
    if ends.index[-1].weekday() != 4:          # incomplete last week
        ends = ends.iloc[:-1]
    return ends.pct_change(fill_method=None).dropna(how="any")
