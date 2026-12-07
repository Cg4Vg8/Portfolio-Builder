"""
VaR and CVaR of the selected portfolio (Markowitz tab).

The standard normal comes from the standard library (statistics.NormalDist),
so this module needs no SciPy import.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np
import pandas as pd

_N = NormalDist()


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


def horizon_returns(r: pd.Series, h: int) -> pd.Series:
    """Compounded h-day returns over rolling windows (labelled by their last
    day) of daily returns of a portfolio rebalanced daily.

    A day with r <= -100% ends the window: the portfolio is insolvent (r = -1:
    the whole capital is lost; r < -1, possible with short positions or
    leverage: net worth is negative, a residual obligation of |1 + r| times
    the capital). Nothing is compounded after it — the window's return is the
    cumulative return on that day — so a later gain never "recovers" a
    bankrupt portfolio, and the window is never dropped, clipped or set to 0.
    Windows without such a day: exp(sum log(1 + r)) - 1, as before."""
    r = pd.Series(r, dtype=float)
    h = int(h)
    if h <= 1:
        return r.copy()
    if len(r) < h:
        return r.iloc[:0].copy()
    g = 1.0 + r.to_numpy()
    solvent = pd.Series(np.log1p(r.where(g > 0)), index=r.index).rolling(h).sum()
    out = (np.exp(solvent) - 1.0).iloc[h - 1:].to_numpy().copy()
    bad = np.flatnonzero(g <= 0)
    if bad.size:
        win = np.lib.stride_tricks.sliding_window_view(g, h)            # (n - h + 1, h)
        hit = (win <= 0)
        rows = np.flatnonzero(hit.any(axis=1))
        for i in rows:
            k = int(np.argmax(hit[i]))                                  # first insolvent day
            out[i] = float(np.prod(win[i, :k + 1])) - 1.0
    return pd.Series(out, index=r.index[h - 1:])


def var_report(r_daily: pd.Series, confidence: float = 0.95, horizon: int = 1,
               method: str = "historical", horizon_method: str = "overlapping") -> VarResult:
    """VaR and CVaR of a daily return series over `horizon` days.

    Sign convention: VaR and CVaR are losses as positive fractions of the
    capital (0.05 = 5%), threshold = -VaR is the return at the quantile, and
    CVaR >= VaR. A value above 1 is a loss larger than the capital (short
    positions, leverage): negative net worth; exactly 1 is a total loss.

    historical  linear sample quantile / mean over the worst exact tail mass
    parametric  normal with the sample mean and standard deviation:
                VaR = -(m + z_a s), CVaR = -(m - s phi(z_a) / a)
    horizon     'overlapping': compounded h-day returns over rolling windows
                (horizon_returns: insolvency stops the compounding; consecutive
                windows share h-1 days, so they are correlated and the
                independent observations are about n/h); 'sqrt': 1-day figures
                x sqrt(h), an approximation (see scale_to_horizon).
    Missing returns (NaN) are dropped; an infinite return is an error, never
    ignored."""
    if not 0.5 <= float(confidence) < 1.0:
        raise ValueError("Confidence level must be between 50% and 100%.")
    r = pd.Series(r_daily, dtype=float).dropna()
    if not np.isfinite(r.to_numpy()).all():
        raise ValueError("The portfolio has non-finite daily returns (inf): VaR / CVaR not "
                         "computed. Check the price histories.")
    h = int(horizon)
    if h < 1:
        raise ValueError("The horizon must be at least 1 day.")
    notes = []
    if h > 1 and horizon_method == "overlapping":
        x = horizon_returns(r, h)
        n_ind = len(r) // h
        if 2 <= len(x) and n_ind < MIN_INDEPENDENT:
            notes.append(f"Only about {n_ind} non-overlapping {h}-day periods in the sample "
                         f"(< {MIN_INDEPENDENT}): the {h}-day VaR/CVaR are imprecise.")
    else:
        x, n_ind = r, len(r)
    if len(x) < 2:
        raise ValueError(f"Not enough returns for VaR / CVaR ({len(r)} daily returns, "
                         f"{len(x)} {h}-day returns).")
    a = 1.0 - confidence
    if method == "parametric":
        m, sd = float(x.mean()), float(x.std())
        z = _N.inv_cdf(a)
        q = m + z * sd
        var, cvar = -q, -(m - sd * _N.pdf(z) / a)
    else:
        q = float(x.quantile(a))
        # Empirical expected shortfall integrates exactly alpha of the sample.
        ordered = np.sort(x.to_numpy())
        mass = a * len(ordered)
        whole = int(mass)
        boundary = (mass - whole) * ordered[whole]
        var = -q
        cvar = -float((ordered[:whole].sum() + boundary) / mass)
    if h > 1 and horizon_method == "sqrt":
        var, cvar, q = (scale_to_horizon(var, h), scale_to_horizon(cvar, h),
                        -scale_to_horizon(-q, h))
        notes.append("√h scaling is an approximation (exact only for i.i.d. normal returns "
                     "with zero mean).")
    worst = float(x.min())
    if worst < -1.0 or cvar > 1.0 + 1e-12:
        notes.append(f"Losses larger than the capital in the sample (worst {worst:.1%}"
                     f"{'' if h == 1 else f' over {h} days'}): negative net worth — after "
                     "losing the whole capital a residual obligation remains (short "
                     "positions or leverage). Such a period is not compounded further.")
    elif worst <= -1.0:
        notes.append("A period in the sample loses the whole capital (-100%): the "
                     "portfolio is insolvent there; it is not compounded further.")
    if method == "parametric" and worst <= -1.0:
        notes.append("The normal model ignores the bound at -100% and the insolvency in "
                     "the sample: prefer historical simulation here.")
    return VarResult(float(var), float(cvar), float(q), x, len(x), int(n_ind), notes)
