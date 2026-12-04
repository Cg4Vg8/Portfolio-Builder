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
        z = _N.inv_cdf(a)
        q = m + z * sd
        var, cvar = -q, -(m - sd * _N.pdf(z) / a)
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
