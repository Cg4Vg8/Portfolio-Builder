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

def _exponential_probabilities(n, decay=0.99):
    if n<1:
        raise ValueError("At least one observation required.")
    if not 0 < decay < 1:
        raise ValueError("Decay must be between 0 and 1.")
    ages = np.arange(n-1, -1, -1)
    raw_probabilities = decay**ages
    return raw_probabilities/raw_probabilities.sum()


def var_report(r_daily: pd.Series, confidence: float = 0.95, horizon: int = 1,
               method: str = "historical", horizon_method: str = "overlapping", decay: float =0.99) -> VarResult:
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
    elif method == "historical":
        q = float(x.quantile(a))
        # Empirical expected shortfall integrates exactly alpha of the sample.
        ordered = np.sort(x.to_numpy())
        mass = a * len(ordered)
        whole = int(mass)
        boundary = (mass - whole) * ordered[whole]
        var = -q
        cvar = -float((ordered[:whole].sum() + boundary) / mass)
    elif method == "ewhs":
        if horizon !=1:
            raise ValueError("EWHS currently supports only 1-day horizon")
        x = x.sort_index()
        probabilities = _exponential_probabilities(len(x), decay)
        losses = -x.to_numpy()
        order = np.argsort(losses)
        sorted_losses = losses[order]
        sorted_probabilities = probabilities[order]
        cumulative = np.cumsum(sorted_probabilities)
        cumulative[-1] = 1.0
        k = np.searchsorted(cumulative, confidence, side="left")
        var = float(sorted_losses[k])
        q = -var
        excess_losses = np.maximum(sorted_losses - var,  0)
        cvar = float(var + np.sum(sorted_probabilities * excess_losses)/a)
    else:
        raise ValueError(f"Unkown VaR method: {method}")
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


def position_risk_contributions(asset_returns, weights, periods_per_year=252):
    weights = pd.Series(weights, dtype=float)
    returns = pd.DataFrame(asset_returns, dtype=float)
    if weights.empty:
        raise ValueError("Provide at least one portfolio weight.")
    if not weights.index.is_unique or not returns.columns.is_unique:
        raise ValueError("Asset names must be unique.")
    missing = weights.index.difference(returns.columns)
    if len(missing) > 0:
        raise ValueError(f"Missing returns for: { missing.tolist()}")
    returns = returns.loc[:, weights.index].dropna()
    if len(returns) < 2:
        raise ValueError("Need at least two complete return observatuions.")
    if(not np.isfinite(weights.to_numpy()).all()
       or not np.isfinite(returns.to_numpy()). all()):
        raise ValueError("Weights and returns must be finite numbers.")
    if not np.isfinite(periods_per_year) or periods_per_year <= 0:
        raise ValueError("Periods per year must be a positive finite number.")
    annual_covariance = returns.cov() * periods_per_year
    covariance_with_portfolio = annual_covariance.dot(weights)
    portfolio_variance = float(weights.dot(covariance_with_portfolio))
    if portfolio_variance <= 0:
        raise ValueError("Riks contributions require positive portfolio variance.")
    portfolio_volatility = float(np.sqrt(portfolio_variance))
    marginal_contributions = (covariance_with_portfolio/portfolio_volatility)
    position_contributions = weights * marginal_contributions
    risk_shares = position_contributions/portfolio_volatility
    contributions = pd.DataFrame({
        "Weight": weights,
        "Marginal contribution": marginal_contributions,
        "Volatility contribution": position_contributions,
        "Risk share": risk_shares
    })
    return portfolio_volatility, contributions

def portfolio_market_risk(r_daily, benchmark_returns, periods_per_year=252):
    paired = pd.concat({
        "Portfolio": pd.Series(r_daily, dtype=float),
        "Benchmark": pd.Series(benchmark_returns, dtype=float)
    }, axis=1, join="inner").dropna().sort_index()
    if not isinstance(paired.index, pd.DatetimeIndex):
        raise ValueError("Returns must have a DatetimeIndex.")
    if not paired.index.is_unique:
        raise ValueError("Return dates must be unique.")
    if len(paired) < 3:
        raise ValueError("Need at lease three paired return observations.")
    if not np.isfinite(paired.to_numpy()).all():
        raise ValueError("Portfolio and benchmark returns must be finite.")
    benchmark_variance = paired["Benchmark"].var(ddof=1)
    if paired["Benchmark"].nunique() == 1 or benchmark_variance <= 0:
        raise ValueError("Benchmark returns must have positive variance.")
    beta = float(paired["Portfolio"].cov(paired["Benchmark"])/benchmark_variance)
    intercept = float(paired["Portfolio"].mean() - beta * paired["Benchmark"].mean())
    fitted_returns = intercept + beta *paired["Benchmark"]
    residuals = paired["Portfolio"]- fitted_returns
    if not np.isfinite(periods_per_year) or periods_per_year <= 0:
        raise ValueError("Periods per year must be positive and finite.")
    portfolio = paired["Portfolio"]
    residual_ss = (residuals ** 2).sum()
    tolal_ss = ((portfolio-portfolio.mean()) ** 2).sum()
    if portfolio.nunique() == 1:
        r_squared = np.nan
    else:
        r_squared = 1 - residual_ss/tolal_ss
    daily_residual_vol = np.sqrt(residual_ss/(len(paired)-2))
    annual_residual_vol = daily_residual_vol * np.sqrt(periods_per_year)
    summary = pd.Series({
        "Portfolio beta": beta,
        "Daily intercept": intercept,
        "R-squared": r_squared,
        "Annualised residual volatility": annual_residual_vol
    })
    daily = paired.assign(Fitted=fitted_returns, Residual=residuals)
    return summary, daily

def drawdown_report(r_daily):
    returns = pd.Series(r_daily, dtype=float).dropna().sort_index()
    if not isinstance(returns.index, pd.DatetimeIndex) or not returns.index.is_unique:
        raise ValueError("Daily returns must haave unique dates.")
    if returns.empty or not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Provide at lease one observation and only finite returns.")
    if (returns.iloc[:-1] <= -1).any():
        raise ValueError("Return history continues after the portfolio exhausted its capital.")
    wealth = (1+returns).cumprod()
    running_peak = wealth.cummax().clip(lower=1)
    drawdown = 1- wealth/running_peak 
    drawdown = drawdown.mask(drawdown , 1e-12, 0)
    current_drawdown = float(drawdown.iloc[-1])
    maximum_drawdown = float(drawdown.max())
    days_underwater = 0
    for value in drawdown.iloc[::-1]:
        if value == 0:
             break
        days_underwater += 1
    return pd.Series({
        "Current drawdown": current_drawdown,
        "Maximum drawdown": maximum_drawdown,
        "Time underwater (trading days)": days_underwater
    })

def currency_exposure(weights, asset_currencies):
    weights = pd.Series(weights, dtype=float)
    currencies = pd.Series(asset_currencies, dtype="string")
    if weights.empty or not np.isfinite(weights.to_numpy()).all():
        raise ValueError("Provide at least one weight and only finite values.")
    if not weights.index.is_unique or not currencies.index.is_unique:
        raise ValueError("Asset names must be unique.")
    currencies = currencies.reindex(weights.index).str.strip().str.upper()
    missing = currencies.isna() | currencies.eq("")
    if missing.any():
        raise ValueError(f"Missing currency for: {weights.index[missing].tolist()}")
    positions = pd.DataFrame({"Weight": weights, "Currency": currencies})
    return positions
    positions["Long"] = positions["Weight"].clip(lower=0)
    positions["Short"] = (-positions["Weights"]).clip(lower=0)
    exposure = positions.groupby("Currency")[["Long", "Short"]].sum()
    exposure["Gross"] = exposure["Long"] + exposure["Short"]
    exposure["Net"] = exposure["Long"] - exposure["Short"]
    return exposure 

def compare_fx_volatility(local_returns, weights, asset_currencies, fx_returns,
                          base_currency="EUR", periods_per_year=252):
    weights = pd.Series(weights, dtype=float)
    local_returns = pd.DataFrame(local_returns, dtype=float)
    if not weights.index.is_unique or not local_returns.columns.is_unique:
        raise ValueError("Asset names must be unique.")
    if not local_returns.index.is_unique:
        raise ValueError("Asset return dates must be unique.")
    local_returns = local_returns.loc[:, weights.index].sort_index().dropna()
    portfolio_no_fx = local_returns.dot(weights)
    currencies = pd.Series(asset_currencies, dtype="string")
    currencies = currencies.reindex(weights.index).str.strip().str.upper()
    if currencies.isna().any() or currencies.eq("").any():
        raise ValueError("Every portfolio asset needs a currency.")
    fx_returns = pd.DataFrame(fx_returns, dtype=float)
    if not fx_returns.index.is_unique or not fx_returns.columns.is_unique:
        raise ValueError("FC dates and currency columns must be unique.")
    base_returns = local_returns.copy()
    for asset in weights.index:
        currency = currencies.loc[asset]
        if currency != base_currency:
            if currency not in fx_returns.columns:
                raise ValueError(f"Missing FX returns for {currency}.")
            fx = fx_returns[currency].reindex(local_returns.index)
            base_returns[asset] = ((1 + local_returns[asset]) * (1 + fx) - 1)
    portfolio_with_fx = base_returns.dot(weights)
    paired = pd.concat({
        "Without FX": portfolio_no_fx,
        "With FX": portfolio_with_fx
    }, axis=1).dropna()
    if len(paired)<2:
        raise ValueError("Need at least two complete paired observations.")
    if not np.isfinite(paired.to_numpy()).all():
        raise ValueError("Portfolio returns must be finite.")
    if not np.isfinite(periods_per_year) or periods_per_year <=0:
        raise ValueError("Periods per year must be positive and finite.")
    volatilities = paired.std(ddof=1) * np.sqrt(periods_per_year)
    summary = pd.Series({
        "Annualised volatility withou FX": volatilities["Without FX"],
        "Annualised volatility with FX": volatilities["With FX"],
        "Volatility difference": (volatilities["With FX"]-volatilities["Wihtout FX"])
    })
    return summary, paired

def return_distribution_report(r_daily):
    returns = pd.Series(r_daily, dtype=float).dropna()
    if len(returns)<4:
        raise ValueError("Need at least four return observations.")
    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Returns must be finite numbers.")
    if returns.nunique() == 1:
        raise ValueError("Skewness and excess kurtosis require variation in returns.")
    skewness = float(returns.skew())
    excess_kurtosis = float(returns.kurt())
    return pd.Series({
        "Return skewness": skewness,
        "Return excess kurtosis": excess_kurtosis
    })
    
