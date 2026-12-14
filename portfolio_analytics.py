"""
Analytics of a chosen portfolio, computed exactly from what the optimiser used:
how the risk splits among the titles (Euler decomposition of the volatility),
the correlations implied by the estimated covariance, and the growth and
drawdown of the weights over the sample (in-sample, compared with 1/n).
Plain numpy / pandas: a few milliseconds for hundreds of titles.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

EPS = 1e-12


def risk_contributions(weights: pd.Series, sigma: pd.DataFrame) -> pd.DataFrame:
    """Contribution of each title to the portfolio volatility σp = √(w'Σw):
    RC_i = w_i (Σw)_i / σp, so that Σ RC_i = σp exactly (Euler). Columns:
    Weight (w_i, share of the capital), Risk contribution (RC_i, in volatility
    units) and Share of risk (RC_i / σp, sums to 1; negative = the title
    lowers the risk). Titles with zero weight are left out; empty when the
    portfolio has no risk (only the risk-free asset)."""
    w = weights.reindex(sigma.index).fillna(0.0).to_numpy(float)
    S = sigma.to_numpy(float)
    m = S @ w
    var = float(w @ m)
    cols = ["Ticker", "Weight", "Risk contribution", "Share of risk"]
    if not np.isfinite(var) or var <= EPS:
        return pd.DataFrame(columns=cols)
    vol = np.sqrt(var)
    rc = w * m / vol
    out = pd.DataFrame({"Ticker": sigma.index, "Weight": w, "Risk contribution": rc,
                        "Share of risk": rc / vol})
    out = out[np.abs(out["Weight"]) > 1e-9]
    return out.sort_values("Share of risk", ascending=False, kind="stable").reset_index(drop=True)


def implied_correlation(sigma: pd.DataFrame) -> pd.DataFrame:
    """Correlation matrix of the covariance Σ the optimiser used:
    ρ_ij = Σ_ij / (σ_i σ_j); 1 on the diagonal."""
    S = sigma.to_numpy(float)
    d = np.sqrt(np.clip(np.diag(S), 0.0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = S / np.outer(d, d)
    rho = np.clip(np.nan_to_num(rho, nan=0.0), -1.0, 1.0)
    np.fill_diagonal(rho, 1.0)
    return pd.DataFrame(rho, index=sigma.index, columns=sigma.columns)


def diversification_ratio(weights: pd.Series, sigma: pd.DataFrame) -> float:
    """Σ|w_i|σ_i / σp: 1 = no diversification benefit (all perfectly
    correlated); higher = the correlations cut more of the risk. nan without
    risk."""
    w = weights.reindex(sigma.index).fillna(0.0).to_numpy(float)
    S = sigma.to_numpy(float)
    var = float(w @ S @ w)
    if var <= EPS:
        return float("nan")
    return float(np.abs(w) @ np.sqrt(np.clip(np.diag(S), 0.0, None)) / np.sqrt(var))


def effective_titles(weights: pd.Series) -> float:
    """Effective number of titles 1 / Σ w_i² of the risky weights rescaled to
    sum |w| = 1 (n for 1/n, 1 for a single title)."""
    w = np.abs(weights.to_numpy(float))
    s = w.sum()
    return float(1.0 / np.square(w / s).sum()) if s > EPS else float("nan")


@dataclass
class Track:
    curves: pd.DataFrame        # Date, Series, Growth (1 = start), Drawdown (≤ 0)
    stats: pd.DataFrame         # one row per series: realised figures
    start: pd.Timestamp         # the date before the first return (value 1)


def track_record(returns: dict, start) -> Track:
    """Growth of 1 and drawdown of each daily return series (`returns`:
    {label: Series on the same dates}), starting at 1 on `start`, the date
    before the first return. Realised figures per series: total return,
    annualised return (geometric, over the calendar span), annualised
    volatility (daily × √252), maximum drawdown with its peak and trough dates; worst day."""
    frames, stats = [], []
    start = pd.Timestamp(start)
    for label, r in returns.items():
        r = r.astype(float)
        g = (1.0 + r).cumprod()
        g = pd.concat([pd.Series([1.0], index=[start]), g])
        dd = g / g.cummax() - 1.0
        frames.append(pd.DataFrame({"Date": g.index, "Series": label, "Growth": g.to_numpy(),
                                    "Drawdown": dd.to_numpy()}))
        years = max((g.index[-1] - start).days / 365.25, EPS)
        trough = dd.idxmin()
        peak = g.loc[:trough].idxmax()
        stats.append({"Series": label,
                      "Annualised return": g.iloc[-1] ** (1.0 / years) - 1.0
                      if g.iloc[-1] > 0 else float("nan"),
                      "Annualised volatility": float(r.std(ddof=1)) * np.sqrt(252),
                      "Max drawdown": float(dd.min()),
                      "Total return": g.iloc[-1] - 1.0,
                      "Peak": peak.date() if dd.min() < 0 else None,
                      "Trough": trough.date() if dd.min() < 0 else None,
                      "Worst day": float(r.min())})
    return Track(pd.concat(frames, ignore_index=True), pd.DataFrame(stats), start)
