"""
Estimators of the expected returns mu and of the covariance matrix Sigma from a
T x n panel R of daily linear returns (rows = dates, oldest first). Every result
is annualised with PERIODS_PER_YEAR (252): mu x 252, Sigma x 252.

Expected returns (always from DAILY returns, x 252)
  historical   mu_hat = 1'R / T                       (arithmetic sample mean)
  ewma         mu_hat = sum_t a_t r_t, a_t proportional to 0.5^((T-1-t)/h)
               (exponential weights, half-life h days, newest weighted most)
  bayes_stein  Jorion (1986) Bayes-Stein shrinkage of the sample means towards
               the mean of the minimum-variance portfolio:
                 mu0 = 1'S^-1 mu_hat / 1'S^-1 1        (target, per period)
                 lam = (n + 2) / ((mu_hat - mu0 1)' S^-1 (mu_hat - mu0 1))
                       with S = sample covariance x (T - 1) / (T - n - 2)
                 w   = lam / (T + lam)                 (intensity, in [0, 1])
                 mu_BS = (1 - w) mu_hat + w mu0 1
               needs T > n + 2 (daily returns of the same window; S is the
               daily sample covariance whatever Sigma estimator is chosen)
  shrink       linear shrinkage with a fixed intensity lam_user in [0, 1]
               towards the cross-sectional average of the sample means:
                 mu = (1 - lam_user) mu_hat + lam_user mean(mu_hat) 1
Covariance (from daily returns x 252, or WEEKLY returns x 52 - see
portfolio.weekly_returns; with weekly data the EWMA half-life is converted
from trading days to weeks, h / 5)
  sample       Sigma_hat = Y'Y / (T - 1), Y = R - 1 mu_hat'
  ledoit_wolf  delta F + (1 - delta) S: Ledoit & Wolf (2004) shrinkage towards
               the constant-correlation matrix F, delta estimated from the data
  ewma         sum_t a_t (r_t - m)(r_t - m)' with the same exponential weights

mu is an annualised ARITHMETIC in-sample mean: an estimate from the past, not a
forecast, and not comparable with a realised CAGR.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PERIODS_PER_YEAR = 252
MEAN_METHODS = {"historical": "Historical mean", "ewma": "Exponentially weighted mean",
                "bayes_stein": "Bayes-Stein shrinkage (Jorion)",
                "shrink": "Linear shrinkage to the average mean"}
FREQ_PPY = {"daily": 252, "weekly": 52}
COV_METHODS = {"sample": "Sample covariance", "ledoit_wolf": "Ledoit-Wolf shrinkage",
               "ewma": "EWMA covariance"}
DEFAULT_HALF_LIFE = 126        # trading days (~6 months)


def ewma_weights(T: int, half_life: float) -> np.ndarray:
    """Weights a_t (t = 0 oldest .. T-1 newest) proportional to 0.5^((T-1-t)/h),
    summing to 1."""
    if half_life <= 0:
        raise ValueError("The half-life must be positive.")
    a = 0.5 ** ((T - 1 - np.arange(T)) / float(half_life))
    return a / a.sum()


def historical_mean(R: pd.DataFrame, ppy: int = PERIODS_PER_YEAR) -> pd.Series:
    return R.mean() * ppy


def ewma_mean(R: pd.DataFrame, half_life: float = DEFAULT_HALF_LIFE,
              ppy: int = PERIODS_PER_YEAR) -> pd.Series:
    a = ewma_weights(len(R), half_life)
    return pd.Series(a @ R.to_numpy(float), index=R.columns) * ppy


def sample_cov(R: pd.DataFrame, ppy: int = PERIODS_PER_YEAR) -> pd.DataFrame:
    Y = R - R.mean()
    return (Y.T @ Y) / (len(R) - 1) * ppy


def ewma_cov(R: pd.DataFrame, half_life: float = DEFAULT_HALF_LIFE,
             ppy: int = PERIODS_PER_YEAR) -> pd.DataFrame:
    X = R.to_numpy(float)
    a = ewma_weights(len(R), half_life)
    Y = X - a @ X
    S = (Y * a[:, None]).T @ Y
    return pd.DataFrame(S * ppy, index=R.columns, columns=R.columns)


def ledoit_wolf_cc(R: pd.DataFrame, ppy: int = PERIODS_PER_YEAR):
    """Ledoit & Wolf (2004), 'Honey, I shrunk the sample covariance matrix':
    shrinkage of the sample covariance S (divided by T) towards the
    constant-correlation target F (f_ii = s_ii, f_ij = r_bar sqrt(s_ii s_jj)).
    Returns (annualised shrunk covariance, shrinkage intensity delta in [0, 1]).
    The diagonal (variances) is unchanged by construction."""
    X = R.to_numpy(float)
    T, n = X.shape
    X = X - X.mean(axis=0)
    S = X.T @ X / T
    var = np.diag(S).copy()
    sd = np.sqrt(var)
    if n < 2 or (sd <= 0).any():
        return pd.DataFrame(S * ppy, index=R.columns, columns=R.columns), 0.0
    corr = S / np.outer(sd, sd)
    r_bar = (corr.sum() - n) / (n * (n - 1))
    F = r_bar * np.outer(sd, sd)
    np.fill_diagonal(F, var)
    # pi: sum of asymptotic variances of the entries of S
    Y2 = X ** 2
    pi_mat = Y2.T @ Y2 / T - S ** 2
    pi_hat = pi_mat.sum()
    # rho: sum of asymptotic covariances between the entries of F and S
    # theta[i, j] = theta_ii,ij = (1/T) sum_t (x_it^2 - s_ii)(x_it x_jt - s_ij); summing
    # r_bar (s_jj/s_ii)^(1/2) theta[i, j] over ordered pairs i != j covers both halves
    # of the formula's (r_bar/2)(...) term (as in the authors' covCor.m)
    theta = ((X ** 3).T @ X) / T - var[:, None] * S
    rho_off = r_bar * (np.outer(1 / sd, sd) * theta)
    np.fill_diagonal(rho_off, 0.0)
    rho_hat = np.trace(pi_mat) + rho_off.sum()
    gamma_hat = ((F - S) ** 2).sum()
    kappa = (pi_hat - rho_hat) / gamma_hat if gamma_hat > 0 else 0.0
    delta = float(max(0.0, min(1.0, kappa / T)))
    shrunk = delta * F + (1 - delta) * S
    return pd.DataFrame(shrunk * ppy, index=R.columns, columns=R.columns), delta


def bayes_stein_mean(R: pd.DataFrame, ppy: int = PERIODS_PER_YEAR):
    """Jorion (1986) Bayes-Stein means (see the module docstring).
    Returns (annualised means, target mu0 annualised, intensity w)."""
    X = R.to_numpy(float)
    T, n = X.shape
    if T <= n + 2:
        raise ValueError(f"Bayes-Stein needs more observations than assets + 2 "
                         f"(T = {T}, n = {n}).")
    m = X.mean(axis=0)
    S = np.cov(X, rowvar=False, ddof=1) * (T - 1) / (T - n - 2)
    one = np.ones(n)
    Si1, Sim = np.linalg.solve(S, one), np.linalg.solve(S, m)
    mu0 = float(one @ Sim / (one @ Si1))
    d = m - mu0
    q = float(d @ np.linalg.solve(S, d))
    lam = (n + 2) / q if q > 0 else np.inf
    w = 1.0 if not np.isfinite(lam) else float(lam / (T + lam))
    mu = (1 - w) * m + w * mu0
    return pd.Series(mu * ppy, index=R.columns), mu0 * ppy, w


def linear_shrink_mean(R: pd.DataFrame, intensity: float, ppy: int = PERIODS_PER_YEAR):
    """(1 - lam) mu_hat + lam mean(mu_hat). Returns (means, target, lam)."""
    lam = float(intensity)
    if not 0.0 <= lam <= 1.0:
        raise ValueError("The shrinkage intensity must be between 0 and 1.")
    m = R.mean() * ppy
    target = float(m.mean())
    return (1 - lam) * m + lam * target, target, lam


@dataclass
class Estimates:
    mu: pd.Series
    sigma: pd.DataFrame
    mean_method: str
    cov_method: str
    half_life: float | None = None
    shrinkage: float | None = None      # Ledoit-Wolf delta
    cov_freq: str = "daily"
    mean_target: float | None = None    # shrinkage target (annualised)
    mean_target_name: str | None = None
    mean_intensity: float | None = None  # effective shrinkage intensity of mu
    n_obs_mu: int = 0
    n_obs_cov: int = 0

    def describe(self) -> str:
        m = MEAN_METHODS[self.mean_method]
        if self.mean_intensity is not None:
            m += (f" (target: {self.mean_target_name} {self.mean_target:.2%} p.a., "
                  f"intensity {self.mean_intensity:.2f})")
        c = COV_METHODS[self.cov_method]
        if self.mean_method == "ewma" or self.cov_method == "ewma":
            hl = f" (half-life {self.half_life:g} trading days)"
        else:
            hl = ""
        sh = f", shrinkage δ = {self.shrinkage:.2f}" if self.shrinkage is not None else ""
        return (f"μ: {m}, daily data ×252 (T = {self.n_obs_mu}) · Σ: {c}{sh}, "
                f"{self.cov_freq} data ×{FREQ_PPY[self.cov_freq]} (T = {self.n_obs_cov}){hl}")


def estimate(R: pd.DataFrame, mean_method: str = "historical", cov_method: str = "sample",
             half_life: float = DEFAULT_HALF_LIFE, R_cov: pd.DataFrame | None = None,
             cov_freq: str = "daily", shrink: float = 0.5) -> Estimates:
    """mu from the DAILY panel R; Sigma from R_cov (default R) at frequency
    cov_freq ('daily' x252 or 'weekly' x52). `shrink` is the intensity of the
    'shrink' mean method. Only the data passed in is used (the caller passes the
    training window only)."""
    if mean_method not in MEAN_METHODS or cov_method not in COV_METHODS:
        raise ValueError(f"Unknown method: {mean_method} / {cov_method}.")
    if cov_freq not in FREQ_PPY:
        raise ValueError(f"Unknown frequency {cov_freq}.")
    target = target_name = intensity = None
    if mean_method == "ewma":
        mu = ewma_mean(R, half_life)
    elif mean_method == "bayes_stein":
        mu, target, intensity = bayes_stein_mean(R)
        target_name = "minimum-variance portfolio mean"
    elif mean_method == "shrink":
        mu, target, intensity = linear_shrink_mean(R, shrink)
        target_name = "average of the asset means"
    else:
        mu = historical_mean(R)
    Rc = R if R_cov is None else R_cov
    ppy_c = FREQ_PPY[cov_freq]
    hl_c = half_life / 5.0 if cov_freq == "weekly" else half_life
    delta = None
    if cov_method == "ledoit_wolf":
        sigma, delta = ledoit_wolf_cc(Rc, ppy_c)
    elif cov_method == "ewma":
        sigma = ewma_cov(Rc, hl_c, ppy_c)
    else:
        sigma = sample_cov(Rc, ppy_c)
    sigma = sigma.loc[mu.index, mu.index]
    uses_hl = "ewma" in (mean_method, cov_method)
    return Estimates(mu, sigma, mean_method, cov_method, half_life if uses_hl else None, delta,
                     cov_freq, target, target_name, intensity, len(R), len(Rc))
