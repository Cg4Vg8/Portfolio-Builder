"""Optional Markowitz estimators, using only NumPy and pandas.

Covariance shrinkage  Σ̂ = δ F + (1 − δ) S  with S the sample covariance
(denominator T) and the intensity δ ∈ [0, 1] estimated from the data (the
optimal asymptotic intensity of Ledoit and Wolf). Three targets F:

  * scaled identity   (Ledoit & Wolf 2004, "A well-conditioned estimator for
                       large-dimensional covariance matrices")      ledoit_wolf
  * constant correlation (Ledoit & Wolf 2004, "Honey, I shrunk the sample
                       covariance matrix"): sample variances, every correlation
                       equal to the average sample correlation       ledoit_wolf_constant_correlation
  * single index      (Ledoit & Wolf 2003, "Improved estimation of the
                       covariance matrix of stock returns with an application
                       to portfolio selection"): σ_ij = β_i β_j σ_m², sample
                       variances on the diagonal; the market is the equally
                       weighted average of the titles, as in the authors' code
                       (covMarket)                                   ledoit_wolf_single_index

Benninga & Mofkadi (Financial Modeling, 5th ed., ch. 12) present the
single-index and constant-correlation models and shrinkage as alternatives to
the sample covariance; here the intensity is estimated, not chosen by hand.
"""
import numpy as np
import pandas as pd

from capm_settings import (  # noqa: F401
    LEDOIT_WOLF,
    LW_CONSTANT_CORRELATION,
    LW_SINGLE_INDEX,
    SAMPLE,
)


def _centred(R: pd.DataFrame):
    X = R.to_numpy(dtype=float)
    t, n = X.shape
    if t < 2 or n < 1 or not np.isfinite(X).all():
        raise ValueError("Ledoit–Wolf requires finite returns and at least two observations.")
    return X - X.mean(axis=0), t, n


def _frame(cov, R, annualization):
    cov = cov * annualization
    if not np.isfinite(cov).all():
        raise ValueError("Non-finite Ledoit–Wolf covariance.")
    return pd.DataFrame(cov, index=R.columns, columns=R.columns)


def ledoit_wolf(R: pd.DataFrame, annualization=252):
    """Scaled-identity Ledoit–Wolf (2004), MLE covariance (denominator T).

    Return annualized covariance and estimated shrinkage intensity. The sum
    of squared row norms avoids a T x n x n intermediate array.
    """
    X, t, n = _centred(R)
    # Scale for numerical stability; shrinkage intensity is scale invariant.
    scale = float(np.max(np.abs(X)))
    if scale == 0:
        return pd.DataFrame(0., index=R.columns, columns=R.columns), 0.
    X /= scale
    S = X.T @ X / t
    target = np.eye(n) * np.trace(S) / n
    delta = np.sum((S - target)**2)
    norm2 = np.einsum('ij,ij->i', X, X)
    beta = (np.mean(norm2**2) - np.sum(S**2)) / t
    intensity = float(np.clip(beta / delta, 0, 1)) if n > 1 and delta > 0 else 0.
    cov = ((1-intensity)*S + intensity*target) * scale**2
    return _frame(cov, R, annualization), intensity


def ledoit_wolf_constant_correlation(R: pd.DataFrame, annualization=252):
    """Ledoit–Wolf (2004) shrinkage toward the constant-correlation matrix.

    Same formulas as the authors' covCor: π̂ (sum of asymptotic variances of
    the sample covariances), ρ̂ (their covariance with the target), γ̂ =
    ||S − F||²_F, δ = clip((π̂ − ρ̂) / γ̂ / T, 0, 1). Titles with zero variance
    keep zero covariances in the target. Returns (annualized covariance,
    intensity)."""
    X, t, n = _centred(R)
    scale = float(np.max(np.abs(X)))
    if scale == 0:
        return pd.DataFrame(0., index=R.columns, columns=R.columns), 0.
    X = X / scale
    S = X.T @ X / t
    var = np.diag(S).copy()
    sd = np.sqrt(var)
    if n < 2:
        return _frame(S * scale**2, R, annualization), 0.
    live = sd > 0
    inv = np.where(live, 1.0 / np.where(live, sd, 1.0), 0.0)
    corr = S * np.outer(inv, inv)
    m = int(live.sum())
    r_bar = ((corr[np.ix_(live, live)].sum() - m) / (m * (m - 1))) if m > 1 else 0.0
    F = r_bar * np.outer(sd, sd)
    np.fill_diagonal(F, var)
    Y = X ** 2
    pi_mat = Y.T @ Y / t - S ** 2
    pi_hat = float(pi_mat.sum())
    theta = (X ** 3).T @ X / t - var[:, None] * S
    np.fill_diagonal(theta, 0.0)
    ratio = np.outer(inv, sd)                          # (i, j): sd_j / sd_i
    rho_hat = float(np.trace(pi_mat) + r_bar * (ratio * theta).sum())
    gamma_hat = float(np.sum((S - F) ** 2))
    intensity = (float(np.clip((pi_hat - rho_hat) / gamma_hat / t, 0.0, 1.0))
                 if gamma_hat > 0 else 0.0)
    cov = (intensity * F + (1 - intensity) * S) * scale**2
    return _frame(cov, R, annualization), intensity


def ledoit_wolf_single_index(R: pd.DataFrame, annualization=252):
    """Ledoit–Wolf (2003) shrinkage toward the single-index (one-factor) matrix.

    Market = equally weighted average of the titles' returns (authors' code
    covMarket). F_ij = cov(i, m) cov(j, m) / var(m), F_ii = S_ii. Returns
    (annualized covariance, intensity)."""
    X, t, n = _centred(R)
    scale = float(np.max(np.abs(X)))
    if scale == 0:
        return pd.DataFrame(0., index=R.columns, columns=R.columns), 0.
    X = X / scale
    S = X.T @ X / t
    if n < 2:
        return _frame(S * scale**2, R, annualization), 0.
    xm = X.mean(axis=1)
    cov_m = X.T @ xm / t
    var_m = float(xm @ xm / t)
    if var_m <= 0:
        return _frame(S * scale**2, R, annualization), 0.
    F = np.outer(cov_m, cov_m) / var_m
    np.fill_diagonal(F, np.diag(S))
    c = float(np.sum((S - F) ** 2))
    Y = X ** 2
    p = float((Y.T @ Y).sum() / t - np.sum(S ** 2))
    r_diag = float(np.sum(Y ** 2) / t - np.sum(np.diag(S) ** 2))
    Z = X * xm[:, None]
    v1 = Y.T @ Z / t - cov_m[:, None] * S
    r_off1 = float((v1 * cov_m[None, :]).sum() / var_m - (np.diag(v1) * cov_m).sum() / var_m)
    v3 = Z.T @ Z / t - var_m * S
    r_off3 = float((v3 * np.outer(cov_m, cov_m)).sum() / var_m**2
                   - (np.diag(v3) * cov_m**2).sum() / var_m**2)
    r = r_diag + 2 * r_off1 - r_off3
    intensity = float(np.clip((p - r) / c / t, 0.0, 1.0)) if c > 0 else 0.0
    cov = (intensity * F + (1 - intensity) * S) * scale**2
    return _frame(cov, R, annualization), intensity


ESTIMATORS = {LEDOIT_WOLF: ledoit_wolf,
              LW_CONSTANT_CORRELATION: ledoit_wolf_constant_correlation,
              LW_SINGLE_INDEX: ledoit_wolf_single_index}


def adjusted_beta(beta, weight=1/3):
    """Shrink raw beta toward one, with weight on the target (not raw beta)."""
    if not np.isfinite(beta) or not np.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("Invalid beta or beta shrinkage weight.")
    return float((1-weight)*beta + weight)
