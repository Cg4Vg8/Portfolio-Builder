"""Optional Markowitz estimators, using only NumPy and pandas."""
import numpy as np
import pandas as pd

from capm_settings import LEDOIT_WOLF, SAMPLE


def ledoit_wolf(R: pd.DataFrame, annualization=252):
    """Scaled-identity Ledoit–Wolf (2004), MLE covariance (denominator T).

    Return annualized covariance and estimated shrinkage intensity. The sum
    of squared row norms avoids a T x n x n intermediate array.
    """
    X = R.to_numpy(dtype=float)
    t, n = X.shape
    if t < 2 or n < 1 or not np.isfinite(X).all():
        raise ValueError("Ledoit–Wolf requires finite returns and at least two observations.")
    X = X - X.mean(axis=0)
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
    cov = ((1-intensity)*S + intensity*target) * scale**2 * annualization
    if not np.isfinite(cov).all():
        raise ValueError("Non-finite Ledoit–Wolf covariance.")
    return pd.DataFrame(cov, index=R.columns, columns=R.columns), intensity


def adjusted_beta(beta, weight=1/3):
    """Shrink raw beta toward one, with weight on the target (not raw beta)."""
    if not np.isfinite(beta) or not np.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("Invalid beta or beta shrinkage weight.")
    return float((1-weight)*beta + weight)
