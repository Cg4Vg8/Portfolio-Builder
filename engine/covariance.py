"""Covariance estimators of the Markowitz and Black–Litterman tabs (NumPy and
pandas only). Every estimator returns an annualised covariance.

* Historical sample: the sample covariance (denominator T − 1), in frontier.py.
* Ledoit–Wolf (2004, "A well-conditioned estimator for large-dimensional
  covariance matrices"): Σ̂ = δ F + (1 − δ) S, S the sample covariance
  (denominator T), F = (trace S / n) I, the intensity δ ∈ [0, 1] estimated
  from the data. The most widely used shrinkage estimator.
* Index model (Sharpe 1963; Benninga & Mofkadi, Financial Modeling, 5th ed.,
  §12.5): r_i = α_i + β_i r_m(i) + ε_i with uncorrelated residuals, so
  σ_ij = β_i β_j cov(r_m(i), r_m(j)) for i ≠ j and σ_ii = the sample variance.
  Global: one market index for every title (the single-index model of the
  book). Local: each title on the index of its own market; the covariance of
  two titles then runs through the covariance of their two indices (a
  multi-index model that reduces to the single-index one within a market).
"""
import numpy as np
import pandas as pd

from engine.capm_settings import (  # noqa: F401
    INDEX_GLOBAL,
    INDEX_LOCAL,
    INDEX_MODELS,
    LEDOIT_WOLF,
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


ESTIMATORS = {LEDOIT_WOLF: ledoit_wolf}


def index_model(R: pd.DataFrame, M: pd.DataFrame, mapping: dict, annualization=252):
    """Index-model covariance of the titles of R (returns T x n) from the
    index returns M (same rows; one column per index) and `mapping` {title:
    index}. β_i = cov(r_i, r_m(i)) / var(r_m(i)) (OLS slope); off the diagonal
    σ_ij = β_i β_j cov(r_m(i), r_m(j)), on it the sample variance of r_i
    (denominator T − 1, as in Benninga's SIM_VarCov). Positive semidefinite:
    B C Bᵀ plus the residual variances σ_ii − β_i² var(r_m(i)) ≥ 0.
    Returns (annualised covariance, betas Series)."""
    titles = list(R.columns)
    if set(mapping) != set(titles):
        raise ValueError("Every asset needs exactly one index.")
    idx = list(dict.fromkeys(mapping[t] for t in titles))
    X, Y = R.to_numpy(float), M[idx].to_numpy(float)
    if len(X) < 3 or len(X) != len(Y) or not (np.isfinite(X).all() and np.isfinite(Y).all()):
        raise ValueError("The index model needs finite asset and index returns on the same dates.")
    C = np.atleast_2d(np.cov(Y, rowvar=False))
    if (np.diag(C) <= 1e-18).any():
        bad = [i for i, v in zip(idx, np.diag(C)) if v <= 1e-18]
        raise ValueError(f"Index with no variance in the sample: {', '.join(bad)}.")
    pos = [idx.index(mapping[t]) for t in titles]
    Xc, Yc = X - X.mean(axis=0), Y - Y.mean(axis=0)
    cov_xm = (Xc * Yc[:, pos]).sum(axis=0) / (len(X) - 1)
    beta = cov_xm / np.diag(C)[pos]
    S = (beta[:, None] * C[np.ix_(pos, pos)] * beta[None, :])
    np.fill_diagonal(S, (Xc**2).sum(axis=0) / (len(X) - 1))
    S = (S + S.T) / 2 * annualization
    if not np.isfinite(S).all():
        raise ValueError("Non-finite index-model covariance.")
    return (pd.DataFrame(S, index=titles, columns=titles),
            pd.Series(beta, index=titles))


def index_map(titles, model: str, global_index: str | None = None, groups_of=None,
              custom=None):
    """({title: index}, notes) of the index model. Global: every title on the
    global index (MSCI ACWI by default). Local: the benchmark of the title's
    index group, as in the local CAPM (capm.resolve_benchmarks with the
    shipped benchmarks and my groups'); a title outside every group, or whose
    groups disagree, falls back to the global index (stated in the notes)."""
    from data import indices
    from engine import capm
    g = (global_index or capm.GLOBAL).strip().upper()
    if model == INDEX_GLOBAL:
        return {t: g for t in titles}, []
    if model != INDEX_LOCAL:
        raise ValueError("Unknown index model.")
    r = capm.resolve_benchmarks(titles, "Local", g, dict(indices.LOCAL_BY_ID),
                                groups_of=groups_of, custom=custom)
    mapping = dict(r.mapping)
    fallback = [t for t in titles if t not in mapping]
    for t in fallback:
        mapping[t] = g
    notes = ([f"No single local index for {', '.join(fallback)}: the global index {g} is "
              "used for them."] if fallback else [])
    return {t: mapping[t] for t in titles}, notes
