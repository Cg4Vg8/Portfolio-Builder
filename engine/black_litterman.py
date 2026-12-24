"""Pure Black-Litterman estimators on annual arithmetic return units.

Benninga & Mofkadi, Financial Modeling, 5th ed., ch. 15 (tracking and
return blending); Bayesian extension: Black & Litterman (1992), with the
closed-form confidence mapping Omega_ii = (1 - c_i) / c_i * p_i tau Sigma p_i'
of Walters ("The Black-Litterman Model in Detail", 2014) — not Idzorek's
(2007) iterative calibration of Omega to a target weight tilt.
All arrays are positional; callers must preserve ticker order.
No network, Streamlit or file operations here.
"""
from dataclasses import dataclass

import numpy as np


def _array(value, shape=None):
    a = np.asarray(value, dtype=float)
    if (shape is not None and a.shape != shape) or not np.isfinite(a).all():
        raise ValueError('Invalid dimensions or non-finite model input.')
    return a


def _psd(value, n=None):
    a = _array(value)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or (n is not None and a.shape != (n, n)) or not len(a):
        raise ValueError('Expected a non-empty square covariance matrix.')
    scale = max(float(np.max(np.abs(a))), np.finfo(float).tiny)
    if not np.allclose(a, a.T, rtol=0, atol=scale * 1e-10):
        raise ValueError('Covariance is not symmetric.')
    a = (a + a.T) / 2
    if np.linalg.eigvalsh(a)[0] < -scale * 1e-10:
        raise ValueError('Covariance is not positive semidefinite.')
    return a


def normalize_weights(values):
    a = _array(values)
    if a.ndim != 1 or not len(a) or (a < 0).any() or a.max() <= 0:
        raise ValueError('Reference amounts must be non-negative with positive total.')
    a = a / a.max()
    return a / a.sum()


def reference_weights(values, n):
    w = _array(values, (n,))
    if (w < -1e-10).any() or not np.isclose(w.sum(), 1, rtol=0, atol=1e-8):
        raise ValueError('Reference weights must be non-negative and sum to 100%.')
    return normalize_weights(np.maximum(w, 0))


def calibrate(sigma, weights, rf, method, value, *, benchmark_variance=None, anchor=None):
    """Return positive market risk aversion; value is arithmetic annual return
    except in manual mode. Anchor is the asset's positional index."""
    S = _psd(sigma)
    w = reference_weights(weights, len(S))
    rf, value = float(rf), float(value)
    _array([rf, value])
    if method == 'manual':
        result = value
    else:
        if method == 'reference':
            denom = float(w @ S @ w)
        elif method == 'external':
            denom = float(benchmark_variance)
        elif method == 'anchor':
            if not isinstance(anchor, (int, np.integer)) or not 0 <= anchor < len(S):
                raise ValueError('Choose a valid anchor asset.')
            denom = float((S @ w)[anchor])
        else:
            raise ValueError('Unknown calibration method.')
        if not np.isfinite(denom) or abs(denom) <= 1e-12 or (method != 'anchor' and denom < 0):
            raise ValueError('Calibration denominator is zero, too small or invalid.')
        result = (value - rf) / denom
    if not np.isfinite(result) or result <= 0:
        raise ValueError('Market risk aversion must be finite and strictly positive.')
    return result


def prior(sigma, weights, risk_aversion, rf):
    S = _psd(sigma)
    w = reference_weights(weights, len(S))
    d, rf = float(risk_aversion), float(rf)
    if not np.isfinite([d, rf]).all() or d <= 0:
        raise ValueError('Invalid risk aversion or risk-free rate.')
    return _array(d * (S @ w) + rf)


def _solve_psd(A, rhs):
    """Solve on the supported eigenspace; reject inconsistent exact views.
    Rank-deficient, consistent systems have non-unique multipliers but a
    unique supported adjustment. Returns solution and numerical rank."""
    A = _psd(A)
    rhs = _array(rhs)
    eig, V = np.linalg.eigh(A)
    tol = max(float(eig[-1]), np.finfo(float).tiny) * 1e-12
    good = eig > tol
    proj = V.T @ rhs
    if np.any(~good):
        residual = np.linalg.norm(proj[~good])
        if residual > 1e-9 * max(1.0, np.linalg.norm(rhs)):
            raise ValueError('Views conflict or require information outside covariance support.')
    if rhs.ndim == 1:
        sol = V[:, good] @ (proj[good] / eig[good])
    else:
        sol = V[:, good] @ (proj[good] / eig[good, None])
    return _array(sol), int(good.sum())


@dataclass(frozen=True)
class TextbookResult:
    full: np.ndarray
    adjusted: np.ndarray
    shocks: np.ndarray


def textbook(sigma, mu_prior, opinions, confidence=0.5, *, mode='target'):
    """opinions: mapping index -> total return target or additive return shock.
    Unviewed shocks are zero. Targets are calibrated jointly; additive shocks
    reproduce the book's R illustration and need not hit joint targets."""
    S = _psd(sigma)
    n = len(S)
    mu = _array(mu_prior, (n,))
    c = float(confidence)
    if not 0 <= c <= 1 or mode not in ('target', 'shock'):
        raise ValueError('Invalid confidence or textbook opinion mode.')
    d = np.zeros(n)
    if not opinions:
        return TextbookResult(mu.copy(), mu.copy(), d)
    V = list(opinions)
    if any(not isinstance(i, (int, np.integer)) or not 0 <= i < n for i in V):
        raise ValueError('View refers to an unknown asset.')
    q = _array(list(opinions.values()), (len(V),))
    var = np.diag(S)[V]
    if (var <= 0).any():
        raise ValueError('A viewed asset has zero variance.')
    if mode == 'target':
        # T[V,V] d = q - mu[V]; solve S[V,V] b = gap, d = diag(S) b.
        b, _ = _solve_psd(S[np.ix_(V, V)], q - mu[V])
        d[V] = var * b
    else:
        d[V] = q
    full = _array(mu + S[:, V] @ (d[V] / var))
    return TextbookResult(full, _array(mu + c * (full - mu)), d)


def view_strength(sigma, P, omega, tau):
    """How far each view, alone, moves its market-implied return towards its target:
    0 = not at all, 1 = all the way. It is p C p' / (p C p' + s^2) with C = tau Sigma,
    the confidence of Walters (2014) that gives the same Omega."""
    P = _array(P)
    if not P.size:
        return np.empty(0)
    own = np.einsum('ij,jk,ik->i', P, float(tau) * _psd(sigma), P)
    return _array(own / (own + np.diag(_psd(omega, len(P)))))


@dataclass(frozen=True)
class BayesianResult:
    adjusted: np.ndarray
    mean_uncertainty: np.ndarray
    predictive_covariance: np.ndarray
    P: np.ndarray
    Q: np.ndarray
    omega: np.ndarray
    rank: int


def bayesian(sigma, mu_prior, P, Q_total, confidence=None, tau=0.05, *, rf=0.0, omega=None):
    """Bayesian posterior. Prior and views are total annual arithmetic returns.
    Confidence 0 removes the row; 100% is exact, with a consistency check.
    Manual omega is on annual-return-squared units and excludes confidence.
    Returned Q is in excess-return units for auditing."""
    S = _psd(sigma)
    n = len(S)
    mu = _array(mu_prior, (n,))
    rf, tau = float(rf), float(tau)
    if not np.isfinite([rf, tau]).all() or tau <= 0:
        raise ValueError('Tau must be positive and the risk-free rate finite.')
    C = _psd(tau * S)
    P = _array(P)
    if P.size == 0:
        P = np.empty((0, n))
    if P.ndim != 2 or P.shape[1] != n:
        raise ValueError('Invalid picking matrix.')
    k = len(P)
    Q = _array(Q_total, (k,)) - rf * P.sum(axis=1)
    if omega is None:
        c = _array(confidence if confidence is not None else np.full(k, .5), (k,))
        if ((c < 0) | (c > 1)).any():
            raise ValueError('Confidence must lie between 0 and 100%.')
        keep = c > 0
        P, Q, c = P[keep], Q[keep], c[keep]
        if len(P):
            pv = np.einsum('ij,jk,ik->i', P, C, P)
            if (pv <= 0).any():
                raise ValueError('A view has zero covariance support.')
            O = np.diag(pv * (1 - c) / c)
        else:
            O = np.empty((0, 0))
    else:
        if confidence is not None:
            raise ValueError('Use either manual Omega or individual confidence, not both.')
        O = _psd(omega, k) if k else _array(omega, (0, 0))
    if not len(P):
        return BayesianResult(mu.copy(), C, _psd(S + C), P, Q, O, 0)
    if (np.linalg.norm(P, axis=1) == 0).any():
        raise ValueError('A view has no asset exposure.')
    O = _psd(O, len(P))
    A = P @ C @ P.T + O
    gap = Q - P @ (mu - rf)
    B = C @ P.T
    x, rank = _solve_psd(A, gap)
    y, _ = _solve_psd(A, B.T)
    post = _array(mu + B @ x)
    M = C - B @ y
    M = (M + M.T) / 2
    # Cancellation can leave tiny negative eigenvalues of order eps*C.
    scale = max(float(np.max(np.abs(C))), np.finfo(float).tiny)
    eig, vec = np.linalg.eigh(M)
    if eig[0] < -1e-10 * scale:
        raise ValueError('Posterior uncertainty is not positive semidefinite.')
    if eig[0] < 0:
        M = (vec * np.maximum(eig, 0)) @ vec.T
    return BayesianResult(post, M, _psd(S + M), P, Q, O, rank)
