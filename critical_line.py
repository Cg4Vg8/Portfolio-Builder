"""
Critical Line Algorithm: the whole mean-variance frontier under box limits, exactly.

Problem (Markowitz 1956; Bailey & López de Prado 2013, "An open-source
implementation of the critical-line algorithm"): for every λ ≥ 0

    min ½ w'Σw − λ μ'w   s.t.   1'w = 1,   lo ≤ w ≤ hi.

For a fixed set F of "free" titles (the others held at a bound b_B) the KKT
conditions are linear:

    Σ_FF w_F + Σ_FB b_B − λ μ_F − γ 1 = 0,    1'w_F = 1 − 1'b_B,

so w_F = α + λ β and γ = γ0 + λ γ1 are AFFINE in λ, and so are the
multipliers of the bounded titles g_i(λ) = (Σw)_i − λ μ_i − γ (≥ 0 at a
lower bound, ≤ 0 at an upper bound). The set F changes only when a free
weight reaches a bound or a multiplier changes sign: these λ are the
"turning points" and the portfolios there are the corner portfolios.

Here the path is followed UPWARD from λ = 0, the global minimum-variance
portfolio (computed and certified by the existing solvers, so ties in μ and
the end of the path need no special start), to λ → ∞, the minimum-variance
portfolio among those with the highest attainable return. Between two
corners the weights are linear in λ AND in the expected return (μ'β =
β'Σ_FF β ≥ 0), so

  * a frontier point for any target return is an exact interpolation of two
    corners (no solver);
  * the variance along a segment is a quadratic in the interpolation weight,
    so the point for a target volatility is the root of a quadratic;
  * the Sharpe ratio along a segment, (a + b t) / sqrt(c + 2 d t + e t²),
    has its maximum at t* = (a d − b c) / (b d − a e): the tangency
    portfolio is exact as well.

Every segment is checked at both ends (bounds, budget, stationarity, signs
of the multipliers): the multipliers are affine, so the KKT conditions then
hold on the whole segment and every interpolated portfolio is a certified
global optimum. Anything that cannot be certified (a singular Σ on the free
titles, numerical trouble) raises CLAError, and the caller falls back to the
point-by-point solvers.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

START_TOL = 1e-7              # a starting weight within this of a bound is put at the bound
LAM_TOL = 1e-12               # relative tolerance on λ (events at the same λ)
COND_MAX = 1e12               # KKT matrix condition number above which F is singular
KKT_REL = 1e-8                # stationarity / sign tolerance, relative to the gradient


class CLAError(RuntimeError):
    """The path could not be followed or certified: use the generic solvers."""


@dataclass
class Path:
    mu: np.ndarray
    S: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    lam: np.ndarray               # λ of each corner (last: inf)
    W: np.ndarray                 # corners x titles, increasing return
    ret: np.ndarray               # μ'w of each corner
    var: np.ndarray               # w'Σw of each corner
    pd: bool                      # Σ positive definite (the optimum is unique)

    # --- exact points ---------------------------------------------------------------------
    def _segment(self, x, values):
        k = int(np.searchsorted(values, x, side="right")) - 1
        return min(max(k, 0), len(values) - 2)

    def at_return(self, m: float) -> np.ndarray:
        """Efficient weights with expected return m (clipped to the path)."""
        m = float(np.clip(m, self.ret[0], self.ret[-1]))
        if len(self.ret) == 1:
            return self.W[0].copy()
        k = self._segment(m, self.ret)
        r0, r1 = self.ret[k], self.ret[k + 1]
        t = 0.0 if r1 - r0 <= 0 else (m - r0) / (r1 - r0)
        return self._mix(k, t)

    def at_vol(self, v: float) -> np.ndarray:
        """Efficient weights with volatility v (clipped): root of the quadratic."""
        var = float(np.clip(v, np.sqrt(self.var[0]), np.sqrt(self.var[-1]))) ** 2
        if len(self.var) == 1:
            return self.W[0].copy()
        k = self._segment(var, self.var)
        w0, d = self.W[k], self.W[k + 1] - self.W[k]
        a, b, c = d @ self.S @ d, w0 @ self.S @ d, w0 @ self.S @ w0 - var
        if a <= 1e-300:
            t = 0.0 if abs(b) <= 1e-300 else -c / (2 * b)
        else:
            disc = max(b * b - a * c, 0.0)
            t = (-b + np.sqrt(disc)) / a
        return self._mix(k, float(np.clip(t, 0.0, 1.0)))

    def max_sharpe(self, rf: float):
        """(weights, Sharpe) of the tangency portfolio, or (None, reason)."""
        if self.ret[-1] <= rf:
            return None, "no portfolio has an expected return above the risk-free rate"
        best, best_w = -np.inf, None
        S = self.S
        for k in range(len(self.ret) - 1 if len(self.ret) > 1 else 1):
            if len(self.ret) == 1:
                cands, w0, d = [0.0], self.W[0], np.zeros_like(self.W[0])
            else:
                w0, d = self.W[k], self.W[k + 1] - self.W[k]
                a, b = self.mu @ w0 - rf, self.mu @ d
                c, dd, e = w0 @ S @ w0, w0 @ S @ d, d @ S @ d
                cands = [0.0, 1.0]
                den = b * dd - a * e
                if abs(den) > 1e-300:
                    t = (a * dd - b * c) / den
                    if 0.0 < t < 1.0:
                        cands.append(t)
            for t in cands:
                w = w0 + t * d
                ex, var = self.mu @ w - rf, w @ S @ w
                if ex <= 0:
                    continue
                sr = ex / np.sqrt(var) if var > 1e-300 else np.inf
                if sr > best:
                    best, best_w = sr, w
        if best_w is None:
            return None, "no portfolio has an expected return above the risk-free rate"
        return self._clean(best_w), float(best)

    def _mix(self, k, t):
        return self._clean(self.W[k] + t * (self.W[k + 1] - self.W[k]))

    def _clean(self, w):
        """Interpolations of feasible corners are feasible: clipping removes
        only rounding noise (~1e-16) outside the bounds."""
        return np.clip(w, self.lo, self.hi)


def _solve(S, mu, F, wB_full, lo, hi):
    """(α, β, γ0, γ1) of the free set F (boolean mask), bounded titles at wB_full."""
    idx = np.flatnonzero(F)
    B = ~F
    k = len(idx)
    K = np.zeros((k + 1, k + 1))
    K[:k, :k] = S[np.ix_(idx, idx)]
    K[:k, k] = -1.0
    K[k, :k] = 1.0
    if np.linalg.cond(K) > COND_MAX:
        raise CLAError("the covariance matrix is singular on the free titles")
    rhs = np.zeros((k + 1, 2))
    rhs[:k, 0] = -S[np.ix_(idx, np.flatnonzero(B))] @ wB_full[B]
    rhs[k, 0] = 1.0 - wB_full[B].sum()
    rhs[:k, 1] = mu[idx]
    sol = np.linalg.solve(K, rhs)
    return idx, sol[:k, 0], sol[:k, 1], sol[k, 0], sol[k, 1]


def path(mu, S, lo, hi, w_gmv) -> Path:
    """Follow the critical line from the global minimum-variance portfolio
    w_gmv (certified by the caller) to the highest attainable return."""
    mu, S = np.asarray(mu, float), np.asarray(S, float)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = len(mu)
    w = np.clip(np.asarray(w_gmv, float), lo, hi)
    span = np.maximum(hi - lo, 1e-300)
    at_lo = w <= lo + START_TOL * np.maximum(1.0, span)
    at_hi = (w >= hi - START_TOL * np.maximum(1.0, span)) & ~at_lo
    F = ~(at_lo | at_hi)
    if not F.any():
        raise CLAError("no free title at the minimum-variance portfolio")
    wB = np.where(at_lo, lo, np.where(at_hi, hi, 0.0))
    scale = max(1.0, float(np.abs(S).max()), float(np.abs(mu).max()))
    # exact start: the solver's GMV is accurate to ~1e-9; settle the active set
    # at λ = 0 exactly (a free weight beyond a bound goes to it, a bound with a
    # wrong-signed multiplier is freed), so the path starts at an exact KKT point
    for _ in range(4 * n + 10):
        idx, al, _, g0, _ = _solve(S, mu, F, wB, lo, hi)
        below, above = al < lo[idx] - 1e-12, al > hi[idx] + 1e-12
        if below.any() or above.any():
            viol = np.where(below, lo[idx] - al, 0.0) + np.where(above, al - hi[idx], 0.0)
            j = int(np.argmax(viol))
            i = idx[j]
            F[i] = False
            if below[j]:
                at_lo[i], wB[i] = True, lo[i]
            else:
                at_hi[i], wB[i] = True, hi[i]
            if not F.any():
                raise CLAError("every title is at a bound")
            continue
        wa = wB.copy()
        wa[idx] = al
        Bi = np.flatnonzero(~F)
        g = (S @ wa)[Bi] - g0
        bad = np.where(at_lo[Bi], -g, g)                    # > 0: wrong sign
        if len(Bi) and bad.max() > KKT_REL * scale:
            i = Bi[int(np.argmax(bad))]
            F[i], at_lo[i], at_hi[i], wB[i] = True, False, False, 0.0
            continue
        break
    else:
        raise CLAError("the minimum-variance portfolio could not be settled")
    lam, last = 0.0, None
    corners_l, corners_w = [], []
    ev = np.linalg.eigvalsh((S + S.T) / 2)
    is_pd = bool(ev.min() > 1e-12 * max(ev.max(), 1e-300))

    for _ in range(20 * n + 50):
        idx, al, be, g0, g1 = _solve(S, mu, F, wB, lo, hi)
        Bi = np.flatnonzero(~F)
        # multipliers of the bounded titles: g = c + λ d
        wa = wB.copy()
        wa[idx] = al
        wb = np.zeros(n)
        wb[idx] = be
        c = (S @ wa)[Bi] - g0
        d = (S @ wb)[Bi] - mu[Bi] - g1

        def check(lmb):
            """KKT at λ = lmb on this segment (finite λ)."""
            wf = al + lmb * be
            if (wf < lo[idx] - 1e-9).any() or (wf > hi[idx] + 1e-9).any():
                return False
            g = c + lmb * d
            tol = KKT_REL * scale * max(1.0, lmb)
            low = at_lo[Bi]
            return bool((g[low] >= -tol).all() and (g[~low] <= tol).all())

        if not check(lam):
            raise CLAError("the KKT conditions do not hold at a corner")
        corners_l.append(lam)
        corners_w.append(np.where(F, 0.0, wB) + np.bincount(idx, al + lam * be, n))
        # next event above λ
        cand = []                                        # (λ_e, kind, title)
        tolb = 1e-14 * max(1.0, float(np.abs(be).max(initial=0.0)))
        for j, i in enumerate(idx):
            if be[j] < -tolb:
                cand.append(((lo[i] - al[j]) / be[j], "lo", i))
            elif be[j] > tolb:
                cand.append(((hi[i] - al[j]) / be[j], "hi", i))
        told = 1e-14 * scale
        for j, i in enumerate(Bi):
            if at_lo[i] and d[j] < -told:
                cand.append((-c[j] / d[j], "free", i))
            elif at_hi[i] and d[j] > told:
                cand.append((-c[j] / d[j], "free", i))
        ltol = LAM_TOL * max(1.0, lam)
        cand = [e for e in cand if e[0] >= lam - ltol and not (e[2] == last and e[0] <= lam + ltol)]
        if not cand:
            if np.abs(be).max(initial=0.0) > 1e-9:
                raise CLAError("the path does not end at a bounded portfolio")
            # λ → ∞: the weights stop changing; the signs must hold asymptotically
            low = at_lo[Bi]
            tol = KKT_REL * scale
            if (d[low] < -tol).any() or (d[~low] > tol).any():
                raise CLAError("the KKT conditions do not hold at the end of the path")
            corners_l.append(np.inf)
            corners_w.append(corners_w[-1].copy())
            break
        lam_e, kind, i = min(cand, key=lambda e: e[0])
        lam_e = max(lam_e, lam)
        if not check(lam_e):
            raise CLAError("the KKT conditions do not hold along a segment")
        lam = lam_e
        if kind == "lo":
            F[i], at_lo[i], wB[i] = False, True, lo[i]
        elif kind == "hi":
            F[i], at_hi[i], wB[i] = False, True, hi[i]
        else:
            F[i], at_lo[i], at_hi[i], wB[i] = True, False, False, 0.0
        if not F.any():
            raise CLAError("every title is at a bound")
        last = i
    else:
        raise CLAError("too many turning points")

    W = np.array(corners_w)
    ret = W @ mu
    # keep corners with increasing return (segments with constant weights collapse)
    keep = [0]
    for j in range(1, len(W)):
        if ret[j] > ret[keep[-1]] + 1e-14 * max(1.0, abs(ret[j])):
            keep.append(j)
        elif np.abs(W[j] - W[keep[-1]]).max() > 1e-9 and ret[j] < ret[keep[-1]] - 1e-12:
            raise CLAError("the expected return decreases along the path")
    W = W[keep]
    lam_arr = np.array(corners_l)[keep]
    var = np.einsum("ij,jk,ik->i", W, S, W)
    if (np.diff(var) < -1e-12 * max(1.0, float(var.max()))).any():
        raise CLAError("the variance decreases along the efficient branch")
    if (np.abs(W.sum(axis=1) - 1.0) > 1e-9).any():
        raise CLAError("the corner portfolios are not fully invested")
    return Path(mu, S, lo, hi, lam_arr, W, W @ mu, var, is_pd)


def kkt_residual(w, mu, S, lo, hi, tol=1e-9):
    """Independent optimality certificate of a frontier portfolio w (target
    return = its own return): fit the budget and return multipliers (a, b) of
    2Σw = a 1 + b μ + ν on the titles strictly inside their bounds, then check
    the signs of ν on the titles at a bound (≥ 0 at a lower bound, ≤ 0 at an
    upper bound). Returns (relative stationarity residual, signs ok)."""
    w, mu, S = np.asarray(w, float), np.asarray(mu, float), np.asarray(S, float)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    g = 2.0 * S @ w
    scale = max(1.0, float(np.abs(g).max()), float(np.abs(mu).max()))
    span = np.maximum(1.0, hi - lo)
    at_lo = w <= lo + tol * span
    at_hi = (w >= hi - tol * span) & ~at_lo
    free = ~(at_lo | at_hi)
    X = np.column_stack([np.ones(len(w)), mu])
    if free.sum() == 0:
        # a vertex (every weight at a bound): on the frontier only as its top end,
        # the maximum return (greedy: every title above its lower bound has a
        # return no lower than any title below its upper bound)
        up, down = w > lo + tol * span, w < hi - tol * span
        if not up.any() or not down.any():
            return 0.0, True
        return 0.0, bool(mu[up].min() >= mu[down].max() - 1e-12 * scale)
    mf = mu[free]
    if np.ptp(mf) <= 1e-12 * scale:
        # the free titles share one return (one free title, or ties at the top):
        # a and b are not separately identified; stationarity needs the same
        # gradient on them, and some b >= 0 must give every bounded title its
        # multiplier sign: nu_i = g_i - g_f - b (mu_i - mu_f), an interval in b
        gf = float(g[free].mean())
        stat = float(np.abs(g[free] - gf).max()) / scale
        d, e = mu - mf.mean(), g - gf
        tol_s = 1e-8 * scale
        lo_b, hi_b = 0.0, np.inf
        for i in np.flatnonzero(~free):
            sgn = 1.0 if at_lo[i] else -1.0            # need sgn * (e_i - b d_i) >= -tol
            if abs(d[i]) <= 1e-15:
                if sgn * e[i] < -tol_s:
                    return stat, False
            elif sgn * d[i] > 0:                       # b <= (e_i + sgn tol) / d_i
                hi_b = min(hi_b, (e[i] + sgn * tol_s) / d[i])
            else:
                lo_b = max(lo_b, (e[i] + sgn * tol_s) / d[i])
        return stat, bool(lo_b <= hi_b)
    coef, *_ = np.linalg.lstsq(X[free], g[free], rcond=None)
    nu = g - X @ coef
    stat = float(np.abs(nu[free]).max(initial=0.0)) / scale
    signs = bool((nu[at_lo] >= -1e-8 * scale).all() and (nu[at_hi] <= 1e-8 * scale).all())
    return stat, signs
