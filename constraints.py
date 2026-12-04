"""
Weight limits and short selling for the Markowitz frontier.

With the defaults (every weight in [0, 1], no short selling) nothing here is
used: frontier.compute_frontier runs the original long-only engine (active set
+ KKT certificate), so results are identical to the unconstrained app.

With limits, every portfolio satisfies
    sum w = 1,   lo_i <= w_i <= hi_i,   and, with short selling,
    sum |w_i| <= L  (maximum gross exposure)
The gross constraint is made convex and smooth by splitting w = u - v with
u, v >= 0 (long and short parts): sum(u + v) <= L. A borrow cost c (% p.a. of
the short notional) lowers the expected return by c * sum(v); with c = 0 the
split is exact (u_i v_i = 0 at the optimum is not needed for the variance).

Max Sharpe with limits: the homogeneous transform y = k w (k > 0) keeps the
problem convex:
    min y'Sigma y  s.t. (mu - r_f)'y - c'v = 1, sum y = k, lo k <= y <= hi k,
                        sum(u + v) <= L k,  u, v, k >= 0,   then w = y / k.
Solved with SLSQP; the result is verified (sum, limits, gross exposure,
target) and reported as not certified (no active-set certificate here).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TOL = 1e-7


@dataclass(frozen=True)
class Limits:
    lo: tuple                 # minimum weight of each title (fraction; < 0 = short)
    hi: tuple                 # maximum weight of each title
    gross: float | None = None    # maximum sum |w| (None: no limit)
    borrow_cost: float = 0.0      # annual cost of the short notional (fraction)

    @property
    def is_default(self) -> bool:
        return (all(abs(x) < 1e-15 for x in self.lo) and all(abs(x - 1.0) < 1e-15
                for x in self.hi) and self.gross is None and self.borrow_cost == 0.0)

    @property
    def short(self) -> bool:
        return min(self.lo) < 0

    def describe(self) -> str:
        lo, hi = min(self.lo), max(self.hi)
        txt = f"Σw = 1 · weights between {lo:.0%} and {hi:.0%}"
        if len(set(self.lo)) > 1 or len(set(self.hi)) > 1:
            txt += " (per-title limits)"
        if self.gross is not None:
            txt += f" · gross exposure Σ|w| ≤ {self.gross:.0%}"
        if self.borrow_cost:
            txt += f" · short borrow cost {self.borrow_cost:.2%} p.a."
        return txt


def make(n: int, lo=0.0, hi=1.0, per_title: dict | None = None, names=None,
         gross: float | None = None, borrow_cost: float = 0.0) -> Limits:
    """Limits for n titles: global lo/hi, overridden per title by
    per_title = {name: (lo, hi)}."""
    los, his = [float(lo)] * n, [float(hi)] * n
    for i, t in enumerate(names or []):
        if per_title and t in per_title:
            a, b = per_title[t]
            los[i] = float(a) if a is not None else los[i]
            his[i] = float(b) if b is not None else his[i]
    return Limits(tuple(los), tuple(his), None if gross is None else float(gross),
                  float(borrow_cost))


def feasibility(lim: Limits, names=None) -> list:
    """Reasons why no portfolio satisfies the limits (empty: feasible)."""
    names = list(names or range(len(lim.lo)))
    lo, hi = np.array(lim.lo), np.array(lim.hi)
    out = [f"{names[i]}: minimum {lo[i]:.1%} above maximum {hi[i]:.1%}"
           for i in np.flatnonzero(lo > hi + 1e-12)]
    if out:
        return out
    if lo.sum() > 1 + 1e-9:
        out.append(f"the minimum weights add up to {lo.sum():.1%}, more than 100%")
    if hi.sum() < 1 - 1e-9:
        out.append(f"the maximum weights add up to {hi.sum():.1%}, less than 100%")
    if lim.gross is not None:
        if lim.gross < 1 - 1e-9:
            out.append(f"the maximum gross exposure {lim.gross:.0%} is below 100%: a fully "
                       "invested portfolio has Σ|w| ≥ 100%")
        # the least gross exposure the limits force: forced shorts and forced longs
        forced = np.maximum(lo, 0).sum() + np.maximum(-hi, 0).sum() * 2
        if forced > lim.gross + 1e-9:
            out.append(f"the limits force a gross exposure of at least {forced:.0%}, above "
                       f"the maximum {lim.gross:.0%}")
    return out


# --- solver ---------------------------------------------------------------------------------------
def _split_bounds(lim: Limits):
    lo, hi = np.array(lim.lo), np.array(lim.hi)
    ub_u = np.maximum(hi, 0.0)
    ub_v = np.maximum(-lo, 0.0)
    return lo, hi, ub_u, ub_v


def _solve(S, mu, lim: Limits, target=None, sharpe_rf=None, maximize_return=False):
    """Weights (n,) or None. Variables x = [u (n), v (n), k (1)]; k = 1 except
    for the max-Sharpe transform."""
    from scipy.optimize import minimize
    n = len(mu)
    lo, hi, ub_u, ub_v = _split_bounds(lim)
    c = np.full(n, lim.borrow_cost)
    free_k = sharpe_rf is not None
    e = mu - (sharpe_rf or 0.0)

    def w_of(x):
        return x[:n] - x[n:2 * n]

    def k_of(x):
        return x[2 * n] if free_k else 1.0

    cons = []
    if free_k:
        cons.append({"type": "eq", "fun": lambda x: e @ w_of(x) - c @ x[n:2 * n] - 1.0})
        cons.append({"type": "eq", "fun": lambda x: w_of(x).sum() - x[2 * n]})
    else:
        cons.append({"type": "eq", "fun": lambda x: w_of(x).sum() - 1.0,
                     "jac": lambda x: np.r_[np.ones(n), -np.ones(n), 0.0]})
    cons.append({"type": "ineq", "fun": lambda x: w_of(x) - lo * k_of(x)})
    cons.append({"type": "ineq", "fun": lambda x: hi * k_of(x) - w_of(x)})
    if lim.gross is not None:
        cons.append({"type": "ineq",
                     "fun": lambda x: lim.gross * k_of(x) - x[:2 * n].sum()})
    if target is not None:
        cons.append({"type": "eq", "fun": lambda x: mu @ w_of(x) - c @ x[n:2 * n] - target})
    big = 1e6 if free_k else 1.0
    bounds = ([(0.0, b * big) for b in ub_u] + [(0.0, b * big) for b in ub_v]
              + [(1.0 if not free_k else 1e-9, 1.0 if not free_k else None)])
    # start: inside the box, summing to 1
    w0 = np.clip(np.full(n, 1.0 / n), lo, hi)
    x0 = np.r_[np.maximum(w0, 0), np.maximum(-w0, 0), 1.0]
    if free_k:
        x0 = x0 / max(e @ w0, 1e-3) if e @ w0 > 0 else x0
        x0[2 * n] = max(w_of(x0).sum(), 1e-3)
    if maximize_return:
        f = lambda x: -(mu @ w_of(x) - c @ x[n:2 * n])           # noqa: E731
        jac = lambda x: -np.r_[mu, -mu - c, 0.0]                  # noqa: E731
    else:
        def f(x):
            w = w_of(x)
            return w @ S @ w

        def jac(x):
            g = 2.0 * S @ w_of(x)
            return np.r_[g, -g, 0.0]
    res = minimize(f, x0, jac=jac, method="SLSQP", bounds=bounds, constraints=cons,
                   options={"maxiter": 2000, "ftol": 1e-15})
    x = np.asarray(res.x, float)
    if not np.isfinite(x).all():
        return None, False, str(res.message)
    k = k_of(x)
    if k <= 1e-12:
        return None, False, "unbounded (scale variable went to zero)"
    w = w_of(x) / k
    short_cost = float(c @ x[n:2 * n] / k)
    return (w, short_cost), bool(res.success), str(res.message)


def check(w, lim: Limits, mu=None, target=None, short_cost=0.0) -> dict:
    lo, hi = np.array(lim.lo), np.array(lim.hi)
    c = {"sum error": float(abs(w.sum() - 1.0)),
         "below min": float(max(0.0, (lo - w).max())),
         "above max": float(max(0.0, (w - hi).max())),
         "gross": float(np.abs(w).sum())}
    c["gross excess"] = (max(0.0, c["gross"] - lim.gross) if lim.gross is not None else 0.0)
    c["target error"] = (float(abs(mu @ w - short_cost - target))
                         if target is not None else 0.0)
    c["ok"] = (c["sum error"] <= 1e-6 and c["below min"] <= 1e-6 and c["above max"] <= 1e-6
               and c["gross excess"] <= 1e-6 and c["target error"] <= 1e-6)
    return c


def exposures(w: pd.Series) -> dict:
    """Long, short (negative), net and gross exposure of the weights."""
    w = w.astype(float)
    long_, short = float(w[w > 0].sum()), float(w[w < 0].sum())
    return {"long": long_, "short": short, "net": long_ + short, "gross": long_ - short}


# --- frontier with limits --------------------------------------------------------------------------
def compute(mu: pd.Series, sigma: pd.DataFrame, lim: Limits, n_points: int, rf=None):
    """frontier.Frontier under the limits (same structure as the long-only one:
    GMV first, then increasing targets up to the highest attainable return,
    the max-Sharpe portfolio inserted among the points)."""
    import frontier as fr
    names = list(mu.index)
    why = feasibility(lim, names)
    if why:
        raise fr.FrontierError("The weight limits cannot all be met: " + "; ".join(why) + ".")
    m = mu.to_numpy(float)
    S = sigma.loc[names, names].to_numpy(float)

    def point(sol, target, method, msg=""):
        if sol is None:
            return fr.Point(target=np.nan if target is None else target, weights=None,
                            ret=np.nan, vol=np.nan, ok=False, message=msg or "no solution")
        w, cost = sol
        chk = check(w, lim, m, target, cost)
        if not chk["ok"]:
            return fr.Point(target=np.nan if target is None else target, weights=None,
                            ret=np.nan, vol=np.nan, ok=False,
                            message=f"verification failed {chk} ({msg})")
        ret = float(m @ w - cost)
        return fr.Point(target=ret if target is None else target,
                        weights=pd.Series(w, index=names), ret=ret,
                        vol=float(np.sqrt(max(w @ S @ w, 0.0))), ok=True, message="",
                        certified=False, unique=None, checks=chk, method=method)

    sol, ok, msg = _solve(S, m, lim)
    gmv = point(sol, None, "SLSQP with weight limits", msg)
    if not gmv.ok:
        raise fr.FrontierError("The minimum-variance portfolio under the weight limits could "
                               "not be computed: " + gmv.message)
    top_sol, _, _ = _solve(S, m, lim, maximize_return=True)
    m_max = float(m @ top_sol[0] - top_sol[1]) if top_sol is not None else float(m.max())
    notes = fr.structure_notes(sigma) + [
        "Weight limits: " + lim.describe() + ". Portfolios computed with SLSQP and verified "
        "(sum, limits, exposure, target); no KKT certificate is given under limits."]
    if m_max - gmv.ret <= fr.RET_TOL:
        front = fr.Frontier(mu, sigma, [gmv], notes,
                            "Under these limits the minimum-variance portfolio already has the "
                            "highest attainable return: the frontier is that single portfolio.")
    else:
        pts = [gmv]
        for t in np.linspace(gmv.ret, m_max, max(int(n_points), 2))[1:]:
            s, _, msg = _solve(S, m, lim, target=float(t))
            pts.append(point(s, float(t), "SLSQP with weight limits", msg))
        front = fr.Frontier(mu, sigma, pts, notes)
    if rf is None:
        return front
    front.rf = float(rf)
    if m_max <= rf + fr.RET_TOL:
        front.tangency_note = ("no portfolio allowed by the limits has an estimated return "
                               "above the risk-free rate: there is no tangency portfolio")
        return front
    s, _, msg = _solve(S, m, lim, sharpe_rf=float(rf))
    tp = point(s, None, "SLSQP with weight limits (homogeneous max-Sharpe)", msg)
    if not tp.ok:
        front.tangency_note = "max-Sharpe portfolio under the limits not found: " + tp.message
        return front
    pts = front.points
    pos = next((i for i, p in enumerate(pts) if i > 0 and (p.ret if p.ok else p.target) > tp.ret),
               len(pts))
    pts.insert(pos, tp)
    front.tangency = tp
    return front
