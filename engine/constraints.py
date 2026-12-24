"""
Weight limits and short selling for the Markowitz frontier.

What the limits apply to: the RISKY portfolio w (the titles, Σw = 1). On the
capital market line the investor holds α·w and 1 − α at r_f; the limits are
those of w. With a gross-exposure limit, borrowing at r_f (α > 1) is not
offered, so the whole allocation α·w also has Σ|α w| ≤ L.

With the defaults (every weight in [0, 1], no short selling) nothing here is
used: frontier.compute_frontier runs the original long-only engine.

Problem (all constraints linear, objective convex quadratic):
    min w'Σw  s.t.  Σw = 1,  lo ≤ w ≤ hi,  [Σ|w| ≤ L],  [μ'w − c·short(w) = m]
Short selling: w = u − v with u, v ≥ 0, Σ(u + v) ≤ L. A positive borrow cost c
makes holding u_i > 0 and v_i > 0 together strictly worse, so at the optimum
min(u_i, v_i) = 0 and v is the real short position; this is checked, and the
exposures and the cost are always recomputed from w itself, never from u, v.
Max Sharpe: the homogeneous transform y = κw (κ ≥ 0, no artificial bounds)
    min y'Σy  s.t.  (μ − r_f)'y − c'v_y = 1,  Σy = κ,  lo κ ≤ y ≤ hi κ,
                    Σ(u_y + v_y) ≤ L κ,          then w = y / κ.
Each problem is solved with Clarabel (interior-point convex QP; SLSQP with
analytic gradients as fallback) and accepted only with a KKT certificate: primal feasibility,
stationarity with multipliers of the active constraints (NNLS), their
non-negativity (dual feasibility) and complementarity. For a convex problem
these conditions prove the global optimum.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FEAS_TOL = 1e-8                    # primal feasibility
ACT_TOL = 1e-6                     # a constraint within this may carry a multiplier
KKT_TOL = 1e-6                     # stationarity residual, relative to the gradient


@dataclass(frozen=True)
class Limits:
    lo: tuple                       # minimum weight of each title (fraction; < 0 = short)
    hi: tuple                       # maximum weight of each title
    gross: float | None = None      # maximum Σ|w| (None: no limit)
    borrow_cost: float = 0.0        # annual cost of the short notional (fraction)

    @property
    def is_default(self) -> bool:
        return (all(x == 0.0 for x in self.lo) and all(x == 1.0 for x in self.hi)
                and self.gross is None and self.borrow_cost == 0.0)

    @property
    def short(self) -> bool:
        return min(self.lo) < 0

    def describe(self) -> str:
        txt = (f"limits on the risky portfolio: Σw = 1 · weights between {min(self.lo):.0%} "
               f"and {max(self.hi):.0%}")
        if len(set(self.lo)) > 1 or len(set(self.hi)) > 1:
            txt += " (per-asset limits)"
        if self.gross is not None:
            txt += f" · gross exposure Σ|w| ≤ {self.gross:.0%} (no borrowing at r_f)"
        if self.borrow_cost:
            txt += f" · short borrow cost {self.borrow_cost:.2%} p.a."
        return txt

    def to_dict(self) -> dict:
        return {"lo": list(self.lo), "hi": list(self.hi), "gross": self.gross,
                "borrow_cost": self.borrow_cost}


def make(n: int, lo=0.0, hi=1.0, per_title: dict | None = None, names=None,
         gross: float | None = None, borrow_cost: float = 0.0,
         allow_short: bool = False) -> Limits:
    """Limits for n titles: global lo/hi, overridden per title by
    per_title = {name: (lo or None, hi or None)}. Without short selling every
    minimum is at least 0 (a negative entry is raised to 0) and there is no
    gross limit or borrow cost."""
    los, his = [float(lo)] * n, [float(hi)] * n
    for i, t in enumerate(names or []):
        if per_title and t in per_title:
            a, b = per_title[t]
            los[i] = float(a) if a is not None else los[i]
            his[i] = float(b) if b is not None else his[i]
    if not allow_short:
        los = [max(x, 0.0) for x in los]
        gross, borrow_cost = None, 0.0
    return Limits(tuple(los), tuple(his), None if gross is None else float(gross),
                  float(borrow_cost))


def min_gross(lim: Limits):
    """Least Σ|w| of a portfolio meeting Σw = 1 and lo ≤ w ≤ hi (LP), or None
    if there is none."""
    from scipy.optimize import linprog
    n = len(lim.lo)
    lo, hi = np.array(lim.lo), np.array(lim.hi)
    # x = [u, v]: w = u − v, Σ(u+v) minimal, lo ≤ u − v ≤ hi
    A_ub = np.block([[-np.eye(n), np.eye(n)], [np.eye(n), -np.eye(n)]])
    b_ub = np.r_[-lo, hi]
    r = linprog(np.ones(2 * n), A_ub=A_ub, b_ub=b_ub,
                A_eq=np.r_[np.ones(n), -np.ones(n)][None, :], b_eq=[1.0],
                bounds=[(0, None)] * (2 * n), method="highs")
    return float(r.fun) if r.status == 0 else None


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
    if out or lim.gross is None:
        return out
    g = min_gross(lim)
    if g is not None and g > lim.gross + 1e-9:
        out.append(f"the limits force a gross exposure of at least {g:.0%}, above the "
                   f"maximum {lim.gross:.0%}")
    return out


# --- the problem in matrix form ------------------------------------------------------------------
class _QP:
    """Variables x = [u (n), v (n, only with short selling), κ]; w = u − v.
    min (w'Σw) s.t. A x = b, G x ≤ h (h = 0 except the fixed rows), x ≥ 0."""

    def __init__(self, S, mu, lim: Limits, rf=None, target=None):
        n = len(mu)
        self.n, self.S, self.mu = n, S, mu
        self.short = lim.short or lim.gross is not None
        lo, hi = np.array(lim.lo), np.array(lim.hi)
        c = np.full(n, lim.borrow_cost)
        I = np.eye(n)
        Z = np.zeros((n, 1))
        if self.short:
            self.P = np.hstack([I, -I, Z])                      # w = P x
            cost = np.r_[np.zeros(n), c, 0.0]                   # c'v
        else:
            self.P = np.hstack([I, Z])
            cost = np.zeros(n + 1)
        P = self.P
        nx = P.shape[1]
        kcol = np.zeros(nx)
        kcol[-1] = 1.0
        A, b = [], []
        if rf is None:                                          # κ = 1, Σw = 1
            A += [kcol, np.ones(n) @ P]
            b += [1.0, 1.0]
            if target is not None:
                A.append(mu @ P - cost)
                b.append(float(target))
        else:                                                   # homogeneous max Sharpe
            A += [(mu - rf) @ P - cost, np.ones(n) @ P - kcol]
            b += [1.0, 0.0]
        G = [np.outer(lo, kcol) - P, P - np.outer(hi, kcol)]   # lo κ ≤ w ≤ hi κ
        if lim.gross is not None:
            G.append((np.r_[np.ones(2 * n), 0.0] - lim.gross * kcol)[None, :])
        self.A, self.b = np.array(A), np.array(b)
        self.G = np.vstack(G)
        self.cost = cost
        self.target_row = (len(b) - 1) if (rf is None and target is not None) else None
        self._cache = {}                 # solver matrices, shared by with_target() copies
        self.duals = None

    def with_target(self, target):
        """The same problem for another target return: only b changes, the
        matrices (and the solver data built from them) are reused."""
        import copy
        q = copy.copy(self)
        q.b = self.b.copy()
        q.b[self.target_row] = float(target)
        q.duals = None
        return q

    def w(self, x):
        return self.P @ x

    def f(self, x):
        w = self.P @ x
        return float(w @ self.S @ w)

    def grad(self, x):
        return self.P.T @ (2.0 * self.S @ (self.P @ x))

    def solve(self, x0):
        """Clarabel (interior-point convex QP, high accuracy); SLSQP if it is not
        available or does not solve. The result is certified by kkt() anyway."""
        try:
            return self._clarabel()
        except Exception:                                            # noqa: BLE001
            return self._slsqp(x0)

    def _clarabel(self, tight=False):
        import clarabel
        from scipy import sparse
        nx = self.P.shape[1]
        n, k, g = self.n, len(self.b), len(self.G)
        # With short selling the solver works on [w (free), x] with w = P x:
        # the objective w'Σw has n²/2 non-zeros instead of 2n² for the
        # quadratic form in (u, v). The constraints keep their coefficients on
        # x, so the duals of A, G and x ≥ 0 are the multipliers of THIS
        # problem as well (the duals of the linking rows w − P x = 0 equal
        # −2Σw and drop out of the stationarity in x).
        ext = self.short
        if "clarabel" not in self._cache:          # built once per set of limits
            if ext:
                Pq = sparse.block_diag([sparse.csc_matrix(np.triu(2.0 * self.S)),
                                        sparse.csc_matrix((nx, nx))], format="csc")
                Z = np.zeros
                A = sparse.csc_matrix(np.vstack([
                    np.hstack([Z((k, n)), self.A]),
                    np.hstack([np.eye(n), -self.P]),
                    np.hstack([Z((g, n)), self.G]),
                    np.hstack([Z((nx, n)), -np.eye(nx)])]))
                n_eq = k + n
            else:
                Pq = sparse.csc_matrix(np.triu(2.0 * self.P.T @ self.S @ self.P))
                A = sparse.csc_matrix(np.vstack([self.A, self.G, -np.eye(nx)]))
                n_eq = k
            st = clarabel.DefaultSettings()
            st.verbose = False
            # 1e-10: tighter tolerances sit at the floating-point floor and cost ~4x
            # the iterations; optimality is certified independently by kkt() anyway
            st.tol_gap_abs = st.tol_gap_rel = st.tol_feas = 1e-10
            st.tol_ktratio = 1e-10
            cones = [clarabel.ZeroConeT(n_eq), clarabel.NonnegativeConeT(g + nx)]
            self._cache["clarabel"] = (Pq, A, st, cones)
        Pq, A, st, cones = self._cache["clarabel"]
        if tight:                                  # a refinement after a failed certificate
            st = clarabel.DefaultSettings()
            st.verbose = False
            st.tol_gap_abs = st.tol_gap_rel = st.tol_feas = 1e-12
            st.tol_ktratio = 1e-10
        b = np.r_[self.b, np.zeros(n if ext else 0), np.zeros(g), np.zeros(nx)]
        sol = clarabel.DefaultSolver(Pq, np.zeros(Pq.shape[0]), A, b, cones, st)
        r = sol.solve()
        if str(r.status) not in ("Solved", "AlmostSolved"):
            raise RuntimeError(str(r.status))
        x = np.maximum(np.asarray(r.x, float)[n if ext else 0:], 0.0)
        z = np.asarray(r.z, float)
        o = k + (n if ext else 0)
        self.duals = {"x": x.copy(), "eq": z[:k], "G": z[o:o + g], "x_lb": z[o + g:]}
        return x, True, f"Clarabel: {r.status}"

    def _slsqp(self, x0):
        from scipy.optimize import minimize
        A, b, G = self.A, self.b, self.G
        cons = [{"type": "eq", "fun": lambda x: A @ x - b, "jac": lambda x: A},
                {"type": "ineq", "fun": lambda x: -(G @ x), "jac": lambda x: -G}]
        r = minimize(self.f, x0, jac=self.grad, method="SLSQP",
                     bounds=[(0.0, None)] * len(x0), constraints=cons,
                     options={"maxiter": 3000, "ftol": 1e-16})
        x = np.maximum(np.asarray(r.x, float), 0.0)
        return x, bool(r.success), str(r.message)

    def kkt(self, x) -> dict:
        """Certificate of global optimality (convex problem). The multipliers
        are the solver's duals when it is Clarabel and x is its solution (a
        direct check of stationarity, signs and complementarity); otherwise
        they are fitted by non-negative least squares on the active constraints."""
        from scipy.optimize import nnls
        A, b, G = self.A, self.b, self.G
        eq_err = float(np.abs(A @ x - b).max())
        g_val = G @ x
        ineq_err = float(max(g_val.max(initial=0.0), 0.0))
        feas = eq_err <= FEAS_TOL and ineq_err <= FEAS_TOL and x.min() >= -FEAS_TOL
        d = self.duals
        xs = None if d is None else d["x"]
        same = xs is not None and np.abs(xs - x).max(initial=0.0) <= 1e-9
        if xs is not None and not same and self.short:
            # x may be the solver's point with the overlap of u and v removed
            # (same w, real long and short parts): certify the solver's point,
            # provided that overlap is negligible; feasibility is checked on x
            n = self.n
            wv = self.P @ xs
            rebuilt = np.r_[np.maximum(wv, 0.0), np.maximum(-wv, 0.0), xs[-1]]
            same = (np.abs(rebuilt - x).max(initial=0.0) <= 1e-12
                    and float(np.minimum(xs[:n], xs[n:2 * n]).max()) <= 1e-7)
        if same:
            g = self.grad(xs)
            gv = G @ xs
            scale = max(1.0, float(np.abs(g).max()))
            res = g + A.T @ d["eq"] + G.T @ d["G"] - d["x_lb"]
            stat = float(np.linalg.norm(res)) / scale
            signs = (d["G"].min(initial=0.0) >= -1e-9 * scale
                     and d["x_lb"].min(initial=0.0) >= -1e-9 * scale)
            comp = signs and max(float(np.max(np.maximum(d["G"], 0) * np.maximum(-gv, 0),
                                              initial=0.0)),
                                 float(np.max(np.maximum(d["x_lb"], 0) * np.maximum(xs, 0),
                                              initial=0.0))) <= 1e-9 * scale
            if self.short and self.cost.any():
                n = self.n
                comp = comp and float(np.minimum(xs[:n], xs[n:2 * n]).max()) <= 1e-7
            if feas and stat <= KKT_TOL and comp:
                return {"feasible": feas, "stationarity": stat, "complementary": comp,
                        "certified": True, "eq_error": eq_err, "ineq_error": ineq_err,
                        "multipliers": "solver duals"}
        act_g = g_val >= -ACT_TOL
        act_x = x <= ACT_TOL
        # ∇f + A'λ + G_act'μ − e_act'ν = 0,  μ, ν ≥ 0,  λ free (λ = λ⁺ − λ⁻)
        nx = len(x)
        M = np.hstack([A.T, -A.T, G[act_g].T, -np.eye(nx)[:, act_x]])
        g = self.grad(x)
        mult, res = nnls(M, -g, maxiter=50 * M.shape[1])
        scale = max(1.0, float(np.abs(g).max()))
        stat = res / scale
        # complementarity: multiplier x slack of every constraint given a multiplier
        k = 2 * len(b)
        slack = np.r_[-g_val[act_g], x[act_x]]
        comp = float(np.max(mult[k:] * slack, initial=0.0)) <= 1e-9 * scale
        if self.short and self.cost.any():                       # no artificial u and v together
            n = self.n
            comp = comp and float(np.minimum(x[:n], x[n:2 * n]).max()) <= 1e-7
        return {"feasible": feas, "stationarity": stat, "complementary": comp,
                "certified": bool(feas and stat <= KKT_TOL and comp),
                "eq_error": eq_err, "ineq_error": ineq_err}

    def start(self, w0=None, k=1.0):
        n = self.n
        w0 = np.full(n, 1.0 / n) if w0 is None else np.asarray(w0, float)
        parts = [np.maximum(w0, 0.0)] + ([np.maximum(-w0, 0.0)] if self.short else [])
        return np.r_[np.concatenate(parts) * k, k]


def _net(w, mu, lim: Limits):
    """Expected return net of the short borrow cost, from the weights."""
    return float(mu @ w - lim.borrow_cost * np.maximum(-w, 0.0).sum())


def max_return(mu, lim: Limits):
    """Highest net expected return under the limits (LP), with its weights."""
    from scipy.optimize import linprog
    q = _QP(np.zeros((len(mu), len(mu))), mu, lim)
    obj = -(mu @ q.P - q.cost)
    r = linprog(obj, A_ub=q.G, b_ub=np.zeros(len(q.G)), A_eq=q.A, b_eq=q.b,
                bounds=[(0, None)] * q.P.shape[1], method="highs")
    if r.status != 0:
        return None, None
    w = q.w(r.x)
    return _net(w, mu, lim), w


def solve(S, mu, lim: Limits, target=None, rf=None, w0=None, qp=None):
    """(weights, info) of the minimum-variance (target) or max-Sharpe (rf)
    portfolio under the limits; weights None when not certified. qp: a
    prebuilt _QP of the same limits with a target row (reused along the
    frontier: only the target changes)."""
    q = (qp.with_target(target) if qp is not None and target is not None and rf is None
         else _QP(S, mu, lim, rf=rf, target=target))
    k0 = 1.0
    if rf is not None:                       # scale the start onto (μ − r_f)'y = 1
        ws = np.full(len(mu), 1.0 / len(mu)) if w0 is None else np.asarray(w0, float)
        ex = _net(ws, mu, lim) - rf
        k0 = 1.0 / ex if ex > 1e-6 else 1.0
    x, ok, msg = q.solve(q.start(w0, k0))
    if q.short:                     # u, v rebuilt from w: real long and short parts only
        k = x[-1]
        w = q.w(x)
        x = np.r_[np.maximum(w, 0.0), np.maximum(-w, 0.0), k]
    cert = q.kkt(x)
    if not cert["certified"] and msg.startswith("Clarabel"):
        try:                                       # once more at the floating-point floor
            x2, ok2, msg2 = q._clarabel(tight=True)
            if q.short:
                w2 = q.w(x2)
                x2 = np.r_[np.maximum(w2, 0.0), np.maximum(-w2, 0.0), x2[-1]]
            cert2 = q.kkt(x2)
            if cert2["certified"]:
                x, ok, msg, cert = x2, ok2, msg2 + " (tight tolerances)", cert2
        except Exception:                                            # noqa: BLE001
            pass
    info = {"converged": ok, "message": msg, **cert}
    if not cert["certified"]:
        return None, info
    k = x[-1]
    if k <= 1e-12:
        info["certified"] = False
        info["message"] = "unbounded (κ = 0)"
        return None, info
    return q.w(x) / k, info


def check(w, lim: Limits, mu=None, target=None) -> dict:
    lo, hi = np.array(lim.lo), np.array(lim.hi)
    c = {"sum error": float(abs(w.sum() - 1.0)),
         "below min": float(max(0.0, (lo - w).max())),
         "above max": float(max(0.0, (w - hi).max())),
         "gross": float(np.abs(w).sum())}
    c["gross excess"] = (max(0.0, c["gross"] - lim.gross) if lim.gross is not None else 0.0)
    c["target error"] = (abs(_net(w, mu, lim) - target) if target is not None else 0.0)
    c["ok"] = all(c[k] <= 1e-6 for k in ("sum error", "below min", "above max",
                                          "gross excess", "target error"))
    return c


def exposures(w: pd.Series) -> dict:
    """Long, short (negative), net and gross exposure of the weights."""
    w = w.astype(float)
    long_, short = float(w[w > 0].sum()), float(w[w < 0].sum())
    return {"long": long_, "short": short, "net": long_ + short, "gross": long_ - short}


# --- frontier with limits --------------------------------------------------------------------------
def point(mu: pd.Series, sigma: pd.DataFrame, lim: Limits, target=None, rf=None, w0=None,
          qp=None):
    """frontier.Point under the limits (verified and KKT-certified, or failed)."""
    from engine import frontier as fr
    names = list(mu.index)
    m = mu.to_numpy(float)
    S = sigma.loc[names, names].to_numpy(float)
    w, info = solve(S, m, lim, target=target, rf=rf, w0=w0, qp=qp)
    tgt = np.nan if target is None else float(target)
    if w is None:
        why = ("optimality not certified (KKT): " + info["message"]
               if info.get("feasible") else "no feasible solution: " + info["message"])
        return fr.Point(target=tgt, weights=None, ret=np.nan, vol=np.nan, ok=False,
                        message=why)
    chk = check(w, lim, m, target)
    if not chk["ok"]:
        return fr.Point(target=tgt, weights=None, ret=np.nan, vol=np.nan, ok=False,
                        message=f"verification failed {chk}")
    ret = _net(w, m, lim)
    return fr.Point(target=ret if target is None else float(target),
                    weights=pd.Series(w, index=names), ret=ret,
                    vol=float(np.sqrt(max(w @ S @ w, 0.0))), ok=True, message="",
                    certified=True, unique=None, checks={**chk, **info},
                    method="convex QP + KKT certificate (weight limits)")


def compute(mu: pd.Series, sigma: pd.DataFrame, lim: Limits, n_points: int, rf=None):
    """frontier.Frontier under the limits: GMV first, then increasing targets up
    to the highest attainable net return; max Sharpe inserted among them."""
    from engine import frontier as fr
    names = list(mu.index)
    why = feasibility(lim, names)
    if why:
        raise fr.FrontierError("The weight limits cannot all be met: " + "; ".join(why) + ".")
    m = mu.to_numpy(float)
    gmv = point(mu, sigma, lim)
    if not gmv.ok:
        raise fr.FrontierError("The minimum-variance portfolio under the weight limits could "
                               "not be computed: " + gmv.message)
    m_max, _ = max_return(m, lim)
    notes = fr.structure_notes(sigma) + ["Weight " + lim.describe() + "."]
    if m_max is None or m_max - gmv.ret <= fr.RET_TOL:
        front = fr.Frontier(mu, sigma, [gmv], notes,
                            "Under these limits the minimum-variance portfolio already has the "
                            "highest attainable return: the frontier is that single portfolio.")
    else:
        pts, prev = [gmv], gmv.weights.to_numpy()
        S = sigma.loc[names, names].to_numpy(float)
        qp = _QP(S, m, lim, target=float(gmv.ret))      # matrices built once
        for t in np.linspace(gmv.ret, m_max, max(int(n_points), 2))[1:]:
            p = point(mu, sigma, lim, target=float(t), w0=prev, qp=qp)
            pts.append(p)
            if p.ok:
                prev = p.weights.to_numpy()
        front = fr.Frontier(mu, sigma, pts, notes)
    front.limits = lim
    if rf is None:
        return front
    front.rf = float(rf)
    if m_max is None or m_max <= rf + fr.RET_TOL:
        front.tangency_note = ("no portfolio allowed by the limits has an estimated return "
                               "above the risk-free rate: there is no tangency portfolio")
        return front
    best = max(front.ok_points, key=lambda p: p.sharpe(rf))
    tp = point(mu, sigma, lim, rf=float(rf), w0=best.weights.to_numpy())
    if not tp.ok:
        front.tangency_note = "max-Sharpe portfolio under the limits not found: " + tp.message
        return front
    pts = front.points
    pos = next((i for i, p in enumerate(pts) if i > 0 and (p.ret if p.ok else p.target) > tp.ret),
               len(pts))
    pts.insert(pos, tp)
    front.tangency = tp
    return front
