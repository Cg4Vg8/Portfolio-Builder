"""
Markowitz mean-variance optimisation (no UI). This is the only optimisation
engine of the app (ohlcv_app.py imports it as `op`).

Notation (see the README tab):
  R      T x n panel of one-period linear returns (rows = dates, columns = securities)
  mu     expected linear returns,  mu_hat = 1_T' R / T                       (sample mean)
  Sigma  covariance matrix,        Sigma_hat = Y'Y / (T - 1),  Y = R - 1_T mu_hat
  w      portfolio weights,  r_pi = w'r,  E[r_pi] = w'mu,  V[r_pi] = w'Sigma w
  r_f    risk-free rate;  SR = (E[r_pi] - r_f) / sqrt(V[r_pi])

mu and Sigma are annualised from daily data (x 252). mu_hat is the arithmetic
historical mean: an estimate of the expected return, not a forecast, and a
very noisy one. Problems are solved numerically (SLSQP) because of the
constraints; without constraints the solutions coincide with the closed forms
(minimum variance and tangency).

Speed: SLSQP gets analytic gradients of every objective and constraint, and
when no weight can be negative the solver works on w directly.

Short positions and the gross-exposure cap: when shorting is allowed the
weights are written as w = u - v with u, v >= 0 (long and short parts). For any such split
u + v >= |w| element-wise, with equality for the canonical split
u = max(w, 0), v = max(-w, 0). Hence the linear constraint sum(u + v) <= G
admits exactly the portfolios with sum|w| <= G: every such w can be written
with its canonical split, and any split satisfying it has sum|w| <= G.

Solver results are checked, not trusted: every candidate is re-evaluated
against all constraints in weight space, each in its OWN units (weights,
returns, volatility - not variance -, beta), with the tolerance FEAS_TOL. The
solver sees the volatility cap as w'Sigma w <= vol_max^2 (smooth), but a
violation of 4e-7 in variance can be 2e-5 in volatility, so acceptance is
decided on the volatility itself. A result is
  * "converged"  - SLSQP reported success and all constraints hold;
  * "feasible"   - all constraints hold but SLSQP did not report success
                   (the point is valid but may be sub-optimal);
  * failure      - no start produced a point satisfying the constraints.
A failure is reported as InfeasibleError only when infeasibility is proven
(contradictory limits, a linear programme that HiGHS proves infeasible, or a
convex sub-problem that converged and shows a limit cannot be met); otherwise
as SolverError (numerical failure: the constraints may or may not be
compatible).

Methods and what a solution certifies (SolveStatus.method / optimality / unique):
  * Max return with linear constraints only (no volatility cap): a linear
    programme solved with scipy.optimize.linprog(method="highs"): GLOBAL
    optimum (not necessarily unique: ties in mu). With a volatility cap: SLSQP
    on the convex problem.
  * Min volatility, target return, target volatility, max return with a
    volatility cap: convex problems, SLSQP; a converged point is a GLOBAL
    optimum (KKT point of a convex problem), unique when Sigma is positive
    definite (strictly convex objective) - for the min-variance objectives.
  * Max Sharpe: when some allowed portfolio beats r_f, the ratio is maximised
    through the convex transformation y = kappa w, kappa > 0 (Cornuejols &
    Tutuncu): min y'Sigma y  s.t.  (mu - r_f)'y = 1,  1'y = net kappa,
    lo kappa <= y <= hi kappa, group sums <= cap kappa, sum|y| <= G kappa,
    beta_min kappa <= beta'y <= beta_max kappa, mu'y >= ret_min kappa,
    sqrt(y'Sigma y) <= vol_max kappa (a second-order cone); w = y / kappa.
    Every supported constraint is homogeneous in (y, kappa), so the problem is
    convex and a converged point is the GLOBAL maximum of the Sharpe ratio
    (unique when Sigma is positive definite). If it does not converge, the
    ratio itself is maximised with multi-start SLSQP (explicit FALLBACK:
    local optimum, reported as such).
  * Risk parity with limits: non-convex, local optimum.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def minimize(*args, **kwargs):
    """scipy.optimize.minimize, imported on first use (keeps the app start fast)."""
    from scipy.optimize import minimize as _minimize
    return _minimize(*args, **kwargs)

PERIODS_PER_YEAR = 252
FEAS_TOL = 1e-6          # max constraint violation accepted (weights are fractions)


class OptimizationError(RuntimeError):
    """Base class: the optimisation produced no usable portfolio."""


class InfeasibleError(OptimizationError):
    """The constraints are proven to be incompatible."""


class SolverError(OptimizationError):
    """The solver found no feasible point, but infeasibility is NOT proven."""


class ObjectiveNotApplicable(OptimizationError):
    """The app chooses not to optimise this objective for these inputs."""


# --- Estimation -----------------------------------------------------------------------
def returns_panel(prices: pd.DataFrame) -> pd.DataFrame:
    """T x n panel of linear returns r_t = P_t / P_{t-1} - 1 between consecutive
    rows of `prices`. Missing prices are never filled (explicitly
    fill_method=None, also on pandas versions whose default pads): a return
    touching a missing price is NaN and its row is dropped. Callers align the
    prices on common dates first (see portfolio.prepare_panel)."""
    return prices.sort_index().pct_change(fill_method=None).dropna(how="any")


def sample_estimates(R: pd.DataFrame, ppy: int = PERIODS_PER_YEAR):
    """Annualised sample mean vector and covariance matrix of the panel R
    (arithmetic mean of daily linear returns x ppy; covariance x ppy)."""
    mu = R.mean() * ppy                       # mu_hat = 1'R / T, annualised
    Y = R - R.mean()                          # demeaned returns
    sigma = (Y.T @ Y) / (len(R) - 1) * ppy    # Sigma_hat = Y'Y / (T-1), annualised
    return mu, sigma


def beta_vs(R: pd.DataFrame, r_bench: pd.Series) -> pd.Series:
    """beta_j = Cov[r_j, r_B] / V[r_B] for every column of R. Raises ValueError
    if the benchmark has no variance on the dates of R."""
    rb = r_bench.reindex(R.index)
    var = rb.var()
    if not np.isfinite(var) or var <= 1e-18:
        raise ValueError("The benchmark has zero variance: beta is undefined.")
    return R.apply(lambda c: c.cov(rb)) / var


# --- Constraints ----------------------------------------------------------------------
@dataclass
class Constraints:
    """Rules every portfolio must satisfy. Weights are fractions (0.10 = 10%)."""
    lower: dict = field(default_factory=dict)   # per-asset minimum weight
    upper: dict = field(default_factory=dict)   # per-asset maximum weight
    net: float = 1.0                            # sum of weights (1 = fully invested)
    gross_max: float | None = None              # sum |w|  (only matters with shorts)
    vol_max: float | None = None                # annualised volatility cap
    ret_min: float | None = None                # minimum expected return
    beta_min: float | None = None               # portfolio beta vs benchmark
    beta_max: float | None = None
    groups: dict = field(default_factory=dict)  # group -> (list of tickers, max weight)


@dataclass
class SolveStatus:
    """How a portfolio was obtained (see the module docstring)."""
    status: str                 # "converged" or "feasible"
    max_violation: float        # largest constraint violation of the returned weights
    n_starts: int               # starting points tried
    n_feasible: int             # starts ending at a feasible point
    n_converged: int            # of which SLSQP reported success
    message: str = ""
    method: str = "SLSQP"       # how it was solved (see the module docstring)
    optimality: str = "local"   # "global" (convex / LP, converged) or "local"
    unique: bool | None = None  # True: strictly convex objective; None: not established

    def describe(self) -> str:
        what = {"global": "global optimum", "local": "local optimum"}.get(self.optimality,
                                                                         self.optimality)
        if self.status != "converged":
            what = "feasible point, optimality not established"
        uniq = {True: " · unique (Σ positive definite)",
                False: " · not unique",
                None: ""}[self.unique]
        starts = (f", {self.n_converged}/{self.n_starts} starts converged"
                  if self.method.startswith("SLSQP") or "SLSQP" in self.method else "")
        return f"{self.status} — {what} ({self.method}{starts}){uniq}"

    @property
    def converged(self) -> bool:
        return self.status == "converged"


# --- Optimiser -----------------------------------------------------------------------
class MeanVariance:
    def __init__(self, mu: pd.Series, sigma: pd.DataFrame, rf: float = 0.0,
                 cons: Constraints | None = None, betas: pd.Series | None = None):
        self.tickers = list(mu.index)
        self.n = len(self.tickers)
        missing = [t for t in self.tickers if t not in sigma.index or t not in sigma.columns]
        if missing:
            raise OptimizationError("Covariance matrix not aligned with the expected "
                                    "returns: missing " + ", ".join(missing) + ".")
        self.mu = mu.to_numpy(float)
        S = sigma.loc[self.tickers, self.tickers].to_numpy(float)
        if not (np.isfinite(self.mu).all() and np.isfinite(S).all()):
            raise OptimizationError("Expected returns or covariances contain NaN/inf.")
        self.S = (S + S.T) / 2
        self.rf = float(rf)
        self.c = cons or Constraints()
        self.betas = None if betas is None else betas.reindex(self.tickers).to_numpy(float)
        if self.betas is not None and not np.isfinite(self.betas).all():
            raise OptimizationError("Betas contain NaN/inf (benchmark not aligned?).")
        self.last_status: SolveStatus | None = None
        # speed: random starting points per solve, warm starts (weights tried first,
        # e.g. the previous rebalance in a backtest) and the results of the problems
        # that do not depend on arguments, solved once per instance
        self.n_starts = 8
        self.warm: list = []
        self._memo: dict = {}
        lo = np.array([self.c.lower.get(t, 0.0) for t in self.tickers], float)
        hi = np.array([self.c.upper.get(t, 1.0) for t in self.tickers], float)
        # --- infeasibility that is proven without solving anything
        if (lo > hi + 1e-12).any():
            bad = [t for t, a, b in zip(self.tickers, lo, hi) if a > b]
            raise InfeasibleError(f"Minimum weight above maximum for: {', '.join(bad)}.")
        self.lo, self.hi = lo, hi
        # long/short split w = u - v only when a weight can be negative; otherwise the
        # solver works on w directly (half the variables, much faster)
        self.split = bool((lo < 0).any())
        if self.lo.sum() > self.c.net + 1e-9 or self.hi.sum() < self.c.net - 1e-9:
            raise InfeasibleError(
                f"The weights cannot sum to {self.c.net:.0%}: the per-asset limits allow "
                f"between {self.lo.sum():.0%} and {self.hi.sum():.0%}.")
        if self.c.gross_max is not None:
            # sum|w| >= |sum w| = net, and the per-asset bounds force a minimum gross
            min_gross = max(abs(self.c.net), float(np.sum(np.maximum(lo, 0) - np.minimum(hi, 0))))
            if self.c.gross_max < min_gross - 1e-9:
                raise InfeasibleError(
                    f"Gross exposure cap {self.c.gross_max:.0%} below the minimum possible "
                    f"{min_gross:.0%} (Σ|w| ≥ |Σw| and the per-asset limits).")

    # metrics
    def ret(self, w) -> float:
        return float(self.mu @ w)

    def vol(self, w) -> float:
        return float(np.sqrt(max(w @ self.S @ w, 0.0)))

    def sharpe(self, w) -> float:
        v = self.vol(w)
        return (self.ret(w) - self.rf) / v if v > 1e-12 else float("nan")

    def violations(self, w) -> dict:
        """Constraint violations of the weights w (only those > 0), in the units
        of each constraint (weights / returns / volatility / beta)."""
        w = np.asarray(w, float)
        c, out = self.c, {}

        def add(name, amount):
            if amount > 0:
                out[name] = float(amount)

        add("sum of weights", abs(w.sum() - c.net))
        add("min weight", float(np.max(self.lo - w, initial=0.0)))
        add("max weight", float(np.max(w - self.hi, initial=0.0)))
        if c.gross_max is not None:
            add("gross exposure", np.abs(w).sum() - c.gross_max)
        if c.vol_max is not None:
            add("max volatility", self.vol(w) - c.vol_max)
        if c.ret_min is not None:
            add("min expected return", c.ret_min - self.ret(w))
        if self.betas is not None and c.beta_min is not None:
            add("min beta", c.beta_min - float(self.betas @ w))
        if self.betas is not None and c.beta_max is not None:
            add("max beta", float(self.betas @ w) - c.beta_max)
        for g, (members, cap) in c.groups.items():
            idx = [self.tickers.index(t) for t in members if t in self.tickers]
            if idx:
                add(f"max weight {g}", float(w[idx].sum()) - cap)
        return out

    # --- solver ---------------------------------------------------------------------
    def _w(self, x):
        return x[:self.n] - x[self.n:] if self.split else x

    def _x(self, w):
        """Solver variables for the weights w (canonical split when shorting)."""
        w = np.asarray(w, float)
        return np.r_[np.maximum(w, 0), np.maximum(-w, 0)] if self.split else w

    def _bounds(self):
        if not self.split:
            return list(zip(self.lo, self.hi))
        # u in [max(lo,0), max(hi,0)], v in [max(-hi,0), max(-lo,0)]
        return [(max(a, 0.0), max(b, 0.0)) for a, b in zip(self.lo, self.hi)] + \
               [(max(-b, 0.0), max(-a, 0.0)) for a, b in zip(self.lo, self.hi)]

    def _specs(self, use_vol=True, use_ret=True, use_beta=True) -> list:
        """Constraints as (scipy constraint on x = [u, v], name, violation(w) in
        the constraint's own units). The per-asset bounds are checked by
        violations() / _check()."""
        c, out, n = self.c, [], self.n
        lin = self._lin
        ones = np.ones(n)
        out.append(({"type": "eq", "fun": lambda x: np.sum(self._w(x)) - c.net,
                     "jac": lambda x: lin(ones)},
                    "sum of weights", lambda w: abs(w.sum() - c.net)))
        if c.gross_max is not None:
            # sum(u + v) >= sum|w|: the solver's form is never looser than the check
            out.append(({"type": "ineq", "fun": lambda x: c.gross_max - np.sum(x),
                         "jac": lambda x: -np.ones(len(x))},
                        "gross exposure", lambda w: np.abs(w).sum() - c.gross_max))
        if use_vol and c.vol_max is not None:
            out.append(({"type": "ineq",
                         "fun": lambda x: c.vol_max ** 2 - self._w(x) @ self.S @ self._w(x),
                         "jac": lambda x: lin(-2.0 * self.S @ self._w(x))},
                        "max volatility", lambda w: self.vol(w) - c.vol_max))
        if use_ret and c.ret_min is not None:
            out.append(({"type": "ineq", "fun": lambda x: self.mu @ self._w(x) - c.ret_min,
                         "jac": lambda x: lin(self.mu)},
                        "min expected return", lambda w: c.ret_min - self.ret(w)))
        if use_beta and self.betas is not None and c.beta_min is not None:
            out.append(({"type": "ineq", "fun": lambda x: self.betas @ self._w(x) - c.beta_min,
                         "jac": lambda x: lin(self.betas)},
                        "min beta", lambda w: c.beta_min - float(self.betas @ w)))
        if use_beta and self.betas is not None and c.beta_max is not None:
            out.append(({"type": "ineq", "fun": lambda x: c.beta_max - self.betas @ self._w(x),
                         "jac": lambda x: lin(-self.betas)},
                        "max beta", lambda w: float(self.betas @ w) - c.beta_max))
        for g, (members, cap) in c.groups.items():
            idx = [self.tickers.index(t) for t in members if t in self.tickers]
            if not idx:
                continue
            ind = np.zeros(n)
            ind[idx] = 1.0
            out.append(({"type": "ineq",
                         "fun": lambda x, idx=idx, cap=cap: cap - np.sum(self._w(x)[idx]),
                         "jac": lambda x, ind=ind: lin(-ind)},
                        f"max weight {g}",
                        lambda w, idx=idx, cap=cap: float(np.sum(w[idx])) - cap))
        return out

    def _lin(self, g):
        """Gradient wrt the solver variables of a function of w with gradient g
        (x = [u, v], w = u - v when shorting; x = w otherwise)."""
        g = np.asarray(g, float)
        return np.r_[g, -g] if self.split else g

    def _pd(self) -> bool:
        """Sigma positive definite (the min-variance objectives are strictly convex)."""
        if "pd" not in self._memo:
            ev = np.linalg.eigvalsh(self.S)
            self._memo["pd"] = bool(ev.min() > 1e-12 * max(ev.max(), 1e-300))
        return self._memo["pd"]

    def _lp(self, cvec, use_ret: bool = True, use_beta: bool = True):
        """min cvec'w over the LINEAR constraints (bounds, sum w, gross exposure,
        groups and, optionally, the min return and the beta range) with HiGHS.
        Returns the scipy OptimizeResult (status 0 optimal, 2 infeasible)."""
        from scipy.optimize import linprog
        n, c = self.n, self.c
        A, b = [], []

        def ub(row_w, rhs):                         # row_w' w <= rhs
            A.append(self._lin(row_w))
            b.append(rhs)
        if c.gross_max is not None:
            if self.split:                          # sum(u + v) <= G
                A.append(np.ones(2 * n))
                b.append(c.gross_max)
            else:                                   # w >= 0: sum|w| = sum w
                ub(np.ones(n), c.gross_max)
        if use_ret and c.ret_min is not None:
            ub(-self.mu, -c.ret_min)
        if use_beta and self.betas is not None:
            if c.beta_min is not None:
                ub(-self.betas, -c.beta_min)
            if c.beta_max is not None:
                ub(self.betas, c.beta_max)
        for members, cap in c.groups.values():
            idx = [self.tickers.index(t) for t in members if t in self.tickers]
            if idx:
                ind = np.zeros(n)
                ind[idx] = 1.0
                ub(ind, cap)
        return linprog(self._lin(cvec), A_ub=np.array(A) if A else None,
                       b_ub=np.array(b) if b else None,
                       A_eq=self._lin(np.ones(n))[None, :], b_eq=[c.net],
                       bounds=self._bounds(), method="highs")

    def _target_spec(self, target_return: float):
        """Extra constraint of a frontier point: w'mu >= target (return units)."""
        return ({"type": "ineq", "fun": lambda x: self.mu @ self._w(x) - target_return,
                 "jac": lambda x: self._lin(self.mu)},
                "target return", lambda w: target_return - self.ret(w))

    def _check(self, w, specs) -> float:
        """Largest violation of the bounds and of `specs`, each in its own units."""
        w = np.asarray(w, float)
        v = [float(np.max(self.lo - w, initial=0.0)), float(np.max(w - self.hi, initial=0.0))]
        v += [max(float(f(w)), 0.0) for _, _, f in specs]
        return max(v)

    def _run(self, objective, specs, starts=8, extra_starts=(), grad=None):
        """Multi-start SLSQP. A start counts only if its weights satisfy every
        constraint within FEAS_TOL in the constraint's own units.
        Returns (best x or None, SolveStatus or None)."""
        cons = [k for k, _, _ in specs]
        n, c = self.n, self.c
        bounds = self._bounds()
        rng = np.random.default_rng(0)
        lb = np.array([b[0] for b in bounds]); ub = np.array([b[1] for b in bounds])
        x_eq = np.clip(self._x(np.full(n, c.net / n)), lb, ub)
        candidates = [x_eq] + [lb + (ub - lb) * rng.random(len(lb)) for _ in range(starts)]
        for w0 in extra_starts:                     # weights -> solver variables
            candidates.append(np.clip(self._x(w0), lb, ub))
        found = []                                  # (objective, converged, x)
        for x0 in candidates:
            res = minimize(lambda x: objective(self._w(x)), x0, method="SLSQP",
                           jac=None if grad is None else (lambda x: self._lin(grad(self._w(x)))),
                           bounds=bounds, constraints=cons,
                           options={"maxiter": 2000, "ftol": 1e-12})
            x = np.clip(res.x, lb, ub)              # SLSQP may step marginally outside
            if not np.isfinite(x).all():
                continue
            if self._check(self._w(x), specs) <= FEAS_TOL:
                found.append((float(objective(self._w(x))), bool(res.success), x))
        if not found:
            return None, None
        best_obj = min(f[0] for f in found)
        tol = 1e-9 * max(1.0, abs(best_obj))
        conv = [f for f in found if f[1] and f[0] <= best_obj + tol]
        obj, ok, x = min(conv, key=lambda f: f[0]) if conv else min(found, key=lambda f: f[0])
        status = SolveStatus(
            status="converged" if ok else "feasible", max_violation=0.0,
            n_starts=len(candidates), n_feasible=len(found),
            n_converged=sum(1 for f in found if f[1]),
            message="" if ok else ("All constraints hold, but the solver did not report "
                                   "convergence: the portfolio may be sub-optimal."))
        return x, status

    def _diagnose(self) -> list:
        """Reasons the constraints are PROVEN incompatible, from convex
        sub-problems that converged (empty list: nothing proven)."""
        c, reasons, tol = self.c, [], 1e-6
        with_beta = self._specs(use_vol=False, use_ret=False, use_beta=True)
        quad = lambda w: w @ self.S @ w                                      # noqa: E731
        # linear limits: proofs from linear programmes (HiGHS)
        if self._lp(np.zeros(self.n), use_ret=False, use_beta=False).status == 2:
            return ["the per-asset, group and gross-exposure limits cannot all hold "
                    "(linear programme proven infeasible)"]
        if self.betas is not None and (c.beta_min is not None or c.beta_max is not None):
            if c.beta_min is not None:
                r = self._lp(-self.betas, use_ret=False, use_beta=False)
                if r.status == 0 and self.betas @ self._w(r.x) < c.beta_min - tol:
                    reasons.append(f"the highest beta allowed is "
                                   f"{float(self.betas @ self._w(r.x)):.2f} < {c.beta_min:.2f}")
            if c.beta_max is not None:
                r = self._lp(self.betas, use_ret=False, use_beta=False)
                if r.status == 0 and self.betas @ self._w(r.x) > c.beta_max + tol:
                    reasons.append(f"the lowest beta allowed is "
                                   f"{float(self.betas @ self._w(r.x)):.2f} > {c.beta_max:.2f}")
            if not reasons and self._lp(np.zeros(self.n), use_ret=False).status == 2:
                reasons.append("the beta range cannot be met together with the weight limits "
                               "(linear programme proven infeasible)")
        if c.ret_min is not None:
            r = self._lp(-self.mu, use_ret=False)
            if r.status == 0 and self.ret(self._w(r.x)) < c.ret_min - tol:
                reasons.append(f"the highest expected return allowed by the other limits is "
                               f"{self.ret(self._w(r.x)):.2%}, below the {c.ret_min:.2%} minimum")
        if c.vol_max is not None:          # convex QP: a converged minimum is a proof
            x, s = self._run(quad, with_beta, 4)
            if s is not None and s.converged and self.vol(self._w(x)) > c.vol_max + tol:
                reasons.append(f"the lowest volatility allowed by the other limits is "
                               f"{self.vol(self._w(x)):.2%}, above the {c.vol_max:.2%} cap")
        return reasons

    def _solve(self, objective, extra=(), starts=None, extra_starts=(), grad=None,
               convex=False, strictly=False):
        """convex: the problem is convex (a converged point is a global optimum);
        strictly: the objective is strictly convex when Sigma is positive definite."""
        specs = self._specs() + list(extra)
        starts = self.n_starts if starts is None else min(starts, self.n_starts)
        x, status = self._run(objective, specs, starts, list(extra_starts) + list(self.warm),
                              grad)
        if x is None:
            reasons = self._diagnose()
            if reasons:
                raise InfeasibleError("The constraints are incompatible: "
                                      + "; ".join(reasons) + ".")
            raise SolverError(
                "The solver found no portfolio satisfying all the constraints. This is a "
                "numerical failure, not a proof that the constraints are incompatible: try "
                "relaxing some limits (e.g. a higher maximum weight, a higher volatility "
                "cap or a lower minimum return).")
        w = self._w(x)
        w_clean = np.where(np.abs(w) < 1e-6, 0.0, w)     # drop numerical dust...
        if self._check(w_clean, specs) <= FEAS_TOL:
            w = w_clean                                   # ...only if still feasible
        status.max_violation = self._check(w, specs)
        if status.max_violation > FEAS_TOL:               # never declare it feasible
            raise SolverError(f"The final weights violate a constraint by "
                              f"{status.max_violation:.1e} (> {FEAS_TOL:.0e}).")
        if convex and status.converged:
            status.optimality = "global"
            status.method = "SLSQP, convex problem"
            status.unique = True if (strictly and self._pd()) else None
        self.last_status = status
        return w

    def _cached(self, name, solve):
        """Result of an argument-free problem, solved once per instance."""
        if name not in self._memo:
            w = solve()
            self._memo[name] = (w.copy(), self.last_status)
        w, self.last_status = self._memo[name]
        return w.copy()

    # --- objectives -----------------------------------------------------------------
    def min_volatility(self, target_return: float | None = None, starts: int | None = None,
                       extra_starts=()) -> np.ndarray:
        """min w'Sigma w  (s.t. w'mu >= target, when given). The problem is convex
        (quadratic objective, linear / convex constraints), so a few starting
        points suffice."""
        def solve():
            extra = [] if target_return is None else [self._target_spec(target_return)]
            return self._solve(lambda w: w @ self.S @ w, extra, starts=starts,
                               extra_starts=extra_starts, grad=lambda w: 2.0 * self.S @ w,
                               convex=True, strictly=True)
        return self._cached("min_vol", solve) if target_return is None else solve()

    def max_sharpe(self) -> np.ndarray:
        """max (w'mu - r_f) / sqrt(w'Sigma w).

        The ratio is defined whenever the volatility is positive, also when it is
        zero or negative. This app, however, does NOT optimise it when no allowed
        portfolio has an expected return above r_f: the 'best' ratio would then
        be the least negative one, which is not a tangency portfolio and tends
        to favour high risk. That is a choice of the app (ObjectiveNotApplicable),
        made only when the maximum attainable return is known: if the
        max-return problem did not converge nothing is concluded (SolverError)."""
        w_hi = self.max_return()
        best, s_hi = self.ret(w_hi), self.last_status
        if best <= self.rf:
            if s_hi is not None and s_hi.converged:
                raise ObjectiveNotApplicable(
                    f"No allowed portfolio has an expected return above the risk-free rate "
                    f"(highest attainable: {best:.2%}, r_f = {self.rf:.2%}). The Sharpe ratio "
                    "is still defined (≤ 0 here), but this app does not maximise it in that "
                    "case: the result would only be the least negative ratio, not a tangency "
                    "portfolio. Lower the risk-free rate, relax the limits or use Min "
                    "volatility.")
            raise SolverError(
                f"The highest expected return found ({best:.2%}) is not above the risk-free "
                f"rate ({self.rf:.2%}), but the solver did not confirm it is the maximum "
                "(no convergence): it cannot be said whether some allowed portfolio beats "
                "r_f. Max Sharpe not computed — relax the limits and retry, or use Min "
                "volatility.")
        return self._cached("max_sharpe", lambda: self._max_sharpe(w_hi))

    def _sharpe_ratio_slsqp(self, extra_starts=()):
        """Multi-start SLSQP on the ratio itself (local optimum)."""
        def neg_sharpe_grad(w):
            var = max(w @ self.S @ w, 1e-16)
            s = np.sqrt(var)
            return -(self.mu / s - (self.mu @ w - self.rf) * (self.S @ w) / (var * s))
        return self._solve(
            lambda w: -(self.mu @ w - self.rf) / np.sqrt(max(w @ self.S @ w, 1e-16)),
            grad=neg_sharpe_grad, extra_starts=extra_starts)

    def _max_sharpe(self, w_hi) -> np.ndarray:
        try:
            return self.max_sharpe_convex(w_hi)
        except OptimizationError as e:
            w = self._sharpe_ratio_slsqp(extra_starts=[w_hi])
            self.last_status.method = "SLSQP on the ratio (fallback)"
            self.last_status.optimality = "local"
            self.last_status.message = ((self.last_status.message + " ") if
                                        self.last_status.message else "") + (
                f"The convex form did not converge ({e}); the ratio was maximised "
                "directly: a local optimum.")
            return w

    def max_sharpe_convex(self, w_hi=None) -> np.ndarray:
        """Max Sharpe through y = kappa w (see the module docstring). Requires an
        allowed portfolio with an expected return above r_f (w_hi). Raises
        SolverError when no start converges to a feasible point."""
        n, c, S = self.n, self.c, self.S
        ex = self.mu - self.rf
        if w_hi is None:
            w_hi = self.max_return()
        nv = 2 * n if self.split else n
        Jy = np.hstack([np.eye(n), -np.eye(n)]) if self.split else np.eye(n)   # dy/dx
        e_k = np.r_[np.zeros(nv), 1.0]

        def y(z):
            return Jy @ z[:nv]

        def lin(g):                                  # gradient wrt z of f(y), df/dy = g
            return np.r_[g @ Jy, 0.0]
        cons = [{"type": "eq", "fun": lambda z: ex @ y(z) - 1.0, "jac": lambda z: lin(ex)},
                {"type": "eq", "fun": lambda z: y(z).sum() - c.net * z[nv],
                 "jac": lambda z: lin(np.ones(n)) - c.net * e_k},
                {"type": "ineq", "fun": lambda z: self.hi * z[nv] - y(z),
                 "jac": lambda z: np.hstack([-Jy, self.hi[:, None]])},
                {"type": "ineq", "fun": lambda z: y(z) - self.lo * z[nv],
                 "jac": lambda z: np.hstack([Jy, -self.lo[:, None]])}]
        if self.split and c.gross_max is not None:
            cons.append({"type": "ineq", "fun": lambda z: c.gross_max * z[nv] - z[:nv].sum(),
                         "jac": lambda z: np.r_[-np.ones(nv), c.gross_max]})
        for members, cap in c.groups.values():
            idx = [self.tickers.index(t) for t in members if t in self.tickers]
            if idx:
                ind = np.zeros(n)
                ind[idx] = 1.0
                cons.append({"type": "ineq", "fun": lambda z, ind=ind, cap=cap:
                             cap * z[nv] - ind @ y(z),
                             "jac": lambda z, ind=ind, cap=cap: -lin(ind) + cap * e_k})
        if self.betas is not None and c.beta_min is not None:
            cons.append({"type": "ineq", "fun": lambda z: self.betas @ y(z) - c.beta_min * z[nv],
                         "jac": lambda z: lin(self.betas) - c.beta_min * e_k})
        if self.betas is not None and c.beta_max is not None:
            cons.append({"type": "ineq", "fun": lambda z: c.beta_max * z[nv] - self.betas @ y(z),
                         "jac": lambda z: -lin(self.betas) + c.beta_max * e_k})
        if c.ret_min is not None:
            cons.append({"type": "ineq", "fun": lambda z: self.mu @ y(z) - c.ret_min * z[nv],
                         "jac": lambda z: lin(self.mu) - c.ret_min * e_k})
        if c.vol_max is not None:
            def vol_y(z):
                return np.sqrt(max(y(z) @ S @ y(z), 1e-300))
            cons.append({"type": "ineq", "fun": lambda z: c.vol_max * z[nv] - vol_y(z),
                         "jac": lambda z: -lin(S @ y(z) / vol_y(z)) + c.vol_max * e_k})
        bounds = [(0.0, None)] * nv if self.split else [(None, None)] * nv
        bounds = bounds + [(0.0, None)]
        # starts: allowed portfolios with a positive excess return (scaled to (y, kappa))
        starts = [w_hi] + list(self.warm)
        if "min_vol" in self._memo:
            starts.append(self._memo["min_vol"][0])
        found = []
        specs = self._specs()
        for w0 in starts:
            e0 = float(ex @ w0)
            if e0 <= 1e-12 or self._check(w0, specs) > FEAS_TOL:
                continue
            z0 = np.r_[self._x(w0) / e0, 1.0 / e0]
            res = minimize(lambda z: y(z) @ S @ y(z), z0, method="SLSQP",
                           jac=lambda z: lin(2.0 * S @ y(z)), bounds=bounds,
                           constraints=cons, options={"maxiter": 3000, "ftol": 1e-14})
            k = float(res.x[nv]) if np.isfinite(res.x).all() else 0.0
            if k <= 1e-12:
                continue
            w = y(res.x) / k
            if self._check(w, specs) <= FEAS_TOL:
                found.append((-self.sharpe(w), bool(res.success), w))
        conv = [f for f in found if f[1]]
        if not conv:
            raise SolverError("no start of the convex form converged to a feasible point")
        _, _, w = min(conv, key=lambda f: f[0])
        w_clean = np.where(np.abs(w) < 1e-6, 0.0, w)
        if self._check(w_clean, specs) <= FEAS_TOL:
            w = w_clean
        self.last_status = SolveStatus(
            status="converged", max_violation=self._check(w, specs), n_starts=len(starts),
            n_feasible=len(found), n_converged=len(conv),
            method="convex form y = κw, SLSQP", optimality="global",
            unique=True if self._pd() else None)
        return w

    def target_return(self, target: float) -> np.ndarray:
        """Minimum volatility with expected return >= target (the efficient
        portfolio for that return; if the target is below the minimum-variance
        portfolio's return, that portfolio is returned)."""
        return self.min_volatility(target_return=target)

    def target_volatility(self, target: float) -> np.ndarray:
        """Maximum expected return with volatility <= target."""
        spec = ({"type": "ineq", "fun": lambda x: target ** 2 - self._w(x) @ self.S @ self._w(x),
                 "jac": lambda x: self._lin(-2.0 * self.S @ self._w(x))},
                "target volatility", lambda w: self.vol(w) - target)
        return self._solve(lambda w: -(self.mu @ w), [spec], grad=lambda w: -self.mu,
                           convex=True)

    def risk_parity(self, budgets: dict | None = None) -> np.ndarray:
        """Weights whose risk contributions match the budgets b (default equal):
        RC_i / sigma_p = b_i, with RC_i = w_i (Sigma w)_i / sigma_p.

        Defined for long-only portfolios. Without other limits the exact solution
        is found with Spinu's convex problem (min 0.5 y'Sy - sum b_i log y_i,
        w = y / sum y); with limits the weights minimise sum (s_i - b_i)^2 under
        them and the deviations from the budgets are reported by the caller."""
        if (self.lo < 0).any():
            raise ObjectiveNotApplicable("Risk parity is defined for long-only portfolios: "
                                         "switch short selling off.")
        b = np.array([float((budgets or {}).get(t, 1.0)) for t in self.tickers])
        if (b <= 0).any():
            raise ObjectiveNotApplicable("Risk budgets must be positive.")
        b = b / b.sum()
        y0 = np.full(self.n, 1.0)
        res = minimize(lambda y: 0.5 * y @ self.S @ y - b @ np.log(y), y0, method="L-BFGS-B",
                       jac=lambda y: self.S @ y - b / y,
                       bounds=[(1e-12, None)] * self.n)
        w_erc = res.x / res.x.sum()

        def deviation(w):
            var = w @ self.S @ w
            if var <= 1e-16:
                return 1e6
            share = w * (self.S @ w) / var
            return float(np.sum((share - b) ** 2)) * 1e4
        return self._solve(deviation, extra_starts=[w_erc])

    def max_return(self) -> np.ndarray:
        """max w'mu. Linear constraints only: linear programme (HiGHS, global
        optimum); with a volatility cap: SLSQP on the convex problem."""
        def slsqp():
            return self._solve(lambda w: -(self.mu @ w), starts=3, grad=lambda w: -self.mu,
                               convex=True)
        if self.c.vol_max is not None:
            return self._cached("max_ret", slsqp)
        return self._cached("max_ret", lambda: self._max_return_lp(slsqp))

    def _max_return_lp(self, fallback) -> np.ndarray:
        r = self._lp(-self.mu)
        if r.status == 2:
            raise InfeasibleError("The constraints are incompatible: the linear limits "
                                  "(weights, groups, gross exposure, beta, min return) cannot "
                                  "all hold (linear programme proven infeasible by HiGHS).")
        specs = self._specs()
        if r.status == 0 and r.x is not None:
            w = self._w(r.x)
            w_clean = np.where(np.abs(w) < 1e-9, 0.0, w)
            w = w_clean if self._check(w_clean, specs) <= FEAS_TOL else w
            viol = self._check(w, specs)
            if viol <= FEAS_TOL:
                self.last_status = SolveStatus(
                    status="converged", max_violation=viol, n_starts=1, n_feasible=1,
                    n_converged=1, method="linear programme (HiGHS)", optimality="global",
                    unique=None)
                return w
        w = fallback()                                # explicit, reported fallback
        self.last_status.message = (f"Linear programme not solved ({r.message}); "
                                    "SLSQP used instead. " + self.last_status.message).strip()
        return w

    def frontier(self, n_points: int = 30) -> pd.DataFrame:
        """Efficient frontier under the constraints: minimum volatility for a grid of
        target returns from the minimum-variance portfolio to the maximum return.
        Points the solver could not compute are skipped and counted in
        df.attrs["failed"] (out of df.attrs["requested"])."""
        r_lo = self.ret(self.min_volatility())
        r_hi = self.ret(self.max_return())
        rows, failed, prev = [], 0, ()
        for k in np.linspace(r_lo, max(r_hi, r_lo), n_points):
            try:
                # convex problem: the previous point is an excellent start (warm start)
                w = self.min_volatility(target_return=k, starts=1, extra_starts=prev)
                prev = (w,)
            except OptimizationError:
                failed += 1
                continue
            rows.append({"Volatility": self.vol(w), "Return": self.ret(w)})
        df = pd.DataFrame(rows, columns=["Volatility", "Return"]).drop_duplicates() \
            .sort_values("Volatility").reset_index(drop=True)
        df.attrs["failed"], df.attrs["requested"] = failed, n_points
        return df

    def as_series(self, w) -> pd.Series:
        return pd.Series(w, index=self.tickers, name="Weight")


# --- Risk decomposition ---------------------------------------------------------------
def risk_contributions(w, sigma: pd.DataFrame) -> pd.DataFrame:
    """Euler decomposition of the volatility sigma_p = sqrt(w'Sigma w):
    RC_i = w_i (Sigma w)_i / sigma_p, sum_i RC_i = sigma_p. A contribution can be
    negative (a hedge). Columns: Weight, Risk contribution, Share of risk."""
    w = pd.Series(w, index=sigma.index, dtype=float) if not isinstance(w, pd.Series) \
        else w.reindex(sigma.index).fillna(0.0)
    S = sigma.to_numpy(float)
    vol = float(np.sqrt(max(w.to_numpy() @ S @ w.to_numpy(), 0.0)))
    rc = w.to_numpy() * (S @ w.to_numpy()) / vol if vol > 0 else np.zeros(len(w))
    return pd.DataFrame({"Weight": w.to_numpy(), "Risk contribution": rc,
                         "Share of risk": rc / vol if vol > 0 else np.nan}, index=sigma.index)


def risky_constraints_for_cash(cons: Constraints, cash: float, rf: float) -> Constraints:
    """Limits on the RISKY portfolio equivalent to portfolio-level limits on the
    combined allocation (1 - c) risky + c cash, cash earning r_f with no risk:
      vol_c = (1-c) vol_r,  mu_c = (1-c) mu_r + c r_f,  beta_c = (1-c) beta_r.
    Weight bounds, groups, gross exposure and sum w = 100% apply to the risky
    portfolio and are unchanged."""
    if not 0.0 <= cash < 1.0:
        raise ValueError("The cash share must be in [0%, 100%).")
    k = 1.0 - cash
    from dataclasses import replace
    return replace(
        cons,
        vol_max=None if cons.vol_max is None else cons.vol_max / k,
        ret_min=None if cons.ret_min is None else (cons.ret_min - cash * rf) / k,
        beta_min=None if cons.beta_min is None else cons.beta_min / k,
        beta_max=None if cons.beta_max is None else cons.beta_max / k)


# --- Closed forms (no constraints other than sum w = 1) ---------------------------------
def min_variance_closed_form(sigma: pd.DataFrame) -> pd.Series:
    """w* = Sigma^-1 1 / (1' Sigma^-1 1)."""
    inv1 = np.linalg.solve(sigma.to_numpy(float), np.ones(len(sigma)))
    return pd.Series(inv1 / inv1.sum(), index=sigma.index)


def tangency_closed_form(mu: pd.Series, sigma: pd.DataFrame, rf: float) -> pd.Series:
    """w_T = Sigma^-1 (mu - r_f 1) / (1' Sigma^-1 (mu - r_f 1))."""
    x = np.linalg.solve(sigma.to_numpy(float), (mu - rf).to_numpy(float))
    return pd.Series(x / x.sum(), index=mu.index)


def unconstrained_frontier(mu: pd.Series, sigma: pd.DataFrame, returns) -> pd.DataFrame:
    """Closed-form frontier with only w'1 = 1 (unlimited shorts): for a target
    return k, min w'Sigma w s.t. w'mu = k, w'1 = 1 gives
        sigma^2(k) = (A k^2 - 2 B k + C) / D,
    A = 1'S^-1 1, B = 1'S^-1 mu, C = mu'S^-1 mu, D = A C - B^2."""
    S = sigma.to_numpy(float)
    m = mu.to_numpy(float)
    one = np.ones(len(m))
    Si1, Sim = np.linalg.solve(S, one), np.linalg.solve(S, m)
    A, B, C = one @ Si1, one @ Sim, m @ Sim
    D = A * C - B ** 2
    k = np.asarray(returns, float)
    var = (A * k ** 2 - 2 * B * k + C) / D
    return pd.DataFrame({"Volatility": np.sqrt(np.maximum(var, 0)), "Return": k})
