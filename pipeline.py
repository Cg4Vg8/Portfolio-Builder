"""
The Markowitz workflow without Streamlit: estimation, optimisation, backtest
and stability on an explicit DATA SOURCE. The optimizer tab, the offline
replay of saved analyses (replay.py) and the experiments call these functions,
so they all compute the same thing.

Data sources (same interface: frame, failure, fx, rate_quotes, meta)
  CacheSource     the local cache via cache_store (online: may update from
                  Yahoo / the ECB; offline=True: reads the cached files only)
  Recorder        wraps a source and keeps every series it returns, so the
                  analysis can be saved as a reloadable snapshot
  SnapshotSource  the series of a saved snapshot (no cache, no network)

Conventions used by the backtest and the stability analysis (both reuse the
estimator, the objective and ALL the constraints of the optimisation):
  * training window: prices dated <= the signal date only; mu from the daily
    returns of the window's common dates, Sigma from daily or weekly returns
    of the same dates (portfolio.weekly_returns);
  * beta (when the beta range is active): asset and benchmark prices in the
    base currency, on the dates where both are observed in the window, at the
    frequency of Sigma; if it cannot be estimated the signal FAILS with the
    reason (the previous holdings are kept) - it is never silently dropped;
  * r_f in the signal: rates.rate_at (quotes dated <= d; 'period' = the
    effective window of that estimate); the cash return of each date:
    rates.daily_cash_returns (rate known on the previous date). Where no quote
    is known the manual rate is used and the dates are reported;
  * the first signal starts the solver without a warm start; later signals
    may start from the previous signal's weights (past information only).
"""
from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import pandas as pd

import backtest as bt
import estimators as est
import fx
import optimizer as op
import portfolio as pf
import rates

PIPELINE_VERSION = "3.0"
MIN_BETA_OBS = {"daily": bt.MIN_RETURNS, "weekly": 26}   # returns needed for a beta
MIN_WEEKLY_SIGMA = 26                                      # weekly returns needed for Sigma
INDEX_TR_WORDS = ("net return", "gross return", "total return", " nr ", " tr ", "(nr)", "(tr)")


# --- data sources ---------------------------------------------------------------------------
class CacheSource:
    """The local cache. offline=True never calls Yahoo or the ECB."""

    def __init__(self, force: bool = False, offline: bool = False, fail_reason=None,
                 fx_loader=None):
        self.force, self.offline = force, offline
        self._fail_reason = fail_reason
        self._fx_loader = fx_loader
        self._fx: dict = {}

    def frame(self, ticker: str):
        import cache_store as cs
        if self.offline:
            df, _ = cs.load_cache(ticker)
        else:
            df, _ = cs.get_data(ticker, force=self.force, extras=False)
        return None if df is None or df.empty else df

    def failure(self, ticker: str) -> str:
        if self.offline:
            return "not in the cache (offline)"
        return self._fail_reason(ticker) if self._fail_reason else "no data"

    def fx(self, symbol: str):
        if self._fx_loader is not None and not self.offline:
            return self._fx_loader(symbol)
        if symbol not in self._fx:
            try:
                df = self.frame(symbol)
            except Exception:                                            # noqa: BLE001
                df = None
            self._fx[symbol] = None if df is None else df["Close"]
        return self._fx[symbol]

    def rate_quotes(self, key: str):
        if self.offline:
            if key == "ESTR":
                pq = rates._rates_dir() / "ESTR.parquet"
                if pq.exists():
                    return pd.read_parquet(pq)["ESTR"], "from the cache (offline)"
                return None, "no cached €STR (offline)"
            s = self.fx(key)
            return (s, "from the cache (offline)") if s is not None else \
                (None, f"{key} not in the cache (offline)")
        return rates.load_series(key, self.fx, self.force)

    def meta(self, ticker: str) -> dict:
        import cache_store as cs
        info = cs.asset_info(ticker)
        return {"currency": info.get("currency"), "type": info.get("type"),
                "name": info.get("name"), "sector": info.get("sector")}


class Recorder:
    """Wraps a source and records what it returns (for a reloadable snapshot)."""

    def __init__(self, src):
        self.src = src
        self.frames, self.fxs, self.rates, self.metas, self.failures = {}, {}, {}, {}, {}

    def frame(self, t):
        df = self.src.frame(t)
        if df is not None:
            self.frames[t] = df[[c for c in ("Close", "Adj Close") if c in df]]
        return df

    def failure(self, t):
        self.failures[t] = self.src.failure(t)
        return self.failures[t]

    def fx(self, symbol):
        s = self.src.fx(symbol)
        self.fxs[symbol] = s
        return s

    def rate_quotes(self, key):
        q, how = self.src.rate_quotes(key)
        self.rates[key] = (q, how)
        return q, how

    def meta(self, t):
        m = self.src.meta(t)
        self.metas[t] = m
        return m

    def snapshot(self):
        """(long DataFrame kind/name/field/date/value, JSON-able info). An Adj
        Close identical to the Close is stored once (field 'Close' only)."""
        rows = []

        def add(kind, name, field, s):
            s = s.dropna()
            rows.append(pd.DataFrame({"kind": kind, "name": name, "field": field,
                                      "date": s.index, "value": s.to_numpy(float)}))
        same_adj = []
        for t, df in self.frames.items():
            add("price", t, "Close", df["Close"])
            if "Adj Close" in df:
                if df["Adj Close"].equals(df["Close"]):
                    same_adj.append(t)
                else:
                    add("price", t, "Adj Close", df["Adj Close"])
        for sym, s in self.fxs.items():
            if s is not None:
                add("fx", sym, "Close", s)
        for key, (q, _) in self.rates.items():
            if q is not None:
                add("rate", key, "quote", q)
        long = (pd.concat(rows, ignore_index=True) if rows else
                pd.DataFrame(columns=["kind", "name", "field", "date", "value"]))
        info = {"meta": self.metas, "adj_equals_close": same_adj,
                "missing_fx": sorted(k for k, v in self.fxs.items() if v is None),
                "rate_how": {k: h for k, (_, h) in self.rates.items()},
                "failures": self.failures}
        return long, info


class SnapshotSource:
    """The series of a saved snapshot: nothing else is read."""

    def __init__(self, long: pd.DataFrame, info: dict):
        self.long, self.info = long, info
        self._by = {k: g for k, g in long.groupby(["kind", "name"])}

    def _series(self, kind, name, field):
        g = self._by.get((kind, name))
        if g is None:
            return None
        g = g[g["field"] == field]
        if g.empty:
            return None
        return pd.Series(g["value"].to_numpy(float), index=pd.DatetimeIndex(g["date"]),
                         name=field).sort_index()

    def frame(self, t):
        if ("price", t) not in self._by:
            return None
        close = self._series("price", t, "Close")
        df = pd.DataFrame({"Close": close})
        adj = self._series("price", t, "Adj Close")
        if adj is not None:
            df["Adj Close"] = adj
        elif t in self.info.get("adj_equals_close", []):
            df["Adj Close"] = close
        return df.sort_index()

    def failure(self, t):
        return self.info.get("failures", {}).get(t, "not in the snapshot")

    def fx(self, symbol):
        return self._series("fx", symbol, "Close")

    def rate_quotes(self, key):
        q = self._series("rate", key, "quote")
        return q, self.info.get("rate_how", {}).get(key, "from the snapshot")

    def meta(self, t):
        return self.info.get("meta", {}).get(t, {"currency": None, "type": None,
                                                 "name": None, "sector": None})


# --- prices ------------------------------------------------------------------------------------
def price_matrix(src, tickers: list, price_col: str):
    """(prices for estimation, Close, failed {t: reason}, fallback [t using Close])
    on the union of dates. Nothing is downloaded just to get Adj Close."""
    px, close, failed, fallback = {}, {}, {}, []
    for tk in tickers:
        try:
            df = src.frame(tk)
        except Exception as e:                                           # noqa: BLE001
            failed[tk] = f"download error: {e}"
            continue
        if df is None:
            failed[tk] = src.failure(tk)
            continue
        close[tk] = df["Close"]
        if price_col in df and df[price_col].notna().any():
            px[tk] = df[price_col]
        else:
            px[tk] = df["Close"]
            if price_col != "Close" and src.meta(tk).get("type") != "Index":
                fallback.append(tk)
    if not px:
        return None, None, failed, fallback
    return pd.DataFrame(px).sort_index(), pd.DataFrame(close).sort_index(), failed, fallback


def return_type(meta: dict, ticker: str, price_col: str, fallback: list) -> str:
    """What the metadata say about the return type of a series."""
    if meta.get("type") == "Index":
        name = f" {(meta.get('name') or '').lower()} "
        if any(w in name for w in INDEX_TR_WORDS):
            return "total return (index, from its name)"
        return ("unknown (index level: the metadata do not say whether it is price or total "
                "return; most Yahoo index levels are price return)")
    if price_col == "Adj Close" and ticker not in fallback:
        return "total return (Adj Close, dividends reinvested)"
    return "price return (Close)"


# --- estimation ---------------------------------------------------------------------------------
def _levels(R: pd.DataFrame, first_date) -> pd.DataFrame:
    """Price index from returns, with level 1 on the date before the first return."""
    lv = (1 + R).cumprod()
    top = pd.DataFrame([[1.0] * R.shape[1]], index=[first_date], columns=R.columns)
    return pd.concat([top, lv])


def _weekly(prices_assets: pd.DataFrame, bench_prices: pd.Series | None):
    """Weekly returns of the assets (and of the benchmark, same endpoints)."""
    frame = prices_assets if bench_prices is None else prices_assets.join(
        bench_prices.rename("__B__"), how="inner")
    W = pf.weekly_returns(frame)
    rb = W.pop("__B__") if bench_prices is not None else None
    return W, rb


def bench_estimates(panel: pf.Panel, p: dict) -> dict:
    """Benchmark mu / sigma ({'base': (mu, vol), 'local': ...}) with the chosen
    estimators (for one series every mean estimator but EWMA is the historical
    mean; Ledoit-Wolf is the sample variance)."""
    hl = p.get("half_life") or est.DEFAULT_HALF_LIFE
    freq = p.get("cov_freq", "daily")
    mean = "ewma" if p["mean"] == "ewma" else "historical"
    cov = "ewma" if p["cov"] == "ewma" else "sample"
    out = {}
    for name, rb in (("base", panel.rB), ("local", panel.rB_local)):
        if rb is None:
            continue
        rc = None
        if freq == "weekly":
            rc = pf.weekly_returns(_levels(rb.to_frame("B"), panel.prices.index[0]))
        x = est.estimate(rb.to_frame("B"), mean, cov, hl, R_cov=rc, cov_freq=freq)
        out[name] = (float(x.mu.iloc[0]), float(np.sqrt(x.sigma.iloc[0, 0])))
    return out


def resolve_rf(p: dict, src, start, end):
    """(RiskFree assumption for the optimisation, messages, quotes or None)."""
    msgs, key = [], p.get("rf_series")
    manual = p.get("rf_manual", 0.0)
    if p.get("rf_src") == "Automatic (base currency)" and key is None:
        msgs.append(f"No automatic risk-free series for {p.get('base') or 'no conversion'}: "
                    f"the manual rate {manual:.2%} is used.")
    if p.get("rf_src") != "Manual input" and key:
        quotes, how = src.rate_quotes(key)
        if quotes is None:
            msgs.append(f"{rates.RATE_SERIES[key].name} not available ({how}): the manual "
                        f"rate {manual:.2%} is used.")
        else:
            try:
                r = rates.from_series(key, quotes, end=end, start=start,
                                      rule=p.get("rf_rule") or "latest",
                                      years=p.get("rf_years") or 1.0, base=p.get("base"))
                return r, msgs + [f"Risk-free series {how}."], quotes
            except ValueError as e:
                msgs.append(f"{e} The manual rate {manual:.2%} is used.")
    return rates.manual(manual), msgs, None


def shrink_of(p: dict) -> float:
    """Intensity of the linear mean shrinkage (0.5 when not set: only used by the
    comparison table unless the method is "shrink")."""
    v = p.get("shrink")
    return 0.5 if v is None else float(v)


def rf_key(mk: dict):
    rf = mk["rf"]
    return rf.source if rf.source in rates.RATE_SERIES and mk.get("rf_quotes") is not None \
        else None


def historical_sharpe(R: pd.DataFrame, rf_daily: pd.Series, ppy: int = 252) -> pd.Series:
    """Historical Sharpe of each column from daily EXCESS returns over the cash
    return of the same dates (rate known the day before):
    mean(r - rf) / std(r - rf) x sqrt(ppy)."""
    ex = R.sub(rf_daily.reindex(R.index).fillna(0.0), axis=0)
    return ex.mean() / ex.std() * np.sqrt(ppy)


def estimate(p: dict, src, assets_req: list, excluded: dict | None = None) -> dict:
    """Everything section 2 shows (the 'mk' dict); raises pf.PanelError."""
    bench = p.get("bench") or None
    universe = list(dict.fromkeys(list(assets_req) + ([bench] if bench else [])))
    prices, close, failed, fallback = price_matrix(src, universe, p["price_col"])
    notes = []
    if bench and bench in failed:
        notes.append(f"Benchmark {bench} not available ({failed[bench]}): continuing without it.")
    if prices is None:
        raise pf.PanelError("No prices available for the selected assets.")
    metas = {t: src.meta(t) for t in prices.columns}
    currencies = {t: m.get("currency") for t, m in metas.items()}
    panel = pf.prepare_panel(prices, list(assets_req), bench if bench in prices else None,
                             p.get("base"), currencies, src.fx, p.get("start"), p.get("end"))
    R = panel.R
    freq = p.get("cov_freq", "daily")
    hl = p.get("half_life") or est.DEFAULT_HALF_LIFE
    shrink = shrink_of(p)
    R_cov = rB_cov = None
    if freq == "weekly":
        R_cov, rB_cov = _weekly(panel.prices, panel.bench_prices)
    e = est.estimate(R, p["mean"], p["cov"], hl, R_cov=R_cov, cov_freq=freq, shrink=shrink)
    e_loc = None
    if panel.R_local is not None:
        Rl_cov = (pf.weekly_returns(_levels(panel.R_local, panel.prices.index[0]))
                  if freq == "weekly" else None)
        e_loc = est.estimate(panel.R_local, p["mean"], p["cov"], hl, R_cov=Rl_cov,
                             cov_freq=freq, shrink=shrink)
    cmp_mu = pd.DataFrame({"Historical mean (%)": est.historical_mean(R) * 100,
                           "EWMA mean (%)": est.ewma_mean(R, hl) * 100})
    try:
        cmp_mu["Bayes-Stein (%)"] = est.bayes_stein_mean(R)[0] * 100
    except (ValueError, np.linalg.LinAlgError):
        pass
    cmp_mu[f"Linear shrinkage λ={shrink:.2f} (%)"] = est.linear_shrink_mean(R, shrink)[0] * 100
    rf, rf_msgs, rf_quotes = resolve_rf(p, src, R.index[0], R.index[-1])
    key = rf.source if rf.source in rates.RATE_SERIES and rf_quotes is not None else None
    # historical evaluation: cash return of each sample date (causal), not the assumption
    rf_hist, hist_note = rates.daily_cash_returns(R.index, key, rf_quotes,
                                                  float(p.get("rf_manual", 0.0)))
    hist_sharpe = historical_sharpe(R, rf_hist)
    betas = None
    if panel.rB is not None:
        betas = op.beta_vs(R_cov, rB_cov) if freq == "weekly" else op.beta_vs(R, panel.rB)
    bench_type = (return_type(metas.get(panel.bench, {}), panel.bench, p["price_col"], fallback)
                  if panel.bench else None)
    if bench_type and not bench_type.startswith("total return") and p["price_col"] == "Adj Close":
        notes.append(f"Benchmark {panel.bench}: {bench_type}, while the assets use Adj Close "
                     "(total return): beta is not affected much, but return comparisons "
                     "with the benchmark miss its dividends.")
    min_obs = pf.MIN_OBS_WEEKLY if freq == "weekly" else pf.MIN_OBS
    mk = {
        "params": p, "assets_req": list(assets_req), "panel": panel, "est": e,
        "est_local": e_loc, "cmp_mu": cmp_mu, "rf": rf, "rf_msgs": rf_msgs,
        "rf_quotes": rf_quotes, "rf_hist": rf_hist, "rf_hist_note": hist_note,
        "hist_sharpe": hist_sharpe, "betas": betas, "R_cov": R_cov, "rB_cov": rB_cov,
        "prices_raw": prices, "close": close, "currencies": currencies, "metas": metas,
        "failed": {k: v for k, v in failed.items() if k in assets_req},
        "fallback": [t for t in fallback
                     if t in panel.assets + ([panel.bench] if panel.bench else [])],
        "excluded_eligibility": dict(excluded or {}), "notes": notes,
        "bench_type": bench_type,
        "diag": pf.validate_panel(R, e.sigma, p["cov"], R_cov=R_cov, min_obs=min_obs),
        "first_dates": {t: prices[t].first_valid_index() for t in panel.assets},
    }
    mk["bench_est"] = bench_estimates(panel, p)
    if panel.rB is not None:
        mk["bench_hist_sharpe"] = float(historical_sharpe(panel.rB.to_frame("b"),
                                                          rf_hist).iloc[0])
    return mk


# --- optimisation ------------------------------------------------------------------------------
def optimize(mk: dict, opt: dict) -> dict:
    """The optimisation of section 3 (the 'mk_result' dict); raises
    op.OptimizationError subclasses."""
    e, rf, betas = mk["est"], mk["rf"], mk["betas"]
    w, status, mv = pf.optimize(e.mu, e.sigma, rf.rate, opt["cons"], opt["objective"],
                                opt["target"], opt["budgets"], opt["cash"], betas)
    viol = mv.violations(w.to_numpy())
    w_mv = mv.as_series(mv.min_volatility())
    w_ms, ms_msg = None, ""
    try:
        w_ms = mv.as_series(mv.max_sharpe())
    except op.OptimizationError as ex:
        ms_msg = str(ex)
    frontier = mv.frontier(25)
    return {"assets": list(e.mu.index), "weights": w, "status": status, "violations": viol,
            "w_minvol": w_mv, "w_maxsharpe": w_ms, "ms_msg": ms_msg, "frontier": frontier,
            "frontier_failed": (frontier.attrs.get("failed", 0),
                                frontier.attrs.get("requested", 0)),
            **opt, "opt_params": dict(opt)}


# --- one training window (backtest signal, stability scenario) -------------------------------
def window_estimates(common: pd.DataFrame, bench_win: pd.Series | None, p: dict,
                     need_beta: bool):
    """(Estimates, betas or None) from the prices of one training window.
    common: asset prices on the window's common dates (no NaN); bench_win:
    benchmark prices (base currency) of the same window, dates <= the signal.
    Raises ValueError with the reason when a required input is missing."""
    R = op.returns_panel(common)
    freq = p.get("cov_freq", "daily")
    hl = p.get("half_life") or est.DEFAULT_HALF_LIFE
    R_cov = None
    if freq == "weekly":
        R_cov = pf.weekly_returns(common)
        if len(R_cov) < MIN_WEEKLY_SIGMA:
            raise ValueError(f"only {len(R_cov)} weekly returns in the window "
                             f"(< {MIN_WEEKLY_SIGMA}) for the weekly covariance")
    e = est.estimate(R, p["mean"], p["cov"], hl, R_cov=R_cov, cov_freq=freq,
                     shrink=shrink_of(p))
    betas = None
    if need_beta:
        b = bench_win.dropna() if bench_win is not None else None
        if b is None or b.empty:
            raise ValueError("beta constraint not evaluable: no benchmark price in the window")
        j = common.join(b.rename("__B__"), how="inner")
        Rj = pf.weekly_returns(j) if freq == "weekly" else op.returns_panel(j)
        rb = Rj.pop("__B__")
        need = MIN_BETA_OBS[freq]
        if len(rb) < need:
            raise ValueError(f"beta constraint not evaluable: {len(rb)} {freq} returns common to "
                             f"the assets and the benchmark in the window (< {need})")
        betas = op.beta_vs(Rj, rb)
    return e, betas


def constraints_in_words(c: op.Constraints, allow_short: bool, bench, cash: float) -> list:
    lo, hi = min(c.lower.values()), max(c.upper.values())
    risky = ["Fully invested: Σw = 100%.",
             "Short selling allowed." if allow_short else "Long only: every weight ≥ 0."]
    if len(set(c.lower.values())) == 1 and len(set(c.upper.values())) == 1:
        risky.append(f"Each weight between {lo:.0%} and {hi:.0%}.")
    else:
        risky.append(f"Per-asset limits between {lo:.0%} and {hi:.0%} (see the table).")
    if c.gross_max is not None:
        risky.append(f"Gross exposure Σ|w| ≤ {c.gross_max:.0%}.")
    for g, (members, cap) in c.groups.items():
        risky.append(f"{g}: at most {cap:.0%} ({', '.join(members)}).")
    combined = []
    if c.vol_max is not None:
        combined.append(f"Volatility ≤ {c.vol_max:.1%} p.a.")
    if c.ret_min is not None:
        combined.append(f"Expected return ≥ {c.ret_min:.1%} p.a.")
    if c.beta_min is not None:
        combined.append(f"Beta vs {bench} between {c.beta_min:.2f} and {c.beta_max:.2f}.")
    out = ["**Risky portfolio**"] + [f"- {r}" for r in risky]
    if combined:
        out += [f"**Combined allocation** (risky + {cash:.0%} cash)"] + [f"- {r}" for r in combined]
    return out


def constraints_short(c: op.Constraints, cash: float) -> str:
    """One-line summary of the constraints (for comparison tables)."""
    parts = [f"w in [{min(c.lower.values()):.0%}, {max(c.upper.values()):.0%}]"]
    if c.gross_max is not None:
        parts.append(f"gross ≤ {c.gross_max:.0%}")
    if c.groups:
        parts.append(f"{len(c.groups)} group cap(s)")
    if c.vol_max is not None:
        parts.append(f"vol ≤ {c.vol_max:.1%}")
    if c.ret_min is not None:
        parts.append(f"μ ≥ {c.ret_min:.1%}")
    if c.beta_min is not None:
        parts.append(f"beta in [{c.beta_min:.2f}, {c.beta_max:.2f}]")
    if cash:
        parts.append(f"cash {cash:.0%}")
    return ", ".join(parts)


# --- backtest ------------------------------------------------------------------------------------
def base_prices(mk: dict, src):
    """Asset and benchmark prices in the base currency on their own dates (FX
    as of each date, past rates only, never filled)."""
    panel, raw = mk["panel"], mk["prices_raw"]
    assets = panel.assets
    if panel.base:
        conv, info = fx.convert_prices(raw[assets], mk["currencies"], panel.base, src.fx)
        conv = conv.drop(columns=list(fx.unconverted(info)))
    else:
        conv = raw[assets]
    bench = None
    if panel.bench:
        if panel.base:
            bconv, binfo = fx.convert_prices(raw[[panel.bench]], mk["currencies"], panel.base,
                                             src.fx)
            bench = None if fx.unconverted(binfo) else bconv[panel.bench]
        else:
            bench = raw[panel.bench]
    return conv, bench


BT_DEFAULTS = {"window_years": 3.0, "expanding": False, "freq": "quarterly", "cost_rate": 0.0,
               "initial": 10_000.0, "rebalance_threshold": None, "max_turnover": None}


def backtest(mk: dict, res: dict, b: dict, src) -> bt.Result:
    """b: start, end and the BT_DEFAULTS keys. Same estimator, objective and
    constraints as the optimisation (see the module docstring)."""
    b = {**BT_DEFAULTS, **b}
    p, rf = mk["params"], mk["rf"]
    conv, bench = base_prices(mk, src)
    key = rf_key(mk)
    manual_eff = float(p.get("rf_manual", 0.0))
    rf_daily, rf_note = rates.daily_cash_returns(conv.index, key, mk["rf_quotes"], manual_eff)
    cons = res["cons"]
    need_beta = cons.beta_min is not None
    if need_beta and bench is None:
        raise ValueError("the beta range needs the benchmark in the base currency, which is "
                         "not available: switch the beta constraint off to backtest")
    rule = rf.rule if rf.rule in rates.VALUE_RULES else "latest"
    fallback_dates = []
    state = {"warm": None}                 # first signal: no warm start (deterministic)

    def signal(win: pd.DataFrame, d):
        common = win.dropna(how="any")
        bwin = None
        if bench is not None:
            bwin = bench[(bench.index >= common.index[0]) & (bench.index <= d)]
        e, betas = window_estimates(common, bwin, p, need_beta)
        r_d, note = rates.rate_at(d, key, mk["rf_quotes"], rule, p.get("rf_years") or 1.0,
                                  common.index[0], manual_eff)
        if note:
            fallback_dates.append(note)
        w, _, _ = pf.optimize(e.mu, e.sigma, r_d, cons, res["objective"], res["target"],
                              res["budgets"], res["cash"], betas, warm=state["warm"], starts=2)
        state["warm"] = w
        return w
    s = bt.Settings(pd.Timestamp(b["start"]), pd.Timestamp(b["end"]), float(b["window_years"]),
                    bool(b["expanding"]), b["freq"], float(b["cost_rate"]), res["cash"],
                    initial=float(b["initial"]),
                    rebalance_threshold=b["rebalance_threshold"],
                    max_turnover=b["max_turnover"])
    out = bt.run(conv, signal, s, rf_daily, bench)
    if rf_note:
        out.notes.append(rf_note)
    if fallback_dates:
        out.notes.append(f"r_f in {len(fallback_dates)} signal(s): no quote known on or before "
                         "the signal date (" + "; ".join(fallback_dates[:2])
                         + (" …" if len(fallback_dates) > 2 else "")
                         + "): the manual rate was used there.")
    out.notes.append("Strategy: the objective and all the constraints of section 3 ("
                     + constraints_short(cons, res["cash"]) + ")"
                     + ("; betas vs the benchmark in the base currency, same window and "
                        f"frequency ({p.get('cov_freq', 'daily')}) as Σ" if need_beta else "")
                     + ". Equal weight: same universe, signal dates, execution rule, costs and "
                       "initial capital, no strategy constraints and no cash share. Benchmark: "
                       "bought on the first date and held, no costs.")
    if mk.get("bench_type") and not str(mk["bench_type"]).startswith("total return"):
        out.notes.append(f"Benchmark series: {mk['bench_type']}.")
    out.settings.update({"estimator": {"mean": p["mean"], "cov": p["cov"],
                                       "cov_freq": p.get("cov_freq", "daily"),
                                       "half_life": p.get("half_life"),
                                       "shrink": shrink_of(p)},
                         "rf_rule": rule, "rf_key": key, "beta_in_signal": need_beta})
    return out


# --- stability -------------------------------------------------------------------------------------
def stability(mk: dict, res: dict, wins: list, covs: list, src) -> dict:
    """Weights re-estimated on windows ending on the analysis end date, with
    the same objective and ALL the constraints (beta included: a scenario where
    it cannot be evaluated is 'not computable')."""
    panel, p, rf = mk["panel"], mk["params"], mk["rf"]
    end = panel.R.index[-1]
    cols, info = {"Current analysis": res["weights"] * 100}, []
    cons = res["cons"]
    need_beta = cons.beta_min is not None
    key = rf_key(mk)
    rule = rf.rule if rf.rule in rates.VALUE_RULES else "latest"
    for yrs in sorted(wins):
        start = end - pd.DateOffset(years=yrs)
        kept, out = pf.window_assets(mk["prices_raw"], panel.assets, start, end)
        try:
            pw, err = pf.prepare_panel(mk["prices_raw"], kept, panel.bench, p.get("base"),
                                       mk["currencies"], src.fx, start, end), None
        except pf.PanelError as ex:
            pw, err = None, ex
        for cm in covs:
            name = f"{yrs}y · {est.COV_METHODS[cm]}"
            row = {"Calculation": name,
                   "Excluded": "; ".join(f"{t} ({r})" for t, r in out.items()),
                   "Constraints": "same as section 3" + (" (beta included)" if need_beta else "")}
            try:
                if err is not None:
                    raise err
                if need_beta and pw.bench is None:
                    raise ValueError("beta constraint not evaluable: no benchmark in this window")
                e, betas = window_estimates(pw.prices, pw.bench_prices, {**p, "cov": cm},
                                            need_beta)
                r_w, _ = rates.rate_at(end, key, mk["rf_quotes"], rule, p.get("rf_years") or 1.0,
                                       pw.R.index[0], float(p.get("rf_manual", 0.0)))
                ww, status, _ = pf.optimize(e.mu, e.sigma, r_w, cons, res["objective"],
                                            res["target"], res["budgets"], res["cash"], betas,
                                            starts=3)
                cols[name] = ww * 100
                row.update({"Period": f"{pw.R.index[0].date()} → {pw.R.index[-1].date()}",
                            "T": len(pw.R), "Assets": len(pw.assets), "Status": status.status,
                            "Difference vs current": pf.turnover(ww, res["weights"])})
            except (pf.PanelError, op.OptimizationError, ValueError) as ex:
                row.update({"Status": f"not computable: {ex}"})
            info.append(row)
    return {"weights": pd.DataFrame(cols).fillna(0.0), "info": pd.DataFrame(info)}


# --- (de)serialisation of the settings -------------------------------------------------------
def cons_to_json(c: op.Constraints) -> dict:
    d = asdict(c)
    d["groups"] = {g: [list(m), cap] for g, (m, cap) in c.groups.items()}
    return d


def cons_from_json(d: dict) -> op.Constraints:
    d = dict(d)
    d["groups"] = {g: (list(m), float(cap)) for g, (m, cap) in (d.get("groups") or {}).items()}
    return op.Constraints(**d)


def jsonable(x):
    return json.loads(json.dumps(x, default=str))
