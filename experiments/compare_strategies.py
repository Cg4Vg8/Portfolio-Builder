"""
Empirical comparison on a COPY of the local cache - reproducible, offline.

  * the cache folder is copied to a temporary folder and only the copy is read
    (the original cache is never opened for writing);
  * the network is disabled for the whole run (sockets, Yahoo, ECB): nothing is
    downloaded; the risk-free series is the €STR already cached;
  * every setting is written to the output (JSON + Markdown) together with the
    command line.

What is measured (all strategies through the SAME corrected engine, pipeline.py
-> backtest.py: same universe, signal dates, execution rule, costs):
  EW                 equal weight
  MinVar             minimum variance, Σ sample (daily)
  MaxSharpe-hist     Max Sharpe, μ historical mean, Σ sample (daily)
  MaxSharpe-BS       Max Sharpe, μ Bayes-Stein (Jorion), Σ fixed (sample, daily)
  MaxSharpe-hist-W   Max Sharpe, μ historical (fixed), Σ sample WEEKLY
  MinVar-W           minimum variance, Σ sample WEEKLY (pure frequency effect)
plus, to separate the engine fixes from the costs, MaxSharpe-hist and EW with
zero cost, and the LEGACY engine + legacy app wiring + legacy solver path
(experiments/legacy_backtest.py) with the old default settings, to verify the
earlier numbers. The beta constraint is OFF everywhere (the frequency
comparison changes Σ only); betas daily vs weekly are measured separately.

Sharpe differences are tested with the Jobson-Korkie test as corrected by
Memmel (2003) on daily excess returns; |z| < 1.96 = inconclusive.

Usage (from the project folder):
  .venv-local\\Scripts\\python.exe experiments\\compare_strategies.py
  options: --cache cache --end 2026-11-27 --years 5 --window 3 --freq quarterly
           --cost 0.001 --out experiments/results
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import shutil
import socket
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

EU_SUFFIXES = (".MI", ".DE", ".PA")
BENCH = "^892400-USD-STRD"


def no_network(*a, **k):
    raise RuntimeError("network access is disabled in this experiment")


def disable_network():
    """Every socket connection fails except loopback (used internally by asyncio)."""
    real_connect = socket.socket.connect

    def guarded(self, address):
        host = address[0] if isinstance(address, tuple) else address
        if host in ("127.0.0.1", "::1", "localhost"):
            return real_connect(self, address)
        raise RuntimeError("network access is disabled in this experiment")
    socket.socket.connect = guarded                  # type: ignore[assignment]


# --- helpers -------------------------------------------------------------------------------
def memmel(r1: pd.Series, r2: pd.Series, rf: pd.Series):
    """Jobson-Korkie / Memmel (2003) z statistic for SR1 - SR2 (daily data)."""
    j = pd.concat([r1, r2], axis=1).dropna()
    e1 = j.iloc[:, 0] - rf.reindex(j.index).fillna(0.0)
    e2 = j.iloc[:, 1] - rf.reindex(j.index).fillna(0.0)
    T = len(j)
    s1, s2 = e1.mean() / e1.std(), e2.mean() / e2.std()
    rho = float(np.corrcoef(e1, e2)[0, 1])
    v = (2 - 2 * rho + 0.5 * (s1 ** 2 + s2 ** 2 - 2 * s1 * s2 * rho ** 2)) / T
    return float((s1 - s2) / np.sqrt(v)) if v > 0 else float("nan")


def top(w: pd.Series, k=5) -> str:
    w = w[w.abs() > 1e-6].sort_values(ascending=False)
    return ", ".join(f"{t} {x:.1%}" for t, x in w.head(k).items())


@contextlib.contextmanager
def legacy_solver():
    """The solver path of the original code: SLSQP for the max return and on the
    Sharpe ratio itself (no LP, no convex form)."""
    import optimizer as op
    from types import SimpleNamespace
    old_lp, old_cvx = op.MeanVariance._lp, op.MeanVariance.max_sharpe_convex

    def no_lp(self, *a, **k):
        return SimpleNamespace(status=4, x=None, message="legacy path")

    def no_cvx(self, w_hi=None):
        raise op.SolverError("legacy path")
    op.MeanVariance._lp, op.MeanVariance.max_sharpe_convex = no_lp, no_cvx
    try:
        yield
    finally:
        op.MeanVariance._lp, op.MeanVariance.max_sharpe_convex = old_lp, old_cvx


def legacy_backtest(mk, res, b, src):
    """The ORIGINAL app wiring (optimizer_tab._run_backtest before the review)
    on the frozen legacy engine: end-of-analysis r_f as fallback, 'period' read
    as 'years', warm start from the end-of-period weights, beta dropped."""
    import estimators as est
    import fx
    import legacy_backtest as lbt
    import optimizer as op
    import pipeline as pl
    import portfolio as pf
    import rates
    p, rf = mk["params"], mk["rf"]
    conv, bench = pl.base_prices(mk, src)
    idx = conv.index
    days = idx.to_series().diff().dt.days.fillna(0).to_numpy()
    if mk["rf_quotes"] is not None and rf.source in rates.RATE_SERIES:
        eff = rates.effective_series(rf.source, mk["rf_quotes"])
        known = fx.as_of(eff, idx).shift(1).fillna(rf.effective)
    else:
        known = pd.Series(rf.effective, index=idx)
    rf_daily = pd.Series(rates.daily_rate(known.to_numpy(), days), index=idx)
    quotes = mk["rf_quotes"]
    hl = p["half_life"] or est.DEFAULT_HALF_LIFE

    def rf_at(d):
        if quotes is not None and rf.source in rates.RATE_SERIES:
            try:
                return rates.from_series(rf.source, quotes, end=d,
                                         rule=rf.rule if rf.rule != "period" else "years",
                                         years=p["rf_years"] or 1.0).rate
            except ValueError:
                return rf.rate
        return rf.rate
    prev = {"w": res["weights"]}
    cons_bt = op.Constraints(**{**asdict(res["cons"]), "beta_min": None, "beta_max": None})

    def weight_fn(R, d):
        e = est.estimate(R, p["mean"], p["cov"], hl)
        w, _, _ = pf.optimize(e.mu, e.sigma, rf_at(d), cons_bt, res["objective"],
                              res["target"], res["budgets"], res["cash"],
                              warm=prev["w"], starts=2)
        prev["w"] = w
        return w
    s = lbt.Settings(pd.Timestamp(b["start"]), pd.Timestamp(b["end"]), b["window_years"],
                     False, b["freq"], b["cost_rate"], res["cash"], initial=b["initial"])
    return lbt.run(conv, weight_fn, s, rf_daily, bench)


# --- main ------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--cache", default=str(ROOT / "cache"))
    ap.add_argument("--end", default="2026-11-27")
    ap.add_argument("--years", type=float, default=5.0)
    ap.add_argument("--window", type=float, default=3.0)
    ap.add_argument("--freq", default="quarterly")
    ap.add_argument("--cost", type=float, default=0.001)
    ap.add_argument("--out", default=str(ROOT / "experiments" / "results"))
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="tickers removed from the universe (a declared SENSITIVITY run)")
    ap.add_argument("--tag", default="", help="suffix of the output files")
    a = ap.parse_args(argv)
    t0 = time.time()

    # 1. a private copy of the cache; network off
    tmp = Path(tempfile.mkdtemp(prefix="po_cache_copy_"))
    shutil.copytree(a.cache, tmp / "cache")
    disable_network()
    import cache_store as cs
    cs.CACHE_DIR = tmp / "cache"
    cs.yf.download = no_network
    cs.fetch_info = no_network
    import rates
    rates.ecb_download = no_network
    import estimators as est
    import optimizer as op
    import frontier as ot                   # eligible_assets: the default-selection rule
    import pipeline as pl
    import portfolio as pf

    end = pd.Timestamp(a.end)
    start = end - pd.DateOffset(years=a.years)
    src = pl.Recorder(pl.CacheSource(offline=True))      # keeps the series read
    tickers = cs.cached_tickers()
    eligible, excluded = ot.eligible_assets(tickers, start.date(), end.date(), BENCH)
    for t in a.exclude:
        if t in eligible:
            eligible.remove(t)
            excluded[t] = "excluded by the user (sensitivity run)"
    cfg = {"command": " ".join([Path(sys.executable).name] + sys.argv),
           "run_at": dt.datetime.now().isoformat(timespec="seconds"),
           "cache_copy_of": str(Path(a.cache).resolve()),
           "cache_files": len(list((tmp / "cache").glob("*.parquet"))),
           "network": "disabled (sockets, Yahoo, ECB)",
           "period": [str(start.date()), str(end.date())], "base_currency": "EUR",
           "prices": "Adj Close (Close where missing)", "benchmark": BENCH,
           "risk_free": "€STR from the cache, rule 'latest'; manual 2.00% where no quote",
           "universe_rule": "every cached asset that is not an index or a currency, with "
                            f">= {pf.MIN_OBS} prices in the period and covering it (app rule)",
           "eligible": eligible, "excluded_by_eligibility": excluded,
           "constraints": "long only, 0-100% per asset, fully invested, no cash, beta off",
           "backtest": {"start": str(start.date()), "end": str(end.date()),
                        "window_years": a.window, "expanding": False, "freq": a.freq,
                        "cost_rate": a.cost, "initial": 10_000.0,
                        "execution": "signal at the close of d; execution at the next date "
                                     "with observed closes for all instruments traded"},
           "versions": __import__("replay").versions()}
    base_p = {"assets": tuple(sorted(eligible)), "bench": BENCH, "bench_asset": False,
              "base": "EUR", "start": start.date(), "end": end.date(),
              "price_col": "Adj Close", "mean": "historical", "cov": "sample",
              "cov_freq": "daily", "shrink": None, "half_life": None,
              "rf_src": "Automatic (base currency)", "rf_series": "ESTR", "rf_rule": "latest",
              "rf_years": None, "rf_manual": 0.02}

    def mk_for(**kw):
        return pl.estimate({**base_p, **kw}, src, eligible, excluded)

    def cons_for(assets):
        return op.Constraints(lower={t: 0.0 for t in assets}, upper={t: 1.0 for t in assets})

    out = {"config": cfg}
    mk = mk_for()
    panel = mk["panel"]
    assets = panel.assets
    cfg["universe_used"] = assets
    cfg["excluded_in_preparation"] = {**mk["failed"], **panel.excluded}
    cfg["effective_sample"] = [str(panel.R.index[0].date()), str(panel.R.index[-1].date()),
                               len(panel.R)]
    cfg["rf"] = mk["rf"].describe()
    print(f"universe {len(assets)} assets, sample {cfg['effective_sample']}", flush=True)

    # 2. in-sample optimisation on the full period (the earlier "Max Sharpe" numbers)
    ins = {}
    for name, kw, objective, solver in (
            ("MaxSharpe-hist (current solver)", {}, "Max Sharpe ratio", "current"),
            ("MaxSharpe-hist (legacy solver)", {}, "Max Sharpe ratio", "legacy"),
            ("MaxSharpe-BS", {"mean": "bayes_stein"}, "Max Sharpe ratio", "current"),
            ("MinVar", {}, "Min volatility", "current")):
        m = mk if not kw else mk_for(**kw)
        o = {"objective": objective, "target": None, "budgets": None,
             "cons": cons_for(m["panel"].assets), "cash": 0.0, "allow_short": False}
        ctx = legacy_solver() if solver == "legacy" else contextlib.nullcontext()
        with ctx:
            w, status, mv = pf.optimize(m["est"].mu, m["est"].sigma, m["rf"].rate, o["cons"],
                                        objective)
        ins[name] = {"top5": top(w), "expected_return": mv.ret(w.to_numpy()),
                     "volatility": mv.vol(w.to_numpy()), "sharpe": mv.sharpe(w.to_numpy()),
                     "n_eff": float(1 / (w ** 2).sum()), "max_weight": float(w.max()),
                     "status": status.describe(), "rf": m["rf"].rate,
                     "mu_method": m["est"].describe(),
                     "mu_intensity": m["est"].mean_intensity,
                     "mu_target": m["est"].mean_target}
        print(name, ins[name]["top5"], flush=True)
    out["in_sample"] = ins

    # 3. betas: European assets, daily vs weekly
    eu = [t for t in assets if mk["currencies"].get(t) == "EUR" and t.endswith(EU_SUFFIXES)]
    us = [t for t in assets if mk["currencies"].get(t) == "USD"]
    bd = op.beta_vs(panel.R, panel.rB)
    W, rbw = pl._weekly(panel.prices, panel.bench_prices)
    bw = op.beta_vs(W, rbw)
    out["betas"] = {"definition": "European = EUR-denominated assets with suffix "
                                  f"{'/'.join(EU_SUFFIXES)}; simple average of per-asset betas "
                                  "vs the benchmark in EUR over the effective sample",
                    "european": eu, "daily_eu_mean": float(bd[eu].mean()) if eu else None,
                    "weekly_eu_mean": float(bw[eu].mean()) if eu else None,
                    "daily_us_mean": float(bd[us].mean()), "weekly_us_mean": float(bw[us].mean()),
                    "per_asset_eu": {t: [float(bd[t]), float(bw[t])] for t in eu},
                    "n_daily": len(panel.R), "n_weekly": len(W)}

    # 4. backtests, corrected engine
    b = {"start": start, "end": end, "window_years": a.window, "freq": a.freq,
         "cost_rate": a.cost, "initial": 10_000.0}
    runs = {}
    specs = [("MinVar", {}, "Min volatility", a.cost),
             ("MaxSharpe-hist", {}, "Max Sharpe ratio", a.cost),
             ("MaxSharpe-BS", {"mean": "bayes_stein"}, "Max Sharpe ratio", a.cost),
             ("MaxSharpe-hist-W", {"cov_freq": "weekly"}, "Max Sharpe ratio", a.cost),
             ("MinVar-W", {"cov_freq": "weekly"}, "Min volatility", a.cost),
             ("MaxSharpe-hist cost 0", {}, "Max Sharpe ratio", 0.0)]
    rows, series, rfd = {}, {}, None
    for name, kw, objective, cost in specs:
        m = mk if not kw else mk_for(**kw)
        o = {"objective": objective, "target": None, "budgets": None,
             "cons": cons_for(m["panel"].assets), "cash": 0.0, "allow_short": False}
        res = pl.optimize(m, o)
        t1 = time.time()
        r = pl.backtest(m, res, {**b, "cost_rate": cost}, src)
        print(f"{name}: {time.time() - t1:.1f}s", flush=True)
        rows[name] = r.metrics.loc["Strategy"].to_dict()
        series[name] = r.values["Strategy"]
        if "EW" not in rows and cost == a.cost:
            rows["EW"] = r.metrics.loc["Equal weight"].to_dict()
            series["EW"] = r.values["Equal weight"]
            if "Benchmark" in r.metrics.index:
                rows["Benchmark (buy and hold)"] = r.metrics.loc["Benchmark"].to_dict()
                series["Benchmark (buy and hold)"] = r.values["Benchmark"]
        if cost == 0.0:
            rows["EW cost 0"] = r.metrics.loc["Equal weight"].to_dict()
        runs[name] = {"notes": r.notes,
                      "failed": r.events.astype(str).to_dict(orient="records"),
                      "orders_not_executed": r.trades[~r.trades["Status"].str.startswith(
                          "executed")].astype(str).to_dict(orient="records")}
        if rfd is None:
            conv, _ = pl.base_prices(m, src)
            rfd, _ = rates.daily_cash_returns(conv.index, pl.rf_key(m), m["rf_quotes"], 0.02)
    out["backtest_corrected"] = {"metrics": rows, "runs": runs}

    # Sharpe differences (Memmel)
    rets = {k: v.pct_change(fill_method=None).dropna() for k, v in series.items()}
    pairs = [("MaxSharpe-hist", "EW"), ("MinVar", "EW"), ("MaxSharpe-BS", "MaxSharpe-hist"),
             ("MaxSharpe-hist-W", "MaxSharpe-hist"), ("MinVar-W", "MinVar")]
    out["sharpe_tests"] = {f"{x} vs {y}": memmel(rets[x], rets[y], rfd) for x, y in pairs}

    # 5. legacy engine + legacy wiring + legacy solver (old defaults: cost 0)
    o = {"objective": "Max Sharpe ratio", "target": None, "budgets": None,
         "cons": cons_for(assets), "cash": 0.0, "allow_short": False}
    with legacy_solver():
        res_l = pl.optimize(mk, o)
        rl = legacy_backtest(mk, res_l, {**b, "cost_rate": 0.0}, src)
    out["backtest_legacy"] = {k: v for k, v in rl.metrics.to_dict(orient="index").items()}
    out["elapsed_s"] = time.time() - t0

    # 6. write
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    stamp = end.strftime("%Y%m%d") + (f"_{a.tag}" if a.tag else "")
    # the series actually read (Adj Close is re-adjusted after every new dividend, so a
    # later run on the cache may differ slightly: these are the inputs of THIS run)
    import replay
    long, info = src.snapshot()
    long.to_parquet(outdir / f"compare_{stamp}_data.parquet", index=False)
    cfg["data_snapshot"] = {"file": f"compare_{stamp}_data.parquet", "rows": int(len(long)),
                            "fingerprint": replay.fingerprint(long)}
    (outdir / f"compare_{stamp}.json").write_text(json.dumps(out, indent=2, default=str))
    (outdir / f"compare_{stamp}.md").write_text(report_md(out), encoding="utf-8")
    shutil.rmtree(tmp, ignore_errors=True)
    if tmp.exists():
        print(f"note: temporary copy left at {tmp} (files still in use); safe to delete")
    print(f"done in {out['elapsed_s']:.0f}s -> {outdir}", flush=True)
    return out


COLS = [("CAGR", "CAGR net", "{:.1%}"), ("Volatility", "Vol realised", "{:.1%}"),
        ("Sharpe", "Sharpe OOS", "{:.2f}"), ("Max drawdown", "MDD", "{:.1%}"),
        ("Turnover (sum, one-way)", "Turnover Σ", "{:.2f}"), ("Costs", "Costs €", "{:,.0f}"),
        ("Rebalances executed", "Exec.", "{:.0f}"), ("Postponed", "Postp.", "{:.0f}"),
        ("Cancelled / not executed", "Canc.", "{:.0f}"), ("Failed signals", "Failed", "{:.0f}"),
        ("Max weight", "Max w", "{:.1%}"), ("Mean effective N (1/Σw²)", "1/Σw²", "{:.1f}"),
        ("Mean weight change between rebalances", "Δw", "{:.1%}"),
        ("Top 5 (average weight)", "Top 5", "{}")]


def _fmt(v, f):
    try:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "—"
        return f.format(v)
    except (ValueError, TypeError):
        return str(v)


def report_md(o: dict) -> str:
    c = o["config"]
    L = ["# Strategy comparison on a copy of the local cache", "",
         f"Command: `{c['command']}` · run {c['run_at']} · network {c['network']}", "",
         "## Configuration", "",
         f"- Period {c['period'][0]} → {c['period'][1]}; effective common sample "
         f"{c['effective_sample'][0]} → {c['effective_sample'][1]} ({c['effective_sample'][2]} "
         "daily returns)",
         f"- Universe: {len(c['universe_used'])} assets ({c['universe_rule']}); excluded: "
         + (", ".join(f"{t} ({r})" for t, r in {**c['excluded_by_eligibility'],
                                               **c['excluded_in_preparation']}.items()) or "none"),
         f"- Base {c['base_currency']}, {c['prices']}, benchmark {c['benchmark']}",
         f"- r_f: {c['rf']}", f"- Constraints: {c['constraints']}",
         f"- Backtest: {json.dumps(c['backtest'])}", f"- Versions: {json.dumps(c['versions'])}",
         f"- Data read (archived): {json.dumps(c.get('data_snapshot'))}",
         "", "## In-sample optimisation on the whole period", "",
         "| Portfolio | μ̂ (arith.) | σ̂ | Sharpe ex ante | max w | 1/Σw² | Top 5 | solver |",
         "|---|---|---|---|---|---|---|---|"]
    for k, v in o["in_sample"].items():
        L.append(f"| {k} | {v['expected_return']:.1%} | {v['volatility']:.1%} | "
                 f"{v['sharpe']:.2f} | {v['max_weight']:.1%} | {v['n_eff']:.1f} | {v['top5']} | "
                 f"{v['status']} |")
    for k, v in o["in_sample"].items():
        if v.get("mu_intensity") is not None:
            L.append(f"\n{k}: shrinkage intensity w = {v['mu_intensity']:.3f} towards "
                     f"{v['mu_target']:.2%} p.a. (minimum-variance portfolio mean); r_f "
                     f"{v['rf']:.2%}.")
    b = o["betas"]
    L += ["", "## Betas vs the benchmark (EUR), daily vs weekly", "", b["definition"], "",
          f"- European ({', '.join(b['european'])}): daily {b['daily_eu_mean']:.2f}, "
          f"weekly {b['weekly_eu_mean']:.2f}",
          f"- US: daily {b['daily_us_mean']:.2f}, weekly {b['weekly_us_mean']:.2f}",
          f"- observations: {b['n_daily']} daily, {b['n_weekly']} weekly returns", "",
          "## Out-of-sample backtest (corrected engine, same execution for all)", "",
          "| Strategy | " + " | ".join(h for _, h, _ in COLS) + " |",
          "|---|" + "---|" * len(COLS)]
    for k, m in o["backtest_corrected"]["metrics"].items():
        L.append(f"| {k} | " + " | ".join(_fmt(m.get(key), f) for key, _, f in COLS) + " |")
    L += ["", "Sharpe differences (Memmel z on daily excess returns; |z| < 1.96 = "
          "inconclusive):", ""]
    for k, z in o["sharpe_tests"].items():
        L.append(f"- {k}: z = {z:.2f}" + (" — inconclusive" if abs(z) < 1.96 else ""))
    L += ["", "## Legacy engine + legacy wiring + legacy solver (old defaults, cost 0)", "",
          "| Series | CAGR | Vol | Sharpe | MDD |", "|---|---|---|---|---|"]
    for k, m in o["backtest_legacy"].items():
        L.append(f"| {k} | {m.get('Annualised return', np.nan):.1%} | "
                 f"{m.get('Volatility', np.nan):.1%} | {m.get('Sharpe', np.nan):.2f} | "
                 f"{m.get('Max drawdown', np.nan):.1%} |")
    L += ["", f"Elapsed: {o['elapsed_s']:.0f} s.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
