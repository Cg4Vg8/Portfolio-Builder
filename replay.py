"""
Reloadable snapshots of a saved analysis and their offline replay.

A snapshot (schema SNAPSHOT_SCHEMA) is saved next to the analysis JSON as
<stem>.snapshot.parquet: one long table (kind, name, field, date, value) with
every series the analysis read - asset and benchmark prices (Close, and Adj
Close when it differs) on their OBSERVED dates only (missing dates stay
missing), the FX rates and the risk-free quotes - plus, in the JSON
("snapshot"), the metadata used (currencies, types), the schema, the library
versions and a fingerprint of the table. The JSON already holds the settings:
estimation inputs ("inputs"), objective and constraints ("constraints_json"),
the backtest settings and conventions ("backtest" -> "settings").

replay(report) rebuilds estimation, optimisation and backtest from the
snapshot alone (no cache, no network) and compare() checks the result against
the saved one within TOLERANCES.
"""
from __future__ import annotations

import hashlib
import platform

import numpy as np
import pandas as pd

import analyses


def _pl():
    """pipeline / portfolio, imported only when a snapshot is saved or replayed
    (listing saved analyses stays light)."""
    import pipeline
    return pipeline

SNAPSHOT_SCHEMA = 3
TOLERANCES = {"weights": 1e-6,          # absolute, per asset
              "metrics": 1e-6,          # relative (absolute below 1e-9)
              "trades": 1e-6}           # relative, traded value and costs per order


def versions() -> dict:
    import scipy

    import portfolio as pf
    pl = _pl()
    return {"python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__,
            "pipeline": pl.PIPELINE_VERSION, "calc": pf.CALC_VERSION}


def fingerprint(long: pd.DataFrame) -> str:
    h = pd.util.hash_pandas_object(long.sort_values(["kind", "name", "field", "date"])
                                   .reset_index(drop=True), index=False)
    return hashlib.sha256(h.to_numpy().tobytes()).hexdigest()[:16]


def snapshot_path(stem: str):
    return analyses.portfolios_dir() / f"{stem}.snapshot.parquet"


def save(name: str, report: dict, recorder: pl.Recorder) -> str:
    """Save the analysis JSON and its snapshot; returns the stem."""
    pl = _pl()
    long, info = recorder.snapshot()
    stem = analyses.stem_for(name)
    long.to_parquet(snapshot_path(stem), index=False)
    rep = dict(report)
    rep["snapshot"] = {"schema": SNAPSHOT_SCHEMA, "file": snapshot_path(stem).name,
                       "rows": int(len(long)), "fingerprint": fingerprint(long),
                       "versions": versions(), "info": pl.jsonable(info)}
    return analyses.save_allocation(name, rep)


def load_source(report: dict, stem: str) -> pl.SnapshotSource:
    pl = _pl()
    snap = report.get("snapshot")
    if not snap:
        raise FileNotFoundError("this analysis has no data snapshot")
    path = analyses.portfolios_dir() / snap["file"]
    long = pd.read_parquet(path)
    long["date"] = pd.to_datetime(long["date"])
    if fingerprint(long) != snap["fingerprint"]:
        raise ValueError("the snapshot file does not match its fingerprint (modified?)")
    return pl.SnapshotSource(long, snap["info"])


# --- what an old analysis lacks -------------------------------------------------------------
REQUIRED = {
    "snapshot": "data snapshot (prices, FX and risk-free quotes actually used)",
    "inputs": "estimation inputs (period, currency, price column, estimators, r_f rule)",
    "assets_requested": "list of requested assets",
    "constraints_json": "machine-readable constraints",
    "objective": "objective",
}


def missing_inputs(report: dict) -> list:
    """What prevents an offline replay of a saved analysis (old files)."""
    out = [txt for k, txt in REQUIRED.items() if not report.get(k)]
    inp = report.get("inputs") or {}
    if inp and "cov_freq" not in inp:
        out.append("frequency of Σ (saved before weekly Σ existed: daily assumed)")
    if inp and "shrink" not in inp and inp.get("mean") == "shrink":
        out.append("shrinkage intensity of μ")
    bt = report.get("backtest")
    if bt is not None and not bt.get("settings"):
        out.append("backtest settings and execution conventions (only its metrics were saved)")
    return out


# --- replay ----------------------------------------------------------------------------------
def _params(report: dict) -> dict:
    p = dict(report["inputs"])
    for k in ("start", "end"):
        if p.get(k) not in (None, "None", ""):
            p[k] = pd.Timestamp(p[k]).date()
        else:
            p[k] = None
    p["assets"] = tuple(sorted(p.get("assets") or report["assets_requested"]))
    return p


def replay(report: dict, src) -> dict:
    """Estimation, optimisation and (if saved) backtest from `src` only."""
    pl = _pl()
    p = _params(report)
    mk = pl.estimate(p, src, report["assets_requested"], {})
    opt = {"objective": report["objective"], "target": report.get("objective_target"),
           "budgets": report.get("risk_budgets"),
           "cons": pl.cons_from_json(report["constraints_json"]),
           "cash": float(report.get("cash_share") or 0.0),
           "allow_short": bool((report.get("settings") or {}).get("mk_short"))}
    res = pl.optimize(mk, opt)
    out = {"mk": mk, "res": res, "bt": None}
    bset = (report.get("backtest") or {}).get("settings")
    if bset:
        b = {k: bset[k] for k in ("start", "end", "window_years", "expanding", "freq",
                                  "cost_rate", "initial", "rebalance_threshold",
                                  "max_turnover") if k in bset}
        out["bt"] = pl.backtest(mk, res, b, src)
    return out


def _rel(a, b):
    a, b = float(a), float(b)
    if not (np.isfinite(a) and np.isfinite(b)):
        return 0.0 if (np.isnan(a) and np.isnan(b)) or a == b else np.inf
    return abs(a - b) / max(abs(b), 1e-9) if abs(b) > 1e-9 else abs(a - b)


def compare(report: dict, out: dict) -> pd.DataFrame:
    """Saved vs replayed: one row per check, with the tolerance and OK."""
    rows = []
    saved_w = pd.Series(report.get("weights") or {}, dtype=float)
    w = out["res"]["weights"]
    idx = saved_w.index.union(w.index)
    dw = (w.reindex(idx).fillna(0) - saved_w.reindex(idx).fillna(0)).abs().max()
    rows.append({"Check": "Weights (max |difference|)", "Value": float(dw),
                 "Tolerance": TOLERANCES["weights"], "OK": bool(dw <= TOLERANCES["weights"])})
    import portfolio as pf
    fp = pf.fingerprint(out["mk"]["panel"].R)
    rows.append({"Check": "Return panel fingerprint", "Value": fp,
                 "Tolerance": "identical", "OK": fp == report.get("data_fingerprint")})
    sb = report.get("backtest") or {}
    if out["bt"] is not None and sb.get("metrics"):
        m_saved = pd.DataFrame(sb["metrics"])
        m_new = out["bt"].metrics
        worst = 0.0
        for col in m_saved.columns:
            for strat in m_saved.index:
                a = m_new.at[strat, col] if (strat in m_new.index and col in m_new) else np.nan
                b = m_saved.at[strat, col]
                if isinstance(b, str) or isinstance(a, str):
                    worst = max(worst, 0.0 if str(a) == str(b) else np.inf)
                elif not (pd.isna(a) and pd.isna(b)):
                    worst = max(worst, _rel(a, b))
        rows.append({"Check": "Backtest metrics (max relative difference)", "Value": worst,
                     "Tolerance": TOLERANCES["metrics"],
                     "OK": bool(worst <= TOLERANCES["metrics"])})
        o_saved = pd.DataFrame(sb.get("orders") or [])
        o_new = out["bt"].trades
        same_n = len(o_saved) == len(o_new)
        worst = 0.0
        if same_n and len(o_new):
            for c in ("Traded", "Cost"):
                if c in o_saved and c in o_new:
                    for a, b in zip(o_new[c].fillna(0), o_saved[c].fillna(0)):
                        worst = max(worst, _rel(a, b))
            same_n = same_n and list(o_new["Status"]) == list(o_saved["Status"])
        rows.append({"Check": "Orders (same count and statuses; max relative difference of "
                              "traded value and cost)", "Value": worst if same_n else np.inf,
                     "Tolerance": TOLERANCES["trades"],
                     "OK": bool(same_n and worst <= TOLERANCES["trades"])})
    return pd.DataFrame(rows)
