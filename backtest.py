"""
Out-of-sample backtest of a rebalanced strategy (close-only daily data).

SIGNAL, EXECUTION, VALUATION are separate:

  signal     at each signal date d (the first trading day on or after `start`,
             then the last trading day of each month / quarter / year) the
             target weights are computed from data dated <= d only: prices of
             the eligible universe in the estimation window, and whatever the
             caller's signal function reads (risk-free rate, benchmark) - the
             caller must also restrict itself to data <= d.
  execution  the order is executed at the FIRST LATER date t > d on which every
             instrument to be traded has an observed close (not forward-filled):
             every asset with a non-zero target or a non-zero holding, i.e.
             sales of assets that left the universe included. While it waits the
             order is 'pending' and the old holdings stay; a pending order is
             CANCELLED when the next signal arrives, and recorded as 'not
             executed' if the backtest ends first.
  valuation  every date of the calendar: holdings x last observed close (a
             forward-filled price only VALUES a position, it is never traded),
             plus cash.

Trades are executed at the execution-date closes. The transaction cost is
k x the value actually traded (sum of |bought| + |sold| at execution prices),
paid from the portfolio; target weights apply to the value AFTER costs, so the
cost and the post-trade value are solved together (fixed point, k < 1). After
each trade the portfolio is reconciled: value after = value before - cost, at
unchanged prices, to 1e-9 relative.

Cash: the cash share of the strategy plus any residual earns the daily
risk-free return given by the caller for each date (rate known on the previous
date: the caller must build it causally).

Turnover (one-way) = (sum_i |trade_i| + |change in cash|) / (2 x value before)
= fraction of the portfolio bought (= sold, cash included); the first purchase
from all-cash is 100%. Optional: `rebalance_threshold` skips an execution whose
turnover would be below it; `max_turnover` moves only part of the way to the
target (the same fraction for every position, cash included). With both off
the engine trades exactly to the target.

Metrics start from the INITIAL capital (the first recorded value is the
capital before any trade), so the entry cost is part of the return and of the
drawdown. Returns of the value series are annualised with the observed number
of valuation dates per year.

Universe: the instruments passed in (the user's current selection / cache);
at each signal date only those with enough history then are eligible. That is
not a point-in-time universe: securities chosen today with hindsight, or
delisted ones never cached, bias the result.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

import optimizer as op

FREQS = {"monthly": "M", "quarterly": "Q", "yearly": "Y"}
MIN_RETURNS = 60               # fewer common returns in a window: the signal fails
RECONCILE_TOL = 1e-9           # relative
LISTED_TOL_DAYS = 7            # an eligible asset has a close within 7 days of d


@dataclass
class Settings:
    start: pd.Timestamp
    end: pd.Timestamp
    window_years: float = 3.0
    expanding: bool = False
    freq: str = "quarterly"
    cost_rate: float = 0.0
    cash_share: float = 0.0
    min_history: int = 252
    initial: float = 10_000.0
    rebalance_threshold: float | None = None     # one-way turnover below it: skip
    max_turnover: float | None = None            # one-way turnover cap per execution


@dataclass
class Result:
    values: pd.DataFrame                 # Strategy, Equal weight, Benchmark (from initial)
    weights: pd.DataFrame                # signal date x asset: target risky weights
    executed: pd.DataFrame               # execution date x asset: risky weights after trade
    events: pd.DataFrame                 # Date, Strategy, Event (failed signals, ...)
    trades: pd.DataFrame                 # order log, one row per signal
    metrics: pd.DataFrame
    notes: list = field(default_factory=list)
    settings: dict = field(default_factory=dict)


# --- calendar and universe ----------------------------------------------------------------
def signal_dates(index: pd.DatetimeIndex, start, end, freq: str) -> list:
    """First trading day >= start, then the last trading day of each period (the
    period's last date in `index`), all < the last date (so they can execute)."""
    idx = index[(index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end))]
    if len(idx) == 0:
        return []
    last_of_period = pd.Series(idx, index=idx).groupby(idx.to_period(FREQS[freq])).max().tolist()
    dates = sorted(set([idx[0]] + last_of_period))
    return [d for d in dates if d < idx[-1]] or [idx[0]]


rebalance_dates = signal_dates          # previous name


def window_universe(prices: pd.DataFrame, d: pd.Timestamp, s: Settings) -> tuple:
    """(assets eligible at d, window start), from data dated <= d only."""
    hist = prices[prices.index <= d]
    w_start = hist.index[0] if s.expanding else d - pd.Timedelta(days=365.25 * s.window_years)
    kept = []
    for t in prices.columns:
        col = hist[t].dropna()
        if col.empty or col.index[-1] < d - pd.Timedelta(days=LISTED_TOL_DAYS):
            continue                                   # not quoted any more
        if s.expanding:
            if len(col) >= s.min_history:
                kept.append(t)
        elif col.index[0] <= w_start + pd.Timedelta(days=LISTED_TOL_DAYS):
            kept.append(t)
    return kept, w_start


# --- one strategy ------------------------------------------------------------------------------
def _fractions_after_cap(cur: pd.Series, tgt: pd.Series, s: Settings):
    """Target fractions (cash included, index 'Cash') after the turnover options;
    returns (fractions or None to skip, one-way turnover needed, note)."""
    need = 0.5 * float((tgt - cur).abs().sum())
    if s.rebalance_threshold is not None and need < s.rebalance_threshold:
        return None, need, f"skipped: turnover {need:.2%} below the threshold"
    if s.max_turnover is not None and need > s.max_turnover > 0:
        lam = s.max_turnover / need
        return cur + lam * (tgt - cur), need, f"partial: turnover capped at {s.max_turnover:.2%}"
    return tgt, need, ""


def _execute(units, cash, px, target_w, s: Settings):
    """Trade at the closes `px` to the target risky weights `target_w` (sum 1).
    Returns (new units, new cash, record dict) or None when skipped."""
    held = units[units != 0].index
    names = target_w.index.union(held)
    p = px.reindex(names)
    h = (units.reindex(names).fillna(0.0) * p)
    V = cash + float(h.sum())
    cur = pd.concat([h / V, pd.Series({"Cash": cash / V})])
    tgt = pd.concat([target_w.reindex(names).fillna(0.0) * (1 - s.cash_share),
                     pd.Series({"Cash": s.cash_share})])
    frac, need, note = _fractions_after_cap(cur, tgt, s)
    if frac is None:
        return None, need, note
    k = float(s.cost_rate)

    def solve(frac):
        f_risk = frac.drop("Cash")
        Vp = V
        for _ in range(200):                           # cost and post-cost value together
            a = f_risk * Vp
            new_Vp = V - k * float((a - h).abs().sum())
            if abs(new_Vp - Vp) <= 1e-13 * max(V, 1.0):
                Vp = new_Vp
                break
            Vp = new_Vp
        a = f_risk * Vp
        traded = float((a - h).abs().sum())
        realized = 0.5 * (traded + abs((Vp - float(a.sum())) - cash)) / V if V > 0 else 0.0
        return a, Vp, traded, realized
    a, Vp, traded, realized = solve(frac)
    if s.max_turnover is not None and realized > s.max_turnover + 1e-12 and need > 0:
        lam = s.max_turnover / need                    # costs move the realised turnover:
        for _ in range(50):                            # shrink until the cap holds exactly
            lam *= s.max_turnover / realized
            a, Vp, traded, realized = solve(cur + lam * (tgt - cur))
            if realized <= s.max_turnover + 1e-12:
                break
    cost = k * traded
    new_units = units.copy()
    new_units[names] = (a / p).to_numpy()
    new_cash = Vp - float(a.sum())
    after = new_cash + float((new_units.reindex(names) * p).sum())
    rec = {"Value before": V, "Traded": traded, "Cost": cost, "Value after": after,
           "Turnover": 0.5 * (traded + abs(new_cash - cash)) / V if V > 0 else 0.0,
           "Reconciliation error": (after - (V - cost)) / V if V > 0 else 0.0,
           "Note": note}
    if abs(rec["Reconciliation error"]) > RECONCILE_TOL:
        raise AssertionError(f"Trade not reconciled: {rec['Reconciliation error']:.2e}")
    return (new_units, new_cash, rec), need, note


def _simulate(prices: pd.DataFrame, dates: list, s: Settings, rf_daily: pd.Series,
              signal_fn: Callable, name: str):
    """signal_fn(price_window, d) -> target risky weights over the window's columns."""
    cal = prices.index[(prices.index >= dates[0]) & (prices.index <= s.end)]
    val_px = prices.ffill()                                 # valuation only
    units = pd.Series(0.0, index=prices.columns)
    cash = float(s.initial)
    signals = set(dates)
    pending = None                                          # dict
    values, targets, executed, events, orders = {}, {}, {}, [], []

    def close_order(status, t=None, extra=None):
        row = {"Strategy": name, "Signal date": pending["d"], "Execution date": t,
               "Status": status, "Universe": pending["n"]}
        row.update(extra or {})
        orders.append(row)

    for i, t in enumerate(cal):
        if i > 0:
            cash *= 1.0 + float(rf_daily.get(t, 0.0))
        # 1) execute a pending order at today's OBSERVED closes, if all are there
        if pending is not None and t > pending["d"]:
            to_trade = pending["w"][pending["w"] != 0].index.union(units[units != 0].index)
            obs = prices.loc[t, to_trade]
            if obs.notna().all():
                out, need, note = _execute(units, cash, obs, pending["w"], s)
                waited = int(((cal > pending["d"]) & (cal < t)).sum())
                if out is None:
                    close_order(note or "skipped", t, {"Turnover": 0.0, "Cost": 0.0,
                                                       "Days postponed": waited})
                else:
                    units, cash, rec = out
                    status = "executed" + (f" (postponed {waited} day(s))" if waited else "")
                    if note:
                        status += f" · {note}"
                    close_order(status, t, {**rec, "Days postponed": waited})
                    v = (units * val_px.loc[t].fillna(0.0))
                    risky = v[v != 0]
                    executed[t] = risky / risky.sum() if risky.sum() else risky
                pending = None
        # 2) value at today's closes (last observed close for valuation)
        value = cash + float((units * val_px.loc[t].fillna(0.0)).sum())
        values[t] = value
        # 3) a new signal from data dated <= t; it can execute from tomorrow
        if t in signals:
            uni, w_start = window_universe(prices, t, s)
            try:
                if not uni:
                    raise ValueError("no asset with enough history")
                win = prices.loc[(prices.index >= w_start) & (prices.index <= t), uni]
                n_common = len(win.dropna(how="any"))
                if n_common - 1 < MIN_RETURNS:
                    raise ValueError(f"only {max(n_common - 1, 0)} common returns in the window")
                w = signal_fn(win, t).reindex(uni).fillna(0.0).astype(float)
                if abs(w.sum() - 1.0) > 1e-6:
                    raise ValueError(f"target weights sum to {w.sum():.4f}, not 1")
                if pending is not None:
                    close_order(f"cancelled: superseded by the signal of {t.date()}")
                pending = {"d": t, "w": w, "n": len(uni)}
                targets[t] = w
            except Exception as e:                                       # noqa: BLE001
                events.append({"Date": t, "Strategy": name,
                               "Event": f"signal failed, holdings kept: {e}"})
    if pending is not None:
        close_order("not executed: the backtest ended first")
    return (pd.Series(values), pd.DataFrame(targets).T.fillna(0.0),
            pd.DataFrame(executed).T.fillna(0.0), events, orders)


# --- metrics -----------------------------------------------------------------------------------
METRIC_LABELS = {
    "Total return": "Total return (net, from the initial capital)",
    "CAGR": "CAGR (net, realised)",
    "Volatility": "Realised volatility (annualised)",
    "Sharpe": "Sharpe (out-of-sample, excess over daily r_f)",
}


def _metrics(values: pd.Series, rf_daily: pd.Series, initial: float) -> dict:
    v = values.dropna()
    if len(v) < 3:
        return {}
    r = v.pct_change(fill_method=None).dropna()
    years = (v.index[-1] - v.index[0]).days / 365.25
    ppy = len(r) / years if years > 0 else op.PERIODS_PER_YEAR
    total = float(v.iloc[-1] / initial - 1)
    cagr = (1 + total) ** (1 / years) - 1 if years > 0 else float("nan")
    vol = float(r.std() * np.sqrt(ppy))
    ex = r - rf_daily.reindex(r.index).fillna(0.0)
    sharpe = float(ex.mean() / r.std() * np.sqrt(ppy)) if r.std() > 0 else np.nan
    down = ex[ex < 0]
    dd_dev = float(np.sqrt((down ** 2).sum() / len(ex)) * np.sqrt(ppy))
    sortino = float(ex.mean() * ppy / dd_dev) if dd_dev > 0 else np.nan
    path = pd.concat([pd.Series([initial]), v.reset_index(drop=True)])
    mdd = float(-(path / path.cummax() - 1).min())
    calmar = cagr / mdd if mdd > 0 else np.nan
    return {"Total return": total, "CAGR": cagr, "Volatility": vol, "Sharpe": sharpe,
            "Sortino": sortino, "Max drawdown": mdd, "Calmar": calmar}


def weight_stats(executed: pd.DataFrame) -> dict:
    """Weight diagnostics over the executed rebalances (risky weights)."""
    if executed is None or executed.empty:
        return {}
    w = executed.fillna(0.0)
    long_only = bool((w >= -1e-12).all().all())
    n_eff = (1.0 / (w ** 2).sum(axis=1)) if long_only else None
    change = 0.5 * w.diff().abs().sum(axis=1).iloc[1:] if len(w) > 1 else pd.Series(dtype=float)
    avg = w.mean().sort_values(ascending=False)
    return {"Max weight": float(w.max().max()),
            "Mean effective N (1/Σw²)": float(n_eff.mean()) if n_eff is not None else np.nan,
            "Mean weight change between rebalances": float(change.mean()) if len(change) else np.nan,
            "Top 5 (average weight)": ", ".join(f"{t} {x:.1%}" for t, x in avg.head(5).items())}


# --- run -----------------------------------------------------------------------------------------
def run(prices: pd.DataFrame, signal_fn: Callable, s: Settings,
        rf_daily: pd.Series | None = None, bench: pd.Series | None = None,
        equal_weight: bool = True) -> Result:
    """prices: base-currency closes (union calendar, NaN where missing).
    rf_daily: cash return of each date (causal: rate known the day before)."""
    prices = prices.sort_index()
    rf_daily = (rf_daily if rf_daily is not None
                else pd.Series(0.0, index=prices.index)).reindex(prices.index).fillna(0.0)
    dates = signal_dates(prices.index, s.start, s.end, s.freq)
    if not dates:
        raise ValueError("No trading day between the backtest start and end dates.")
    runs = {"Strategy": signal_fn}
    if equal_weight:
        runs["Equal weight"] = lambda win, d: pd.Series(1.0 / win.shape[1], index=win.columns)
    values, events, orders, extra = {}, [], [], {}
    targets = executed = pd.DataFrame()
    for name, fn in runs.items():
        v, tg, ex, ev, od = _simulate(prices, dates, s, rf_daily, fn, name)
        values[name] = v
        events += ev
        orders += od
        extra[name] = (od, ex)
        if name == "Strategy":
            targets, executed = tg, ex
    vals = pd.DataFrame(values)
    if bench is not None:
        b = bench.reindex(vals.index).ffill()
        first = b.first_valid_index()
        if first is not None and first == vals.index[0]:
            vals["Benchmark"] = s.initial * b / b.loc[first]
    rows = {}
    for c in vals.columns:
        m = _metrics(vals[c], rf_daily, s.initial)
        if c in extra:
            od = pd.DataFrame(extra[c][0])
            exe = od[od["Status"].str.startswith("executed")] if not od.empty else od
            m.update({"Turnover (sum, one-way)": float(exe["Turnover"].sum()) if len(exe) else 0.0,
                      "Costs": float(exe["Cost"].sum()) if len(exe) else 0.0,
                      "Rebalances executed": int(len(exe)),
                      "Postponed": int((exe.get("Days postponed", pd.Series(dtype=float)) > 0).sum())
                      if len(exe) else 0,
                      "Cancelled / not executed": int(od["Status"].str.startswith(
                          ("cancelled", "not executed")).sum()) if not od.empty else 0,
                      "Failed signals": int(sum(e["Strategy"] == c for e in events))})
            m.update(weight_stats(extra[c][1]))
        rows[c] = m
    metrics = pd.DataFrame(rows).T
    notes = ["Universe: the instruments selected now (current cache / selection); at each "
             "signal date only those with enough history are eligible. It is not a "
             "point-in-time universe: assets picked with hindsight, or delisted ones "
             "never cached, bias the result (selection and survivorship bias).",
             "Execution: signal at the close of the signal date, trades at the next date "
             "with an observed close for every instrument to trade."]
    if bench is not None and "Benchmark" not in vals:
        notes.append("Benchmark not shown: no price on the first backtest date.")
    return Result(vals, targets, executed,
                  pd.DataFrame(events, columns=["Date", "Strategy", "Event"]),
                  pd.DataFrame(orders), metrics, notes, settings=dict(s.__dict__))
