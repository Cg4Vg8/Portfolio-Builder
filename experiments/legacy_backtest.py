"""
FROZEN COPY of the backtest engine BEFORE the December 2026 correctness review,
kept only to reproduce the earlier numbers (experiments/compare_strategies.py).
Do not use it in the app.

Out-of-sample backtest of a rebalanced strategy.

At each rebalancing date d (last trading day of each month / quarter / year
in [start, end]; the first one is the first trading day on or after start):
  1. universe  = assets whose price history covers the estimation window
                 ending at d (rolling: the last `window_years`; expanding: from
                 the first date, at least `min_history` days);
  2. estimation uses ONLY prices dated <= d, on the dates where every asset of
     the universe has a price (never filled), and the risk-free rate known at d;
  3. new weights from `weight_fn`; if it fails (no feasible / converged
     portfolio, too little data) the previous holdings are KEPT and the event
     recorded;
  4. trades are executed at the closing prices of d; transaction costs
     k x traded value are paid from the portfolio.
Between rebalances the holdings are fixed (weights drift with prices); the
cash share earns the risk-free rate known on the previous day.
Valuation: a holding without a price on a day keeps its last price (no trade
happens that day) - this is a valuation convention only, estimation never
fills prices.
The equal-weight portfolio is rebalanced on the same dates over the same
universe; the benchmark is bought and held. All values are in the base
currency. The universe is the user's cached assets: delisted securities that
are not in the cache are missing (survivorship bias).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

import optimizer as op

FREQS = {"monthly": "M", "quarterly": "Q", "yearly": "Y"}
MIN_RETURNS = 60               # fewer common returns in a window: rebalance fails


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


@dataclass
class Result:
    values: pd.DataFrame                 # Strategy, Equal weight, Benchmark
    weights: pd.DataFrame                # rebalance date x asset (risky weights)
    events: pd.DataFrame                 # Date, Strategy, Event
    trades: pd.DataFrame                 # Date, Strategy, Turnover, Cost, Universe
    metrics: pd.DataFrame
    notes: list = field(default_factory=list)


def rebalance_dates(index: pd.DatetimeIndex, start, end, freq: str) -> list:
    idx = index[(index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end))]
    if len(idx) == 0:
        return []
    code = FREQS[freq]
    period = idx.to_period(code)
    last_of_period = pd.Series(idx, index=idx).groupby(period).max().tolist()
    dates = sorted(set([idx[0]] + last_of_period))
    return [d for d in dates if d < idx[-1]] or [idx[0]]


def window_universe(prices: pd.DataFrame, d: pd.Timestamp, s: Settings) -> tuple:
    """(assets usable at d, window start)."""
    hist = prices[prices.index <= d]
    w_start = hist.index[0] if s.expanding else d - pd.Timedelta(days=365.25 * s.window_years)
    kept = []
    for t in prices.columns:
        col = hist[t].dropna()
        # a recent price is needed to trade (a market holiday on d is fine)
        if col.empty or col.index[-1] < d - pd.Timedelta(days=7):
            continue
        if s.expanding:
            if len(col) >= s.min_history:
                kept.append(t)
        elif col.index[0] <= w_start + pd.Timedelta(days=7):
            kept.append(t)
    return kept, w_start


def _metrics(values: pd.Series, rf_daily: pd.Series) -> dict:
    v = values.dropna()
    if len(v) < 3:
        return {}
    r = v.pct_change(fill_method=None).dropna()
    years = (v.index[-1] - v.index[0]).days / 365.25
    total = float(v.iloc[-1] / v.iloc[0] - 1)
    cagr = (1 + total) ** (1 / years) - 1 if years > 0 else float("nan")
    vol = float(r.std() * np.sqrt(op.PERIODS_PER_YEAR))
    ex = r - rf_daily.reindex(r.index).fillna(0.0)
    sharpe = float(ex.mean() / r.std() * np.sqrt(op.PERIODS_PER_YEAR)) if r.std() > 0 else np.nan
    down = ex[ex < 0]
    dd_dev = float(np.sqrt((down ** 2).sum() / len(ex)) * np.sqrt(op.PERIODS_PER_YEAR))
    sortino = float(ex.mean() * op.PERIODS_PER_YEAR / dd_dev) if dd_dev > 0 else np.nan
    mdd = float(-(v / v.cummax() - 1).min())
    calmar = cagr / mdd if mdd > 0 else np.nan
    return {"Total return": total, "Annualised return": cagr, "Volatility": vol,
            "Sharpe": sharpe, "Sortino": sortino, "Max drawdown": mdd, "Calmar": calmar}


def _simulate(prices: pd.DataFrame, dates: list, s: Settings, rf_daily: pd.Series,
              weight_fn, name: str):
    """One strategy. weight_fn(returns_window, date) -> risky weights (sum 1)."""
    cal = prices.index[(prices.index >= dates[0]) & (prices.index <= s.end)]
    val_px = prices.ffill()
    units = pd.Series(0.0, index=prices.columns)
    cash = s.initial
    values, w_hist, events, trades = {}, {}, [], []
    rb = set(dates)
    prev = None
    for t in cal:
        if prev is not None:
            cash *= 1.0 + float(rf_daily.get(t, 0.0))
        px = val_px.loc[t]
        value = cash + float((units * px.fillna(0.0)).sum())
        if t in rb:
            uni, w_start = window_universe(prices, t, s)
            try:
                if len(uni) < 1:
                    raise ValueError("no asset with enough history")
                win = prices.loc[(prices.index >= w_start) & (prices.index <= t), uni]
                R = op.returns_panel(win.dropna(how="any"))
                if len(R) < MIN_RETURNS:
                    raise ValueError(f"only {len(R)} common returns in the window")
                w = weight_fn(R, t).reindex(uni).fillna(0.0)
                target = value * (1 - s.cash_share) * w
                current = units[uni] * px[uni]
                traded = float((target - current).abs().sum()
                               + (units.drop(uni) * px.drop(uni).fillna(0.0)).abs().sum())
                cost = s.cost_rate * traded
                scale = (value - cost) / value if value > 0 else 0.0
                new_units = pd.Series(0.0, index=prices.columns)
                new_units[uni] = (target * scale) / px[uni]
                cash = (value - cost) - float((new_units[uni] * px[uni]).sum())
                units = new_units
                w_hist[t] = w
                trades.append({"Date": t, "Strategy": name,
                               "Turnover": traded / (2 * value) if value > 0 else 0.0,
                               "Cost": cost, "Universe": len(uni)})
            except Exception as e:                                    # noqa: BLE001
                events.append({"Date": t, "Strategy": name,
                               "Event": f"rebalance failed, previous holdings kept: {e}"})
            value = cash + float((units * px.fillna(0.0)).sum())
        values[t] = value
        prev = t
    return (pd.Series(values), pd.DataFrame(w_hist).T if w_hist else pd.DataFrame(),
            events, trades)


def run(prices: pd.DataFrame, weight_fn: Callable, s: Settings,
        rf_daily: pd.Series | None = None, bench: pd.Series | None = None) -> Result:
    """prices: base-currency prices (union calendar, NaN where missing)."""
    prices = prices.sort_index()
    rf_daily = (rf_daily if rf_daily is not None
                else pd.Series(0.0, index=prices.index)).reindex(prices.index).fillna(0.0)
    dates = rebalance_dates(prices.index, s.start, s.end, s.freq)
    if not dates:
        raise ValueError("No trading day between the backtest start and end dates.")
    strat, w_hist, ev1, tr1 = _simulate(prices, dates, s, rf_daily, weight_fn, "Strategy")

    def equal(R, d):
        return pd.Series(1.0 / R.shape[1], index=R.columns)
    ew, _, ev2, tr2 = _simulate(prices, dates, s, rf_daily, equal, "Equal weight")
    values = pd.DataFrame({"Strategy": strat, "Equal weight": ew})
    if bench is not None:
        b = bench.reindex(values.index).ffill()
        first = b.first_valid_index()
        if first is not None:
            values["Benchmark"] = s.initial * b / b.loc[first]
    metrics = pd.DataFrame({c: _metrics(values[c], rf_daily) for c in values.columns}).T
    notes = ["Survivorship bias: the universe is the assets in your cache; securities "
             "delisted or never downloaded are missing, which usually flatters the results."]
    return Result(values, w_hist, pd.DataFrame(ev1 + ev2, columns=["Date", "Strategy", "Event"]),
                  pd.DataFrame(tr1 + tr2), metrics, notes)
