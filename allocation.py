"""
From theoretical weights to an investable portfolio: capital, prices and FX
at the end date, share quantities, transaction costs and actual weights.

Conventions
  * Quantities use the CLOSE price (not Adj Close) on the last date on or
    before the end date, converted to the base currency with the FX rate as of
    that date (latest past rate at most fx.FFILL_DAYS old; never a later one).
  * The capital C is in the base currency. The cash share c of the combined
    allocation is kept as cash; the risky part (1 - c) C buys the assets.
  * Transaction cost k (fraction of the traded amount) is paid on every buy:
    buying an amount A costs A (1 + k).
  * Fractional shares: A_i = (1 - c) C w_i / (1 + k), so the budget is exactly
    spent. Whole shares: a GREEDY HEURISTIC (not an optimisation): first
    floor(target / unit cost) shares, then one share at a time of the asset
    furthest below its target amount while the leftover cash allows it.
  * Actual weights are on the portfolio value after costs, V = C - costs,
    remaining cash included as a separate position.
  * Short positions: quantities need rules for short-sale proceeds and margin,
    which are not modelled - the calculation is refused (ShortNotSupported).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import fx


class ShortNotSupported(ValueError):
    pass


@dataclass
class EndPrices:
    table: pd.DataFrame          # index Ticker: Date, Currency, Close, FX rate, FX symbol, Price
    missing: dict                # ticker -> reason (no price / no FX)


def end_prices(close: pd.DataFrame, end, currencies: dict, base: str | None,
               load_rate) -> EndPrices:
    """Close on the last date <= end, converted to `base` (None = no conversion,
    allowed only when every asset has the same currency)."""
    end = pd.Timestamp(end)
    rows, missing = [], {}
    for t in close.columns:
        s = close[t].dropna()
        s = s[s.index <= end]
        if s.empty:
            missing[t] = "no Close on or before the end date"
            continue
        day, px = s.index[-1], float(s.iloc[-1])
        ccy, scale = fx.major_currency(currencies.get(t))
        rate, sym = 1.0, ""
        if base and ccy != base:
            if ccy is None:
                missing[t] = "currency unknown"
                continue
            series, sym = fx.resolve_rate(ccy, base, load_rate)
            if series is None:
                missing[t] = sym
                continue
            r = fx.as_of(series, pd.DatetimeIndex([day])).iloc[0]
            if not np.isfinite(r):
                missing[t] = f"no {sym} rate within {fx.FFILL_DAYS} days before {day.date()}"
                continue
            rate = float(r)
        rows.append({"Ticker": t, "Date": day, "Currency": currencies.get(t) or "?",
                     "Close": px, "FX rate": rate, "FX symbol": sym,
                     "Price": px * scale * rate})
    table = pd.DataFrame(rows).set_index("Ticker") if rows else \
        pd.DataFrame(columns=["Date", "Currency", "Close", "FX rate", "FX symbol", "Price"])
    return EndPrices(table, missing)


@dataclass
class Allocation:
    table: pd.DataFrame          # per asset: Price, Target weight, Target amount, Shares,
                                 # Invested, Cost, Actual weight, Weight difference
    capital: float
    cash_target: float           # c C
    invested: float
    costs: float
    remaining_cash: float
    value: float                 # C - costs
    cash_weight: float           # remaining cash / value
    mode: str                    # "fractional" | "whole"

    @property
    def actual_risky_weights(self) -> pd.Series:
        inv = self.table["Invested"]
        return inv / inv.sum() if inv.sum() > 0 else inv * 0.0


def allocate(weights: pd.Series, prices: pd.Series, capital: float, cash_share: float = 0.0,
             cost_rate: float = 0.0, mode: str = "whole") -> Allocation:
    """Share quantities for the risky weights `weights` (sum 1) with a cash share
    `cash_share` of the capital. `prices` in the base currency."""
    w = weights.astype(float)
    if (w < -1e-12).any():
        raise ShortNotSupported(
            "Share quantities for short positions need rules for short-sale proceeds and "
            "margin, which are not modelled: only the theoretical weights are shown.")
    if capital <= 0:
        raise ValueError("The capital must be positive.")
    w = w.clip(lower=0.0)
    missing = [t for t in w.index if w[t] > 0 and t not in prices.index]
    if missing:
        raise ValueError("No end-date price for: " + ", ".join(missing))
    k = float(cost_rate)
    budget = (1.0 - cash_share) * capital
    target_amt = budget * w                         # incl. costs
    px = prices.reindex(w.index).astype(float)
    unit = px * (1.0 + k)                           # cost of one share incl. costs
    if mode == "fractional":
        shares = (target_amt / unit).where(w > 0, 0.0).fillna(0.0)
    elif mode == "whole":
        shares = np.floor((target_amt / unit).where(w > 0, 0.0).fillna(0.0))
        spent = float((shares * unit).sum())
        # one more share of asset i reduces its gap |target - holding| only if the
        # gap exceeds half a share: buy, among the affordable ones, the asset with
        # the largest such gap; stop when none is left
        while True:
            left = budget - spent
            deficit = target_amt - shares * unit
            ok = (unit <= left + 1e-9) & (w > 0) & (deficit > unit / 2)
            if not ok.any():
                break
            i = deficit[ok].idxmax()
            shares[i] += 1
            spent += float(unit[i])
    else:
        raise ValueError(f"Unknown mode {mode}")
    invested = shares * px
    cost = invested * k
    total_inv, total_cost = float(invested.sum()), float(cost.sum())
    remaining = capital - total_inv - total_cost
    value = capital - total_cost
    table = pd.DataFrame({
        "Price": px, "Target weight": w * (1.0 - cash_share),
        "Target amount": target_amt, "Shares": shares, "Invested": invested, "Cost": cost,
        "Actual weight": invested / value})
    table["Weight difference"] = table["Actual weight"] - table["Target weight"]
    return Allocation(table, capital, cash_share * capital, total_inv, total_cost,
                      remaining, value, remaining / value, mode)


def concentration(weights: pd.Series, k: int = 3) -> dict:
    """Weight of the k largest positions and, for long-only fully invested
    weights, the effective number of assets 1 / sum w^2 (None otherwise)."""
    w = weights.astype(float)
    top = float(w.sort_values(ascending=False).head(k).sum())
    long_full = (w >= -1e-12).all() and abs(w.sum() - 1) < 1e-6
    n_eff = float(1.0 / np.sum(w ** 2)) if long_full and np.sum(w ** 2) > 0 else None
    return {"top": top, "k": k, "n_eff": n_eff}
