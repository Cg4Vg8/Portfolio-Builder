import pandas as pd

from decay_calibration import calibrated_var_report
from risk import (portfolio_market_risk, position_risk_contributions, 
                  drawdown_report, currency_exposure, compare_fx_volatility,
                  return_distribution_report)

def portfolio_risk_report(asset_returns, weights, forecast_date, state=None, *, 
                          benchmark_returns=None, asset_currencies=None, 
                          local_returns=None, fx_returns=None):
    weights = pd.Series(weights, dtype=float)
    asset_returns = pd.DataFrame(asset_returns, dtype=float)
    if not asset_returns.index.is_unique:
        raise ValueError("Asset return dates must be unique.")
    asset_returns = asset_returns.loc[:, weights.index].dropna().sort_index()
    r_daily = asset_returns.dot(weights)
    tail_risk, state = calibrated_var_report(r_daily, forecast_date=forecast_date,
                                             state=state)
    estimation_returns = asset_returns.loc[tail_risk.returns.index]
    volatility, contributions = position_risk_contributions(estimation_returns, weights)
    summary = pd.Series({
        "Annualised volatility": volatility,
        "One-day EWHS VaR": tail_risk.var,
        "One-day EWHS CVaR": tail_risk.cvar,
        "Selected decay": state["Decay"]
    })
    cutoff = pd.Timestamp(forecast_date).normalize()
    portfolio_history = r_daily.loc[r_daily.index < cutoff]
    summary = pd.concat([summary, drawdown_report(portfolio_history)])
    if benchmark_returns is not None:
        market_summary, _ = portfolio_market_risk(tail_risk.returns, benchmark_returns)
        market_metrics = market_summary[["Portfolio beta", "R-squared", "Annualised residual volatility"]]
        summary = pd.concat([summary, market_metrics])
    currency_table = None
    if asset_currencies is not None:
        currency_table = currency_exposure(weights, asset_currencies)
    if local_returns is not None or fx_returns is not None:
        if(local_returns is None or fx_returns is None or asset_currencies is None):
            raise ValueError("FX comparison requires local returns, FX returns"
                             "and asset currencies.")
        local_history = pd.DataFrame(local_returns, dtype=float).reindex(tail_risk.returns.index)
        fx_summary, _ = compare_fx_volatility(local_history, weights, asset_currencies, fx_returns, base_currency="EUR")
        summary = pd.concat([summary, fx_summary])
    distribution_summary = return_distribution_report(tail_risk.returns)
    summary = pd.concat({summary, distribution_summary})

    return summary, contributions, currency_table, state

