import numpy as np
import pandas as pd
from risk import var_report



def joint_var_cvar_score(loss, var, cvar, confidence=0.95):
    if not 0 < confidence <1:
        raise ValueError("Confidence must be between 0 and 1.")
    if not np.isfinite([loss, var, cvar]).all():
        raise ValueError("Loss, VaR and CVaR must be finite numbers.")  
    if cvar <= 0 or cvar < var:
        raise ValueError("FZ0 requires CVaR > 0 and CVaR >= VaR.")
    tail_probability = 1 - confidence
    excess_loss = max(loss - var, 0)
    score = (np.log(cvar) + var/cvar + excess_loss/(tail_probability * cvar) - 1)

    return float(score)



def select_decay(r_daily, candidates=(0.97, 0.98, 0.99, 0.995, 0.999),
                 estimation_window = 250, calibration_window=500, confidence=0.95):
    returns = pd.Series(r_daily, dtype=float).dropna().sort_index()
    required = estimation_window + calibration_window
    if len(returns) < required:
        raise ValueError(f"Need at least {required} returns; got {len(returns)}.")
    returns = returns.iloc[-required:]
    forecast_positions = range(estimation_window, len(returns))
    candidate_scores = []

    for decay in candidates:
        scores = []
        for t in forecast_positions:
            history = returns.iloc[t-estimation_window:t]
            forecast = var_report(history, confidence=confidence, horizon=1,
                                    method="ewhs", decay=decay)
            realised_loss = -returns.iloc[t]
            score = joint_var_cvar_score(realised_loss, forecast.var, 
                                         forecast.cvar, confidence=confidence)
            scores.append(score)
        candidate_scores.append({"Decay": decay, "Mean score": float(np.mean(scores))})
    score_table = pd.DataFrame(candidate_scores)
    score_table = score_table.sort_values("Mean score").reset_index(drop=True)
    best_decay = float(score_table.iloc[0]["Decay"])
    return best_decay, score_table

def monthly_decay_schedule(r_daily, candidates=(0.97, 0.98, 0.99, 0.995, 0.999),
                           estimation_window=250, calibration_window=500, confidence=0.95):
    returns = pd.Series(r_daily, dtype=float).dropna().sort_index()
    if not isinstance(returns.index, pd.DatetimeIndex):
        raise ValueError("Returns must have a DateTimeIndex.")
    required = estimation_window + calibration_window
    if len(returns) <= required:
        raise ValueError(f"Need at least {required + 1} returns for a dated schedule.")
    months = returns.index.to_period("M")
    selections = {}
    for t in range(required, len(returns)):
        if t > required and months[t] == months [t-1]:
            continue
        availabe_history = returns.iloc[:t]
        best_decay, _ = select_decay(availabe_history, candidates=candidates,
                                     estimation_window=estimation_window, calibration_window=calibration_window,
                                     confidence=confidence)
        selections[returns.index[t]] = best_decay
    return pd.Series(selections, name = "Decay", dtype=float)

def daily_risk_forecasts(r_daily, monthly_decays, estimation_window=250, 
                         confidence=0.95):
    returns = pd.Series(r_daily, dtype=float).dropna().sort_index()
    daily_decays= monthly_decays.sort_index().reindex(returns.index, method="ffill")
    records=[]
    for t in range(estimation_window, len(returns)):
        decay = daily_decays.iloc[t]
        if pd.isna(decay):
            continue
        history = returns.iloc[t-estimation_window:t]
        forecast = var_report(history, confidence=confidence, horizon=1, method="ewhs", decay=decay)
        records.append({
            "Date": returns.index[t],
            "Decay": decay,
            "VaR": forecast.var,
            "CVaR": forecast.cvar
        })
    return pd.DataFrame(records, columns=["Date", "Decay", "VaR", "CVaR"]).set_index("Date")

def compare_decay_models(r_daily, candidates=(0.97, 0.98, 0.99, 0.995, 0.999), 
                         estimation_window=250, calibration_window=500, confidence=0.95):
    returns = pd.Series(r_daily, dtype=float).dropna().sort_index()
    monthly = monthly_decay_schedule(returns, candidates=candidates, estimation_window=estimation_window,
                                     calibration_window=calibration_window, confidence=confidence)
    schedules = {
        "Monthly recalibration": monthly, 
        "Fixed 0.99 decay": pd.Series(0.99, index=monthly.index, dtype=float)
    }
    results = {}
    mean_scores = {}
    for model, schedule in schedules.items():
        forecasts = daily_risk_forecasts(returns, schedule, estimation_window=estimation_window,
                                         confidence=confidence)
        forecasts["Loss"] = - returns.reindex(forecasts.index)
        forecasts["Joint score"] = [joint_var_cvar_score(loss, var, cvar, confidence=confidence)
                                    for loss, var, cvar in zip(forecasts["Loss"], 
                                                               forecasts["VaR"],
                                                                forecasts["CVaR"])]
        results[model] = forecasts
        mean_scores[model] = float(forecasts["Joint score"].mean())
    summary = pd.Series(mean_scores, name="Mean joint score").sort_values()
    return summary, results

def calibrated_var_report(r_daily, forecast_date, state=None,
                          candidates=(0.97, 0.98, 0.99, 0.995, 0.999),
                          estimation_window=250, calibration_window=500, 
                          confidence=0.95):
    forecast_date = pd.Timestamp(forecast_date).normalize()
    returns = pd.Series(r_daily, dtype=float).dropna().sort_index()
    if not isinstance(returns.index, pd.DatetimeIndex):
        raise ValueError("Returns must have a DatetimeIndex.")
    history = returns.loc[returns.index < forecast_date]
    candidates = tuple(candidates)
    settings = {
        "Candidates": candidates,
        "Estimation window": estimation_window,
        "Calibration window": calibration_window,
        "Confidence": confidence
    }
    review_due = state is None
    if state is not None:
        last_review = pd.Timestamp(state["Review date"])
        if last_review > forecast_date:
            raise ValueError("State comes from a later review date. "
                             "Use state=None to recalibrate using available history.")
        review_due = (
            forecast_date.to_period("M") > last_review.to_period("M")
            or state.get("Settings") != settings
        )
    if review_due:
        best_decay, score_table = select_decay(history, candidates=candidates,
                                               estimation_window=estimation_window,
                                               calibration_window=calibration_window, confidence=confidence)
        state = {"Decay": best_decay,
                 "Review date": forecast_date,
                 "Calibration scores": score_table,
                 "Settings": settings}
    if len(history) < estimation_window:
        raise ValueError(f"Need at least {estimation_window} past returns.")
    report = var_report(history.iloc[-estimation_window:], confidence=confidence,
                        horizon=1, method="ewhs", decay=state["Decay"])
    return report, state