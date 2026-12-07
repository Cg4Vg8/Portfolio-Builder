"""CAPM expected returns, separate from the historical covariance estimator."""
import numpy as np
import pandas as pd
from shrinkage import adjusted_beta

from capm_settings import GLOBAL, LOCAL, DEFAULTS, KEYS, FREQUENCIES, validate_settings


def benchmark_map(tickers, mode, global_ticker, local, overrides=None):
    import indices
    out = {}
    for t in tickers:
        if mode == 'Global': out[t] = global_ticker; continue
        groups = [g for g, ts in indices.INDICES.items() if t in ts]
        if t in (overrides or {}): out[t] = overrides[t]
        elif len(groups)==1: out[t] = local[groups[0]]
        else: raise ValueError(f'{t}: assign a local benchmark explicitly.')
    return out


def returns_from_prices(p, frequency):
    if frequency == "Daily":
        return p.pct_change(fill_method=None).dropna()
    freq = "W-FRI" if frequency == "Weekly" else "M"
    p = p.groupby(p.index.to_period(freq)).tail(1)
    periods = p.index.to_period(freq)
    return p.pct_change(fill_method=None).loc[np.r_[False, np.diff(periods.asi8)==1]].dropna() if len(p) else p


def historical_premium(prices, returns, frequency, rf):
    if frequency == "Daily":
        span = (prices.index[-1] - prices.index[0]).days
        per_year = len(returns) * 365.25 / span if span > 0 else 0
        # Same density bounds used by the Markowitz alignment diagnostics.
        if not 0.85 * 252 <= per_year <= 1.1 * 252:
            raise ValueError(f"Daily benchmark sample has {per_year:.0f} returns per year; "
                             "check missing sessions before annualizing.")
    return float(returns.mean() * FREQUENCIES[frequency] - rf)


def pair_estimate(prices, asset, benchmark, frequency, rf, premium=None, beta_shrinkage=0.):
    """Use synchronized price endpoints, not independently aligned return dates.
    Premium and rf are annual arithmetic decimals in the portfolio currency.
    If premium is None this helper uses the matched sample. The application
    estimates one premium per benchmark from its own history.
    """
    if frequency not in FREQUENCIES: raise ValueError('Invalid return frequency')
    if not np.isfinite(rf): raise ValueError("Invalid risk-free rate")
    p = prices[[asset,benchmark]].dropna().sort_index() if asset != benchmark else prices[[asset]].dropna().sort_index()
    if not p.index.is_unique or not np.isfinite(p.to_numpy()).all() or (p<=0).any().any():
        raise ValueError('Invalid paired prices')
    r = returns_from_prices(p, frequency)
    if len(r)< {'Daily':60,'Weekly':26,'Monthly':12}[frequency]: raise ValueError('Insufficient paired returns')
    m = r[benchmark]; a = r[asset]; var = float(m.var())
    if not np.isfinite(var) or var <= 1e-14: raise ValueError('Benchmark variance too small')
    beta = float(a.cov(m)/var)
    erp = float(historical_premium(p, m, frequency, rf) if premium is None else premium)
    beta_used = adjusted_beta(beta, beta_shrinkage)
    mu = rf+beta_used*erp
    if not np.isfinite([beta,erp,mu]).all(): raise ValueError('Non-finite CAPM estimate')
    return {'beta':beta,'beta_used':beta_used,'beta_shrinkage':beta_shrinkage,'premium':erp,'expected_return':mu,'observations':len(r),
            'start':str(p.index[0].date()),'end':str(p.index[-1].date()),'benchmark':benchmark}


def estimate_cached(tickers, end, base, rf, historical, settings):
    import frontier as fr
    mapping = settings['mk_capm_mapping']; premiums = settings['mk_capm_premiums']
    if set(mapping) != set(tickers):
        raise fr.DataError("Every asset needs exactly one benchmark.")
    start = pd.Timestamp(end)-pd.DateOffset(years=settings['mk_capm_years'])
    rows = {}
    # Load each series once, convert before pairing; independent pairwise samples
    # do not change the historical covariance panel.
    import fx
    all_t = list(dict.fromkeys(list(tickers)+list(mapping.values())))
    p, ccys, problems = fr.load_adjusted(all_t)
    if problems: raise fr.DataError('CAPM history unavailable:', problems)
    p = p.loc[start:pd.Timestamp(end)]
    conv, info = fx.convert_prices(p,ccys,base,fr.cache_rate)
    invalid_fx = fx.unconverted(info)
    if invalid_fx:
        raise fr.DataError("CAPM FX conversion failed:", invalid_fx)
    for t in all_t:
        raw = p[t].dropna()
        if raw.empty or not np.isfinite(raw).all() or (raw <= 0).any() or (len(raw) > 1 and np.abs(np.diff(np.log(raw))).max() >= np.log(fr.UNIT_JUMP)):
            raise fr.DataError("CAPM source prices invalid:", {t:"Missing, non-finite, non-positive or inconsistent source prices"})
    estimated_premiums = {}
    if settings["mk_capm_premium_mode"] == "Historical":
        for b in set(mapping.values()):
            bp = conv[[b]].dropna()
            rr = returns_from_prices(bp, "Daily")
            if len(rr) < 60:
                raise fr.DataError("Insufficient benchmark history", {b:"Insufficient returns for historical premium"})
            try:
                estimated_premiums[b] = historical_premium(bp, rr[b], "Daily", rf)
            except ValueError as exc:
                raise fr.DataError("Invalid benchmark history:", {b: str(exc)}) from exc
    for t in tickers:
        b = mapping[t]
        try:
            premium = estimated_premiums[b] if settings['mk_capm_premium_mode']=='Historical' else premiums[b]/100
            rows[t]=pair_estimate(conv,t,b,settings['mk_capm_frequency'],rf,premium,
                                  settings.get('mk_capm_beta_shrinkage', 100/3)/100
                                  if settings.get('mk_capm_beta_adjusted', False) else 0.)
        except (ValueError,KeyError) as e: raise fr.DataError('CAPM estimation failed:',{t:str(e)}) from e
    mu = pd.Series({t:r['expected_return'] for t,r in rows.items()}).reindex(historical.index)
    alpha = settings['mk_capm_alpha']/100 if settings['mk_estimator']=='Hybrid' else 1
    if not np.isfinite(mu.to_numpy()).all():
        raise fr.DataError('CAPM estimates contain non-finite values.')
    return (1-alpha)*historical+alpha*mu, rows, list(ccys.values())
