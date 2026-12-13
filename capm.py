"""CAPM expected returns, separate from the historical covariance estimator."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from capm_settings import (  # noqa: F401
    DEFAULTS,
    FREQUENCIES,
    GLOBAL,
    KEYS,
    LOCAL,
    local_key,
    migrate_settings,
    validate_settings,
)


def adjusted_beta(beta, weight=1/3):
    """Shrink raw beta toward one, with weight on the target (not raw beta)."""
    if not np.isfinite(beta) or not np.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("Invalid beta or beta shrinkage weight.")
    return float((1-weight)*beta + weight)


SOURCES = {"override": "Manual", "self": "Itself (configured benchmark)",
           "index": "Index membership", "global": "Global benchmark"}


@dataclass
class Resolution:
    """The benchmark of every asset, how it was found, and what is missing."""
    mapping: dict = field(default_factory=dict)       # ticker -> benchmark
    source: dict = field(default_factory=dict)        # ticker -> key of SOURCES
    groups: dict = field(default_factory=dict)        # ticker -> [group id] used
    unresolved: dict = field(default_factory=dict)    # ticker -> message
    candidates: dict = field(default_factory=dict)    # ticker -> [benchmarks] to choose from

    @property
    def ok(self) -> bool:
        return not self.unresolved


def _effective_groups(ticker):
    import index_groups
    return [g for g, _ in index_groups.groups_of(ticker)]


def resolve_benchmarks(tickers, mode, global_ticker, local, overrides=None,
                       groups_of=None, custom=None) -> Resolution:
    """The one benchmark resolver, used by the Optimizer tab and the engine.

    Global: every asset -> `global_ticker`. Local, in priority order:
      1. a manual override of the asset (non-empty);
      2. the asset IS a configured benchmark (the global one, a local one, a
         custom group's or another asset's override) -> itself (beta = 1 by construction);
      3. its index groups (official + mine, `groups_of`): one distinct
         benchmark among them -> that one; several -> an explicit choice is
         needed (candidates listed); groups without a benchmark -> message;
      4. otherwise the asset needs a manual benchmark.
    `local`: {group id or shipped display name: benchmark}; `custom`: {group
    id: benchmark} of my groups (default: from my workspace)."""
    import indices
    overrides = {t: str(b).strip().upper() for t, b in (overrides or {}).items()
                 if str(b or "").strip()}
    loc = {}
    for k, v in (local or {}).items():
        loc[indices.id_of(k) or k] = str(v or "").strip().upper()
    if custom is None:
        import index_groups
        custom = {g: v.get("benchmark", "") for g, v in index_groups.custom_groups().items()}
    for g, b in custom.items():
        loc.setdefault(g, str(b or "").strip().upper())
    groups_of = groups_of or _effective_groups
    configured = ({str(global_ticker or "").strip().upper()} | {b for b in loc.values() if b}
                  | set(overrides.values()))
    configured.discard("")
    r = Resolution()
    for t in tickers:
        if mode == "Global":
            r.mapping[t], r.source[t] = global_ticker, "global"
            continue
        if t in overrides:
            r.mapping[t], r.source[t] = overrides[t], "override"
            continue
        if t in configured:
            r.mapping[t], r.source[t] = t, "self"
            continue
        gids = list(groups_of(t))
        with_b = [g for g in gids if loc.get(g)]
        found = sorted({loc[g] for g in with_b})
        if len(found) == 1:
            r.mapping[t], r.source[t], r.groups[t] = found[0], "index", with_b
        elif len(found) > 1:
            r.candidates[t] = found
            r.unresolved[t] = (f"{t}: its index groups use different benchmarks "
                               f"({', '.join(found)}) — choose one.")
        elif gids:
            import index_groups
            names = ", ".join(index_groups.name_of(g) for g in gids)
            r.unresolved[t] = (f"{t}: its index group ({names}) has no benchmark — set one "
                               "for the group or assign a benchmark to the asset.")
        else:
            r.unresolved[t] = (f"{t}: not in any index group — assign a local benchmark "
                               "explicitly.")
    return r


def benchmark_map(tickers, mode, global_ticker, local, overrides=None, groups_of=None,
                  custom=None):
    """{ticker: benchmark} from resolve_benchmarks; ValueError if any asset
    has none."""
    r = resolve_benchmarks(tickers, mode, global_ticker, local, overrides, groups_of,
                           custom)
    if r.unresolved:
        raise ValueError(" ".join(r.unresolved.values()))
    return r.mapping


def _returns_with_starts(p, frequency, end=None):
    """(returns, start date of each return): daily returns between
    consecutive dates, or between the last prices of consecutive weeks /
    months (a period without any price ends the chain: no stretched return)."""
    if frequency == "Daily":
        r = p.pct_change(fill_method=None)
        starts = pd.Series(p.index, index=p.index).shift(1)
        keep = r.notna().all(axis=1) if isinstance(r, pd.DataFrame) else r.notna()
        return r[keep], pd.DatetimeIndex(starts[keep])
    freq = "W-FRI" if frequency == "Weekly" else "M"
    from frontier import complete_period_prices

    p = complete_period_prices(p, freq, end)
    if not len(p):
        return p, pd.DatetimeIndex([])
    periods = p.index.to_period(freq)
    starts = pd.Series(p.index, index=p.index).shift(1)
    r = p.pct_change(fill_method=None)
    keep = np.r_[False, np.diff(periods.asi8) == 1]
    r, starts = r.loc[keep], starts.loc[keep]
    ok = r.notna().all(axis=1) if isinstance(r, pd.DataFrame) else r.notna()
    return r[ok], pd.DatetimeIndex(starts[ok])


def rf_per_period(starts, frequency, rf, rf_history=None):
    """Risk-free return of each period (Series on the period starts): the
    annual arithmetic rate (scale of mu) known at the START of the period,
    divided by the periods per year — or the constant rf / periods per year
    when there is no rate history (custom rate). NaN before the history
    begins (never filled backward)."""
    ppy = FREQUENCIES[frequency]
    starts = pd.DatetimeIndex(starts)
    if rf_history is None:
        return pd.Series(float(rf) / ppy, index=starts)
    h = rf_history.dropna().sort_index()
    h = h[~h.index.duplicated(keep="last")]
    return pd.Series(h.reindex(starts, method="ffill").to_numpy(float) / ppy, index=starts)


def historical_premium(prices, returns, frequency, rf, rf_period=None):
    """Annual arithmetic market premium of `returns` (periods of `frequency`):
    mean(R_m,t - r_f,t) x periods per year, with r_f,t the risk-free return of
    the same period (rf_period, aligned with `returns`); without rf_period,
    mean(R_m) x periods per year - rf (constant rate)."""
    if frequency == "Daily":
        span = (prices.index[-1] - prices.index[0]).days
        per_year = len(returns) * 365.25 / span if span > 0 else 0
        # Same density bounds used by the Markowitz alignment diagnostics.
        if not 0.85 * 252 <= per_year <= 1.1 * 252:
            raise ValueError(f"Daily benchmark sample has {per_year:.0f} returns per year; "
                             "check missing sessions before annualizing.")
    if rf_period is None:
        return float(returns.mean() * FREQUENCIES[frequency] - rf)
    ex = returns.to_numpy(float) - np.asarray(rf_period, float)
    return float(np.mean(ex) * FREQUENCIES[frequency])


def pair_estimate(prices, asset, benchmark, frequency, rf, premium=None, beta_shrinkage=0.,
                  rf_history=None, *, end=None):
    """Use synchronized price endpoints, not independently aligned return dates.
    Premium and rf are annual arithmetic decimals in the portfolio currency.
    Beta is the slope of the excess returns, cov(R_a - r_f, R_m - r_f) /
    var(R_m - r_f), with r_f,t the rate known at the start of each period
    (rf_history: annual arithmetic rates by date; None = the constant rf, which
    leaves beta unchanged). Returns before the rate history begins are not
    used. If premium is None this helper uses the matched sample (excess
    returns over the same periods). Expected return = rf + beta x premium,
    with rf the current rate.
    """
    if frequency not in FREQUENCIES: raise ValueError('Invalid return frequency')
    if not np.isfinite(rf): raise ValueError("Invalid risk-free rate")
    p = prices[[asset,benchmark]].dropna().sort_index() if asset != benchmark else prices[[asset]].dropna().sort_index()
    if not p.index.is_unique or not np.isfinite(p.to_numpy()).all() or (p<=0).any().any():
        raise ValueError('Invalid paired prices')
    r, starts = _returns_with_starts(p, frequency, end)
    rfp = rf_per_period(starts, frequency, rf, rf_history)
    have = rfp.notna().to_numpy()
    r, rfp = r[have], rfp[have]
    if len(r)< {'Daily':60,'Weekly':26,'Monthly':12}[frequency]: raise ValueError('Insufficient paired returns' + ('' if have.all() else ' after the start of the risk-free rate history'))
    rf_v = rfp.to_numpy(float)
    m = r[benchmark] - rf_v; a = r[asset] - rf_v; var = float(m.var())
    if not np.isfinite(var) or var <= 1e-14: raise ValueError('Benchmark variance too small')
    beta = float(a.cov(m)/var)
    sample = p.loc[starts[have][0]:] if len(r) else p
    erp = float(historical_premium(sample, r[benchmark], frequency, rf, rf_v) if premium is None else premium)
    beta_used = adjusted_beta(beta, beta_shrinkage)
    mu = rf+beta_used*erp
    if not np.isfinite([beta,erp,mu]).all(): raise ValueError('Non-finite CAPM estimate')
    return {'beta':beta,'beta_used':beta_used,'beta_shrinkage':beta_shrinkage,'premium':erp,'expected_return':mu,'observations':len(r),
            'start':str(sample.index[0].date()),'end':str(r.index[-1].date()),'benchmark':benchmark}


def estimate_cached(tickers, end, base, rf, historical, settings, rf_history=None):
    """CAPM (or hybrid) expected returns of `tickers` from the cache.
    rf: the current annual arithmetic rate (the intercept of the CAPM line);
    rf_history: annual arithmetic rates by date of the same series (None for a
    custom rate), used for the excess returns behind beta and the historical
    premium, so that the premium is mean(R_m - r_f) over its own sample."""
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
    p, ccys, problems = (fr.load_adjusted(all_t) if settings.get('adj_only', True)
                         else fr.load_adjusted(all_t, adj_only=False))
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
            rr, st0 = _returns_with_starts(bp, "Daily")
            rfp = rf_per_period(st0, "Daily", rf, rf_history)
            have = rfp.notna().to_numpy()
            rr, rfp = rr[have], rfp[have]
            if len(rr) < 60:
                raise fr.DataError("Insufficient benchmark history", {b:"Insufficient returns for historical premium"
                                   + ("" if have.all() else " after the start of the risk-free rate history")})
            try:
                estimated_premiums[b] = historical_premium(bp.loc[st0[have][0]:], rr[b], "Daily", rf, rfp.to_numpy(float))
            except ValueError as exc:
                raise fr.DataError("Invalid benchmark history:", {b: str(exc)}) from exc
    for t in tickers:
        b = mapping[t]
        try:
            premium = estimated_premiums[b] if settings['mk_capm_premium_mode']=='Historical' else premiums[b]/100
            rows[t]=pair_estimate(conv,t,b,settings['mk_capm_frequency'],rf,premium,
                                  settings.get('mk_capm_beta_shrinkage', 100/3)/100
                                  if settings.get('mk_capm_beta_adjusted', False) else 0.,
                                  rf_history=rf_history, end=end)
        except (ValueError,KeyError) as e: raise fr.DataError('CAPM estimation failed:',{t:str(e)}) from e
    mu = pd.Series({t:r['expected_return'] for t,r in rows.items()}).reindex(historical.index)
    alpha = settings['mk_capm_alpha']/100 if settings['mk_estimator']=='Hybrid' else 1
    if not np.isfinite(mu.to_numpy()).all():
        raise fr.DataError('CAPM estimates contain non-finite values.')
    return (1-alpha)*historical+alpha*mu, rows, list(ccys.values())
