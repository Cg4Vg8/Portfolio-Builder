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
from shrinkage import adjusted_beta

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
