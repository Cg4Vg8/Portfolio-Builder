"""Black-Litterman UI. The market-implied returns are calculated on request, the views and
the portfolio follow what is typed. No automatic fetches."""
from __future__ import annotations

import datetime as dt
import hashlib
import json

import numpy as np
import pandas as pd
import streamlit as st

from app import tab_markowitz as mk
from app import ui
from data import cache_store as cs
from data import saved_portfolios
from data import shares as sh
from data import workspace as ws
from engine import black_litterman as bl
from engine import constraints as cn
from engine import frontier as fr
from engine import fx
from engine.black_litterman_settings import (
    BAYESIAN,
    CAL,
    DEFAULT_VIEW_ERROR,
    INPUT_KEYS,
    MIN_VIEW_ERROR,
    OBJECTIVES,
    REFS,
    VIEW_ERROR,
    VIEW_VALUE,
    absolute_relative_views,
    capitalization_currencies,
    objective_seed,
    validate_settings,
)
from engine.black_litterman_settings import DATES as _DATES
from engine.capm_settings import LEDOIT_WOLF

_ACTIVE_INPUTS = tuple(k for k in INPUT_KEYS if k not in {
    'bl_ref', 'bl_method', 'bl_cal', 'bl_benchmark', 'bl_anchor', 'bl_historical',
    'bl_return', 'bl_opinion_type', 'bl_gamma', 'bl_cov', 'bl_saved_ref',
    'bl_compare',
})
_RISK_COVARIANCE = 'Historical'
_CALC_VERSION = 'bl-3'


def _inputs(ss) -> dict:
    out = {}
    for key in _ACTIVE_INPUTS:
        if key in ss:
            value = ss[key]
            if isinstance(value, dt.date):
                value = str(value)
            elif key == 'bl_limits_per':
                value = {t: list(pair) for t, pair in (value or {}).items()}
            out[key] = value
    return out


def _reset_editors(ss):
    """Use fresh editor identities when opening a different set of assumptions."""
    ss['bl_form_revision'] = ss.get('bl_form_revision', 0) + 1
    for key in ('bl_seed_rows', 'bl_seed_caps', 'bl_pending_objective',
                'bl_prior', 'bl_post', 'bl_result', 'bl_saved_warning'):
        ss.pop(key, None)


def _apply_saved(ss, settings: dict, titles):
    """Load compatible inputs into the market-cap model after validation."""
    validate_settings(settings, cs.is_valid_ticker)
    assets = settings['mk_assets']
    _reset_editors(ss)
    for key in INPUT_KEYS:
        ss.pop(key, None)
    ui.set_selection('bl_uni', [t for t in assets if t in titles])
    ss['bl_missing'] = {'source': 'the saved portfolio', 'tickers': [t for t in assets if t not in titles]}
    ss['bl_source'] = 'Manual selection'
    saved_inputs = settings.get('bl_inputs') or {}
    for key in _ACTIVE_INPUTS:
        value = saved_inputs.get(key, settings.get(key))
        if value is None:
            continue
        if key in _DATES:
            value = dt.date.fromisoformat(value)
        elif key == 'bl_limits_per':
            value = {t: tuple(pair) for t, pair in value.items()}
        ss[key] = value
    ss['bl_rf_base'] = ss.get('bl_base')
    ss['bl_limits_ver'] = ss.get('bl_limits_ver', 0) + 1
    caps = settings.get('bl_market_capitalizations') or []
    if caps:
        ss['bl_seed_caps'] = (ss.get('bl_end'), {row['Ticker']: row for row in caps})
    views = settings.get('bl_views') or {}
    notes = []
    if 'standard_errors' in views:
        ss['bl_seed_rows'] = views['rows']
        ss.setdefault('bl_tau', views['tau'])
    elif views.get('opinions') or views.get('rows'):
        notes.append('The saved views use a different confidence convention. Enter the views and their uncertainty for this calculation.')
    if (settings.get('bl_reference', REFS[0]) != REFS[0]
            or settings.get('bl_calibration', CAL[1]) != CAL[1]
            or views.get('covariance', _RISK_COVARIANCE) != _RISK_COVARIANCE):
        notes.append('Recalculation uses market-cap weights. The saved result is available in Saved portfolios.')
    params = settings.get('bl_objective_parameters')
    if params:
        ss['bl_objective'] = params['objective']
        ss['bl_pending_objective'] = params
    elif ss.get('bl_objective') in OBJECTIVES[2:]:
        ss['bl_pending_objective'] = {'objective': ss['bl_objective'], 'value': None}
    if notes:
        ss['bl_saved_warning'] = ' '.join(notes)

def _sig(*args):
    return hashlib.sha256(repr(args).encode()).hexdigest()


CURRENT_SOURCE = 'Yahoo Finance (current; exact as-of unknown)'


def _current_cap_from_info(info):
    """Accept an equity market cap in major quote-currency units."""
    if info.get('quoteType') != 'EQUITY':
        raise ValueError('Yahoo did not return equity metadata.')
    value = float(info['marketCap'])
    currency = info.get('currency')
    unit = sh.major_currency_code(currency)
    if not unit or not np.isfinite(value) or value <= 0:
        raise ValueError('Yahoo did not return a positive market cap and currency.')
    if currency in fx.MINOR_UNITS:
        count = float(info['sharesOutstanding'])
        price = float(info['regularMarketPrice'])
        scale = fx.MINOR_UNITS[currency][1]
        estimate = count * price * scale
        if not np.isfinite(estimate) or estimate <= 0:
            raise ValueError('The quote subunit could not be verified.')
        # Class-level share counts can differ from issuer-wide market caps.
        # Only accept a denomination compatible with the implied order of magnitude.
        plausible = [candidate for candidate in (value, value * scale)
                     if .25 <= candidate / estimate <= 4]
        if len(plausible) != 1:
            raise ValueError('The market cap denomination could not be verified.')
        value = plausible[0]
    return value, unit


def _fetch_caps(titles, end):
    """Fetch current-only equity caps when dated share counts are unavailable."""
    import yfinance as yf

    if not current_caps_allowed(end):
        return {}
    rows = {}
    for ticker in titles:
        if cs.is_private(ticker) or cs.asset_info(ticker).get('type') != 'Stock':
            continue
        try:
            cs._yahoo_gate()
            info = yf.Ticker(ticker).get_info()
            value, currency = _current_cap_from_info(info)
            issuer = str(info.get('longName') or info.get('shortName')
                         or cs.asset_info(ticker).get('name') or ticker)
            row = {'Ticker': ticker, 'Amount': value, 'Currency': currency,
                   'Issuer': issuer, 'Source': CURRENT_SOURCE}
            cs._update_meta(ticker, {'bl_current_cap': {'retrieved': str(end), 'row': row}})
        except (KeyError, TypeError, ValueError, ArithmeticError, OSError) as exc:
            rows[ticker] = f'Yahoo Finance: {exc}'
        except Exception as exc:  # provider and transport exceptions vary by version
            rows[ticker] = f'Yahoo Finance: {type(exc).__name__}'
        else:
            rows[ticker] = row
    return rows

def current_caps_allowed(end) -> bool:
    """Yahoo's current market caps (as-of date unknown) stand only for an end
    date of today: the same rule for the Fetch button and for the prior, also
    for a saved analysis reopened later. (The Close of a capitalization from
    the cache may be up to shares.PRICE_DAYS before the end date: weekends.)"""
    return end == dt.date.today()


_CAP_MEMO = {}


def _cap_from_cache(ticker, end):
    """Capitalization of a cached stock, ETF or fund at the end date
    (shares.cap_at: shares × Close, or fund size moved with the price), in the
    major unit of its currency: a capitalization row, or None with the reason.
    Only data known at the end date (a fund size retrieved later is not used).
    A value is remembered per stored version of the history, so reruns read
    nothing; a missing one is computed again (e.g. after an FX update)."""
    if cs.is_private(ticker):
        return None, 'imported: enter its capitalization manually'
    meta = cs._read_meta_ro(ticker)
    key = (ticker, str(end), meta.get('digest'), json.dumps(
        [meta.get('shares'), meta.get('fund_assets'), cs.ticker_currency(ticker)],
        default=str), id(sh._doc()))
    info = cs.asset_info(ticker)
    is_fund = info.get('type') in sh.FUNDS
    if is_fund or key not in _CAP_MEMO:
        cap, why = (None, 'not a stock, ETF or fund: enter its capitalization manually')
        if info.get('type') == 'Stock' or info.get('type') in sh.FUNDS:
            cap, why = sh.cap_at(ticker, end, cs.load_column(ticker, 'Close'),
                                 {**meta, 'info': {**(meta.get('info') or {}), 'type': info.get('type')}},
                                 cs.ticker_currency(ticker) or '', available=True)
        if cap is None:
            live = meta.get('bl_current_cap') or {}
            if current_caps_allowed(end) and live.get('retrieved') == str(end) and live.get('row'):
                return dict(live['row']), None
            return None, why
        row = {'Ticker': ticker, 'Amount': round(cap['value'], 0), 'Currency': cap['currency'],
               'Issuer': str(info.get('name') or ticker), 'Source': cap['basis']}
        if is_fund:
            return row, None
        _CAP_MEMO[key] = row
    return dict(_CAP_MEMO[key]), None


def _fetch_missing(titles, end):
    """Fetch dated records in the same workspace as the requesting session."""
    from concurrent.futures import ThreadPoolExecutor

    owner = ws.space()

    def one(ticker):
        try:
            with ws.bound(owner), cs.own_job():
                meta = cs._read_meta(ticker)
                asset = cs.asset_info(ticker)
                if cs.is_private(ticker) or (asset.get('type') in sh.FUNDS and not current_caps_allowed(end)):
                    return ticker, None
                meta.setdefault('info', {})['type'] = asset.get('type')
                updates = sh.ensure(ticker, meta, force=True)
                if updates:
                    meta.update(updates)
                    cs._update_meta(ticker, {**updates, 'market_cap': sh.latest_cap(ticker, meta)})
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            return ticker, str(exc)
        return ticker, None

    if not titles:
        return {}
    with ThreadPoolExecutor(max_workers=min(6, len(titles))) as pool:
        return {t: error for t, error in pool.map(one, titles) if error}

def _cache_caps(titles, end, base):
    """Capitalization rows from the cache (see _cap_from_cache); a manual row,
    with the reason in Source, where none can be computed."""
    rows = []
    for t in titles:
        row, why = _cap_from_cache(t, end)
        rows.append(row or {'Ticker': t, 'Amount': None, 'Currency': base, 'Issuer': str(cs.asset_info(t).get('name') or t),
                            'Source': f'Manual ({why})'})
    return rows


def _capitalization_in_base(row, base, end):
    ticker = row['Ticker']
    if not current_caps_allowed(end) and str(row.get('Source', '')).startswith(CURRENT_SOURCE):
        raise ValueError('Current Yahoo capitalizations are available for today. Enter a dated value for the historical analysis.')
    currencies = capitalization_currencies([row])
    amount = row.get('Amount')
    if not _positive_cap(amount) or not currencies or not str(row.get('Issuer') or '').strip():
        raise ValueError(f'{ticker}: enter a positive capitalization, a major currency and an issuer.')
    currency = currencies[0]
    if currency != base:
        rate, reason = fx.resolve_rate(currency, base, fr.cache_rate, dates=pd.DatetimeIndex([pd.Timestamp(end)]))
        if rate is None:
            raise ValueError(f'{ticker}: {reason}.')
        if pd.isna(rate.iloc[0]):
            raise ValueError(f'{ticker}: missing or stale {currency} to {base} exchange rate on {end}.')
        amount *= float(rate.iloc[0])
    if not _positive_cap(amount):
        raise ValueError(f'{ticker}: invalid converted capitalization.')
    return amount


def _representative_caps(caps, base, end):
    """Use one listing per issuer and keep the original order of retained assets."""
    groups = {}
    for row in caps:
        issuer = str(row.get('Issuer') or '').strip().casefold()
        identity = ('issuer', issuer) if issuer else ('ticker', row['Ticker'])
        groups.setdefault(identity, []).append(row)
    dropped = {}
    for group in groups.values():
        if len(group) < 2:
            continue
        ranked = []
        for row in group:
            try:
                amount = _capitalization_in_base(row, base, end)
            except ValueError:
                amount = 0.0
            ranked.append((-amount, row['Ticker']))
        _, representative = min(ranked)
        for row in group:
            if row['Ticker'] != representative:
                dropped[row['Ticker']] = representative
    return [row for row in caps if row['Ticker'] not in dropped], dropped


def _market_weights(titles, caps, base, end):
    """Positive end-date capitalizations in one currency, normalized to one."""
    if [row.get('Ticker') for row in caps] != list(titles):
        raise ValueError('Capitalization rows must match the selected assets in order.')
    amounts = [_capitalization_in_base(row, base, end) for row in caps]
    issuers = {row['Issuer'].strip().casefold() for row in caps}
    if len(issuers) != len(caps):
        raise ValueError('Duplicate issuer. Select one listing per issuer for the market portfolio.')
    return bl.normalize_weights(amounts)


def _positive_cap(value):
    return value is not None and pd.notna(value) and np.isfinite(value) and value > 0


def _market_cap_inputs(ss, selected, end, base):
    scope = _sig(selected, end, base)[:12]
    defaults = _cache_caps(selected, end, base)
    saved_end, saved = ss.get('bl_seed_caps', (None, {}))
    if saved_end == end:
        saved = {t: row for t, row in saved.items()
                 if current_caps_allowed(end) or not row['Source'].startswith(CURRENT_SOURCE)}
    else:
        saved = {}
    overrides = ss.get('bl_cap_edits_' + scope, saved)
    seed = [overrides.get(row['Ticker'], row) for row in defaults]
    table = pd.DataFrame(seed)
    table['Amount'] = pd.to_numeric(table['Amount'], errors='coerce')
    caps = st.data_editor(
        table, hide_index=True, disabled=['Ticker', 'Source'], width='stretch', placeholder='',
        key='bl_ref_editor_' + _sig(scope, ss.get('bl_form_revision', 0), seed)[:16],
        column_config={'Amount': st.column_config.NumberColumn('Market cap or fund size', format='localized')},
    ).to_dict('records')
    for original, row in zip(seed, caps):
        if _positive_cap(row.get('Amount')) and any(
                row[key] != original.get(key) for key in ('Amount', 'Currency')):
            row['Source'] = 'Manual entry'
    missing = [row['Ticker'] for row in caps if not _positive_cap(row.get('Amount'))]
    typed = [row['Ticker'] for row in caps if row['Source'] == 'Manual entry']    # the table still shows the old source
    st.caption(f'{len(caps) - len(missing)} of {len(caps)} capitalizations available for {end}.'
               + (f" Entered by hand: {', '.join(typed)}." if typed else ''))
    fetchable = [t for t in missing if not cs.is_private(t)
                 and (cs.asset_info(t).get('type') == 'Stock' or current_caps_allowed(end))]
    manual = [t for t in missing if t not in fetchable]
    if missing:
        st.warning(' '.join(
            (['Missing capitalization for ' + ', '.join(fetchable)
              + ': fetch it, or enter an amount and a currency.'] if fetchable else [])
            + (['Enter the capitalization (amount and currency) of ' + ', '.join(manual)
                + ' in the table: it cannot be fetched.'] if manual else [])))
    if fetchable and st.button('Fetch missing market capitalizations', key='btn_bl_caps'):
        with st.spinner('Fetching missing market capitalizations…'):
            errors = _fetch_missing(fetchable, end)
            refreshed = {row['Ticker']: row for row in _cache_caps(fetchable, end, base)}
            still = [t for t, row in refreshed.items() if not _positive_cap(row.get('Amount'))]
            with cs.own_job():
                current = _fetch_caps(still, end)
        edits = {row['Ticker']: row for row in caps if _positive_cap(row.get('Amount'))}
        for ticker, row in refreshed.items():
            direct = current.get(ticker)
            if isinstance(direct, dict):
                edits[ticker] = direct
            elif _positive_cap(row.get('Amount')):
                edits[ticker] = row
            elif direct or errors.get(ticker):
                edits[ticker] = {**row, 'Source': direct or errors[ticker]}
        ss['bl_cap_edits_' + scope] = edits
        st.rerun()
    return caps



ABS_RETURN = 'Expected return (%)'
REL_SPREAD = 'Outperformance (pp)'


def _view_editor(kind, titles, seed_rows, columns, config, tag):
    rows = [r for r in seed_rows if r.get('Type') == kind]
    frame = pd.DataFrame(rows, columns=columns).astype(
        {c: ('float64' if c in (ABS_RETURN, REL_SPREAD, VIEW_ERROR) else 'string') for c in columns})
    return st.data_editor(
        frame, num_rows='dynamic', hide_index=True, width='stretch', placeholder='', column_config=config,
        key=f'bl_view_editor_{tag}_' + _sig(titles, BAYESIAN, st.session_state.get('bl_form_revision', 0))[:12])


def _uncertainty_rows(titles, tau):
    st.caption('Say where you disagree with the market: the portfolio below follows as you type. '
               'A row is used once all its cells are filled. With no views the portfolio is the market.')
    seed = [dict(r) for r in st.session_state.get('bl_seed_rows') or []]
    for r in seed:                                   # saved rows use the generic value column
        if r.get('Type') == 'Absolute':
            r[ABS_RETURN] = r.get(VIEW_VALUE)
        elif r.get('Type') == 'Relative':
            r[REL_SPREAD] = r.get(VIEW_VALUE)
    # no `step` in these columns: it cuts what is typed (8.25 became 8.2)
    error = st.column_config.NumberColumn(
        VIEW_ERROR, min_value=MIN_VIEW_ERROR, default=DEFAULT_VIEW_ERROR, required=True,
        help='Enter one standard error in percentage points. For a view of 8%, an uncertainty of 3 '
             'places 5% and 11% one standard error from the estimate.')
    # one under the other: side by side the uncertainty column was out of sight
    st.markdown('**Absolute views** · the expected annual return of one asset')
    absolute = _view_editor('Absolute', titles, seed, ['Asset', ABS_RETURN, VIEW_ERROR], {
        'Asset': st.column_config.SelectboxColumn(options=titles, required=True),
        ABS_RETURN: st.column_config.NumberColumn(
            required=True, help='Enter the expected annual total return as a percentage, for example 8 for 8%.'),
        VIEW_ERROR: error}, 'abs')
    st.markdown('**Relative views** · one asset against another')
    relative = _view_editor('Relative', titles, seed,
                            ['Asset', 'Versus', REL_SPREAD, VIEW_ERROR], {
        'Asset': st.column_config.SelectboxColumn(
            options=titles, required=True, help='Choose the asset whose expected return you want to compare.'),
        'Versus': st.column_config.SelectboxColumn(
            'Versus', options=titles, required=True, help='Choose the comparison asset.'),
        REL_SPREAD: st.column_config.NumberColumn(
            required=True,
            help='Expected annual return of the first asset minus that of the comparison asset, in percentage points. '
                 'Enter a negative value if you expect the first asset to underperform.'),
        VIEW_ERROR: error}, 'rel')

    def clean(v):
        return None if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA else v
    rows = ([{'Type': 'Absolute', 'Asset': clean(r['Asset']), 'Versus': None,
              VIEW_VALUE: clean(r[ABS_RETURN]), VIEW_ERROR: clean(r[VIEW_ERROR])}
             for r in absolute.astype(object).to_dict('records')]
            + [{'Type': 'Relative', 'Asset': clean(r['Asset']), 'Versus': clean(r['Versus']),
                VIEW_VALUE: clean(r[REL_SPREAD]), VIEW_ERROR: clean(r[VIEW_ERROR])}
               for r in relative.astype(object).to_dict('records')])
    rows = [r for r in rows if any(r[k] is not None for k in ('Asset', 'Versus', VIEW_VALUE))]
    P, Q, errors = absolute_relative_views(titles, rows)
    return {'P': P, 'Q': Q, 'standard_errors': errors, 'tau': tau,
            'covariance': _RISK_COVARIANCE, 'rows': rows}


def _kept(ss, key, sig, compute):
    """ss[key] while its inputs are the same, else computed again: the views and the
    portfolio follow what is typed, and a plain rerun computes nothing."""
    if (ss.get(key) or {}).get('sig') != sig:
        ss.pop(key, None)
        ss[key] = {**compute(), 'sig': sig}
    return ss[key]


def _show_view_effects(rows, result, S, prior, rf, tau):
    """Each view by name: the market, the view, what comes out and how much it counts."""
    P = result.P
    st.markdown('**What your views change** · expected annual return, or difference for a relative view')
    ui.show_df(pd.DataFrame({
        'View': [r['Asset'] + (f" vs {r['Versus']}" if r['Versus'] else '') for r in rows],
        'Market-implied': P @ prior, 'Your view': result.Q + rf * P.sum(axis=1),
        'Result': P @ result.adjusted, 'Strength': bl.view_strength(S, P, result.omega, tau),
    }), hide_index=True, column_config={
        **{c: ui.pct_col() for c in ('Market-implied', 'Your view', 'Result')},
        'Strength': ui.pct_col(help='How far this view alone moves the return from the market-implied one (0%) to '
                                    'yours (100%). Lower its uncertainty to make it stronger. Views on related '
                                    'assets also move each other.')})


CHART_ASSETS = 15


def _show_changes(selected, w, optimized, prior, mu, names):
    """The portfolio against the market, largest changes first: one table, and the
    weights drawn when at least one moves."""
    change = np.round(optimized - w, 6) + 0.0                    # no "-0.00%"
    order = np.lexsort((-w, -np.abs(change)))
    table = pd.DataFrame({
        'Ticker': selected, 'Implied return': prior, 'Your return': mu,
        'Market weight': w, 'Your weight': optimized, 'Change': change}).iloc[order]
    ui.show_df(table, hide_index=True, column_config={
        c: ui.pct_col() for c in table.columns if c != 'Ticker'})
    if not change.any():
        return
    from app.charts import MARKET_PAIR, market_weights_chart, pair_data, show_remembered
    top = table.head(CHART_ASSETS)
    show_remembered('bl_weights', (len(top),), lambda: market_weights_chart(len(top)),
                    pair_data(top, MARKET_PAIR, names))
    if len(table) > len(top):
        st.caption(f'The {len(top)} largest changes of {len(table)} assets.')


def _objective_input(ss,obj,label,tag,lower,upper,default,result_sig):
    """Targets use dynamic frontier-specific widget keys. Seed a loaded target
    only once, before widget creation; retain it across recalculation and
    require consent if it is now unavailable rather than silently clipping."""
    key=f"bl_{tag}_{result_sig[:8]}_{ss.get('bl_form_revision',0)}"
    pending=ss.get('bl_pending_objective')
    seed,outside=objective_seed(pending,obj,lower,upper)
    needs_choice=bool(pending and pending.get('objective')==obj and (outside or seed is None))
    if needs_choice:
        if outside:
            st.warning(f"The target {pending['value']*100:.6g}% is outside this frontier's feasible interval [{lower:.6g}%, {upper:.6g}%].")
        else:
            st.warning('This saved portfolio does not contain its original requested target.')
    if key not in ss:
        ss[key]=seed if seed is not None else min(max(default,lower),upper)
    # A degenerate frontier has only one achievable value.
    if upper-lower<=1e-10:
        value=lower if seed is None else seed
        st.caption(f'{label}: {value:.6g} (only feasible value)')
    else:
        value=st.number_input(label,min_value=lower,max_value=upper,key=key)
    if needs_choice and not st.checkbox('Use this new feasible target',key='bl_accept_'+key):
        return None
    ss['bl_pending_objective']={'objective':obj,'value':value/100}
    return value


def render():
    ss=st.session_state
    st.write('## Black-Litterman optimization')
    st.caption('Start from the returns the market implies, say where you disagree, and see how the portfolio changes.')
    titles=mk.cached_titles()
    if len(titles)<2:
        st.info('Download at least two investable assets in Catalog first.'); return
    saved_inputs=ss.pop('_bl_load_settings',None)
    saved_name=ss.pop('_bl_load_name','')
    if saved_inputs is not None:
        try:
            _apply_saved(ss,saved_inputs,titles)
            ss['bl_loaded']=saved_name
            ss.pop('_bl_load_assets',None)
        except (ValueError,TypeError,ArithmeticError) as e:
            st.error('Saved Black-Litterman settings not loaded: '+str(e))
            return
    pending=ss.pop('_bl_load_assets',None)
    if pending is not None:
        _reset_editors(ss)
        ui.set_selection('bl_uni', [t for t in pending if t in titles])
        ss['bl_missing']={'source':'the selected source','tickers':[t for t in pending if t not in titles]}
        ss.pop('bl_loaded',None)
    if ss.get('bl_prior') is not None:
        ss.pop('bl_loaded',None)
    if ss.get('bl_loaded'):
        st.info(f"Assets, period, currency, risk-free choice, capitalizations, views and objective loaded from the saved portfolio "
                f"'{ss['bl_loaded']}'. Press *Calculate market-implied returns*: "
                "the results use the current data.")
    st.markdown('### 1. Investment universe')
    source=st.radio('Asset selection',['Manual selection','Saved watchlist','Saved portfolio'],key='bl_source',horizontal=True)
    if source!='Manual selection':
        from data import watchlists
        opts=watchlists.names() if source=='Saved watchlist' else saved_portfolios.list_allocations()
        selected_source=st.selectbox('Source',opts,index=None,key='bl_source_id_'+source,format_func=(lambda x:saved_portfolios.summary(x)['name']) if source=='Saved portfolio' else str)
        if st.button('Use selected source',disabled=selected_source is None,key='btn_bl_source'):
            data=watchlists.load(selected_source) if source=='Saved watchlist' else saved_portfolios.load_allocation(selected_source)
            ss['_bl_load_assets']=data.get('tickers',data.get('assets',list(data.get('weights',{}))))
            st.rerun()
    arrived=mk.missing_block('bl',titles)
    if arrived:
        ui.set_selection('bl_uni',{*ss.get('bl_uni_sel',()),*arrived})
    missing=(ss.get('bl_missing') or {}).get('tickers')
    selected=ui.pick(mk._universe_table(titles),'bl_uni',filters=('Index','Country','Currency','Sector','Type','Coverage','Data'),height=240,
                     filter_defaults={'Coverage':list(mk.MIN_5Y)})       # as in Markowitz
    today=dt.date.today(); c1,c2,c3=st.columns(3)
    start=c1.date_input('Start date',value=(pd.Timestamp(today)-pd.DateOffset(years=mk.DEFAULT_YEARS)).date(),min_value=dt.date(1900,1,1),max_value=today,key='bl_start',format='YYYY-MM-DD')
    end=c2.date_input('End date',value=today,min_value=dt.date(1900,1,1),max_value=today,key='bl_end',format='YYYY-MM-DD')
    base=c3.selectbox('Analysis currency',fx.BASE_CURRENCIES,key='bl_base')
    adj_only=st.checkbox(mk.ADJ_ONLY_LABEL,value=True,key='bl_adj_only',help=mk.ADJ_ONLY_HELP)
    previous_rf=ss.get('bl_rf_sel') if ss.get('bl_rf_base')==base else None
    rf,rf_txt,rf_key,_=mk._rf_block(base,end,prefix='bl')
    if previous_rf and rf_key!=previous_rf:
        st.warning('The previous risk-free series is unavailable. Review the current selection before calculating.')
    st.markdown('### 2. Market equilibrium')
    st.caption('Market weights reflect each stock’s market capitalization or each fund’s size on the analysis date.')
    todo = [text for needed, text in (
        (len(selected) < 2, f'choose at least two assets ({len(selected)} selected)'),
        (missing, 'download the missing assets, or press *Use the available ones only*'),
        (start >= end, 'choose a start date before the end date'),
        (rf is None, 'choose a risk-free rate, or a custom one')) if needed]
    if todo:
        st.info('To continue: ' + '; '.join(todo) + '.')
        return
    stat=fr.universe_status(selected,start,end,base,adj_only); bad=stat[stat['Status']=='Excluded']
    if not bad.empty:  # the same eligibility rules as Markowitz (frontier.universe_status)
        st.warning('Not eligible for this period and currency: '+'; '.join(f'{r.Ticker}: {r.Reason}' for r in bad.itertuples()))
        st.button(f'Remove ineligible assets from selection ({len(bad)})',key='btn_bl_remove_ineligible',on_click=ui.set_selection,args=('bl_uni',stat.loc[stat['Status']=='Eligible','Ticker'].tolist()))
        return
    if ss.get('bl_saved_warning'):
        st.info(ss['bl_saved_warning'])
    caps = _market_cap_inputs(ss, selected, end, base)
    caps, dropped = _representative_caps(caps, base, end)
    if dropped:
        st.info(f"The market portfolio uses {ui.count(len(caps), 'issuer')} from {len(selected)} selected tickers. "
                'Skipped listings and their representatives: '
                + ', '.join(f'{ticker} → {representative}' for ticker, representative in dropped.items()) + '.')
        selected = [row['Ticker'] for row in caps]
        if len(selected) < 2:
            st.warning('Choose assets from at least two issuers for Black-Litterman.')
            return
    with st.expander('Model settings: risk aversion, uncertainty, covariance (the defaults suit most cases)',
                     key='bl_model_open'):
        c1, c2 = st.columns(2)
        delta = c1.number_input(
            'Market risk aversion (δ)', min_value=.000001, value=2.5, step=.1, format='%g', key='bl_lambda',
            help='Higher risk aversion increases the market risk premium implied by the same portfolio weights and covariance.')
        tau = c2.number_input(
            'Prior uncertainty (τ)', min_value=.000001, value=.05, step=.01, format='%g', key='bl_tau',
            help='Scales uncertainty about equilibrium returns. With view uncertainty fixed, a higher τ gives views more influence.')
        cov = mk.covariance_inputs('bl', selected, default=LEDOIT_WOLF)
    index_map = cov.get('bl_cov_index_map') or {}
    for row in caps:
        currencies = capitalization_currencies([row])
        if currencies:
            row['Currency'] = currencies[0]
    indices = sorted(set(index_map.values()))
    currencies = ([cs.ticker_currency(t) for t in selected + indices]
                  + capitalization_currencies(caps))
    deps = mk.data_inputs(selected + indices, currencies, base, rf_key)
    fp = cs.fingerprint(deps)
    sig = _sig(_CALC_VERSION, selected, start, end, base, adj_only, rf.rate, rf_key, caps, delta, fp, cov)
    if st.button('Calculate market-implied returns', key='btn_bl_prior', type='primary',
                 disabled=not all(_positive_cap(row.get('Amount')) for row in caps)):
        for key in ('bl_prior', 'bl_post', 'bl_result'):
            ss.pop(key, None)
        try:
            w = _market_weights(selected, caps, base, end)
            panel = fr.build_panel(selected, start, end, base, adj_only)
            est = fr.estimate_panel(panel, cov['bl_cov_frequency'], cov['bl_cov_estimator'],
                                    index_map or None, adj_only)
            hist, S = est.mu, est.sigma
            prior = bl.prior(S, w, delta, rf.rate)
            if cs.fingerprint(deps) != fp:
                raise ValueError('Reference data changed during calculation. Calculate the prior again.')
            ss['bl_prior'] = {'sig': sig, 'panel': panel, 'hist': hist, 'S': S, 'w': w,
                              'd': delta, 'prior': prior, 'deps': deps, 'fp': fp, 'estimates': est}
        except (ValueError, TypeError, fr.FrontierError, ArithmeticError, OSError) as exc:
            st.error(str(exc))
    r=ss.get('bl_prior')
    if r is None or r['sig']!=sig:
        if r is not None: st.warning('Prior is outdated. Calculate again.')
        return
    panel,hist,S,w,prior=r['panel'],r['hist'],r['S'],r['w'],r['prior']
    st.caption(f'Sample: {panel.prices.index[0].date()} to {panel.prices.index[-1].date()} · {panel.T} returns · δ {r["d"]:.6g} · τ {tau:.6g}')
    for note in panel.notes: st.warning(note)
    if r.get('estimates') is not None:
        e=r['estimates']
        st.caption(f"Σ: {mk.COV_LABELS.get(e.method,e.method)}, {e.observations} {e.frequency.lower()} returns · {e.reason}"
                   +(f" · shrinkage intensity {e.intensity:.2%}" if e.intensity is not None else ''))
        for note in e.notes: st.warning(note)
        if e.betas:
            st.caption('Index model betas: ' + ', '.join(f'{t} {b:.2f} ({e.index_map[t]})' for t, b in e.betas.items()))
    ui.show_df(pd.DataFrame({'Ticker':selected,'Market weight':w,'Historical return':hist.to_numpy(),'Market-implied return':prior}),hide_index=True,column_config={c:ui.pct_col() for c in ['Market weight','Historical return','Market-implied return']})
    st.markdown('### 3. Investor views')
    try:
        spec = _uncertainty_rows(selected, tau)
    except (ValueError, TypeError) as e:
        st.warning(str(e))
        return
    view_sig = _sig(sig, spec)
    try:
        result = _kept(ss, 'bl_post', view_sig, lambda: {'result': bl.bayesian(
            S, prior, spec['P'], spec['Q'], tau=tau, rf=rf.rate,
            omega=np.diag(np.square(spec['standard_errors'])))})['result']
    except (ValueError, ArithmeticError) as e:
        st.error(str(e))
        return
    if spec['rows']:
        _show_view_effects(spec['rows'], result, S, prior, rf.rate, tau)
    st.markdown('### 4. Portfolio optimization')
    with st.expander('Portfolio constraints', expanded=bool(ss.get('bl_cons_on'))):
        lim = mk._limits_block(selected, prefix='bl')
    if lim and cn.feasibility(lim, selected):                    # the limits say why, above
        return
    result_sig = _sig(view_sig, lim)
    try:
        front = _kept(ss, 'bl_result', result_sig, lambda: {'result': result, 'front': fr.compute_frontier(
            pd.Series(result.adjusted, index=selected), S, rf=rf.rate, limits=lim)})['front']
    except (ValueError, TypeError, fr.FrontierError, ArithmeticError, OSError) as exc:
        st.error(str(exc))
        return
    names={t:mk.label(t) for t in selected}
    available=OBJECTIVES[:4]+([OBJECTIVES[4]] if fr.cml_bounds(front) is not None and fr.cml_bounds(front)[0]>0 else [])
    if ss.get('bl_objective') not in available and ss.get('bl_objective') is not None:
        st.warning('The previous objective is not available on this frontier. Choose another objective.')
        ss['bl_objective']=None
    choice, figures = st.columns([1, 2], gap='large')
    obj=choice.selectbox('Portfolio objective',available,key='bl_objective',index=0)
    if obj is None:
        return
    requested=None
    if obj=='Maximum Sharpe Ratio': p=front.tangency
    elif obj=='Global Minimum Variance': p=front.gmv
    else:
        if obj=='Target expected return':
            lower,upper=front.ok_points[0].ret*100,front.ok_points[-1].ret*100
            label,tag='Target return (%)','target'
        elif obj=='Target volatility':
            lower,upper=front.ok_points[0].vol*100,front.ok_points[-1].vol*100
            label,tag='Target volatility (%)','vol'
        else:
            lower,upper=0.,fr.cml_bounds(front)[0]*100
            label,tag='Risky allocation (%)','alpha'
        default=100. if tag=='alpha' else lower
        with choice:
            objective_value=_objective_input(ss,obj,label,tag,float(lower),float(upper),float(default),result_sig)
        if objective_value is None:
            return
        requested=objective_value/100
        if tag=='target': p=fr.frontier_point(front,requested)
        elif tag=='vol': p=fr.frontier_point_for_vol(front,requested)
        else: p=fr.cml_point(front,requested)
    if p is None or not getattr(p,'ok',True): st.warning(front.tangency_note or 'No feasible selected portfolio.'); return
    if hasattr(p,'certified') and not p.certified:
        st.warning('Solver did not certify optimality: '+(p.message or 'see solver diagnostics')); return
    sr=p.sharpe(rf.rate)
    with figures:
        ui.metric_row([('Expected return',f'{p.ret:.2%}'),('Volatility',f'{p.vol:.2%}'),('Sharpe',f'{sr:.3f}' if np.isfinite(sr) else 'Undefined')])
    market_return = float(w @ front.mu.to_numpy())
    market_vol = float(np.sqrt(max(0.0, w @ front.sigma.to_numpy() @ w)))
    market_sharpe = f'{(market_return - rf.rate) / market_vol:.3f}' if market_vol > 1e-12 else 'Undefined'
    views = len(result.P)                        # a row with an empty cell never gets here
    st.caption(f'{ui.count(views, "view") if views else "No view"} used. '
               f'Market benchmark on the same estimates · expected return {market_return:.2%} '
               f'· volatility {market_vol:.2%} · Sharpe {market_sharpe}')
    optimized = p.weights.reindex(selected).fillna(0).to_numpy()
    if not views and obj == 'Maximum Sharpe Ratio' and lim is None:
        st.info('Without views the best portfolio is the market itself. Add a view in step 3 to move away from it.')
    elif views and obj == 'Global Minimum Variance':
        st.info('The minimum-variance weights do not depend on expected returns: your views do not change them. '
                'Choose another objective to use the views.')
    _show_changes(selected, w, optimized, prior, front.mu.to_numpy(), names)
    with st.expander("Expected returns and model matrices", key="bl_diagnostics_open", on_change="rerun") as section:
        if section.open:
            ret=pd.DataFrame({'Ticker':selected,'Historical':hist.to_numpy(),'Prior':prior,'Adjusted':front.mu.to_numpy(),'Difference vs prior':front.mu.to_numpy()-prior})
            ui.show_df(ret,hide_index=True,column_config={c:ui.pct_col() for c in ret.columns if c!='Ticker'})
            if views:
                with st.expander('Model matrices', key='bl_matrices_open', on_change="rerun") as section:
                    if section.open:
                        st.write('View exposures (P)')
                        ui.show_df(pd.DataFrame(result.P, columns=selected))
                        st.write('View targets in excess-return units (Q)')
                        ui.show_df(pd.DataFrame({'Q': result.Q}))
                        st.write('View error covariance (Ω)')
                        ui.show_df(pd.DataFrame(result.omega))
            st.download_button('Export expected returns CSV',ret.to_csv(index=False),'bl_returns.csv',key='dl_bl_returns')
    with st.expander("Efficient frontier", key="bl_chart_open", on_change="rerun") as section:
        if section.open:
            mk.show_frontier('bl_frontier', front, names, p)

    st.markdown('### 5. Allocation')
    cap=st.columns([1,3])[0].number_input(f'Capital ({base})',min_value=1.,value=10000.,key='bl_capital')
    table,alloc,note=mk.weights_table(p,names,cap,fr.end_prices(selected,panel.prices.index[-1],base),base=base)
    ui.show_df(table,hide_index=True,column_config=mk.table_config(table))
    if note: st.caption(note)
    mk.analytics_block({'panel':panel,'frontier':front},p,names,prefix='bl')
    mk._var_block({'panel':panel,'frontier':front},p,cap,prefix='bl')
    st.subheader('Save portfolio')
    s1,s2=st.columns([3,1],vertical_alignment='bottom')
    name=s1.text_input('Portfolio name',key='bl_save_name',placeholder='e.g. bl_max_sharpe')
    if s2.button(':material/save: Save portfolio',disabled=not name.strip(),key='btn_bl_save',width='stretch'):
        if len(name.strip())>120: st.error('Use a name of at most 120 characters.'); return
        estimates = r['estimates']
        rep = {
            'kind': 'black_litterman',
            'optimization_model': 'Black-Litterman',
            'calc_version': _CALC_VERSION,
            'objective': obj,
            'weights': {t: float(v) for t, v in p.weights.items()},
            'cash_share': float(getattr(p, 'cash', 0.0)),
            'expected_return': float(p.ret),
            'volatility': float(p.vol),
            'sharpe': float(sr) if np.isfinite(sr) else None,
            'risk_free_rate': rf.rate,
            'risk_free': rf_txt,
            'base_currency': base,
            'effective_period': [str(panel.prices.index[0].date()), str(panel.prices.index[-1].date())],
            'assets': selected,
            'data_fingerprint': fr.fingerprint(panel.R),
            **fr.price_provenance(panel),
            'covariance_estimator': estimates.method,
            'covariance_frequency': estimates.frequency,
            'covariance_observations': estimates.observations,
            'covariance_shrinkage': estimates.intensity,
            'covariance_index_map': estimates.index_map,
            'covariance_betas': estimates.betas,
            'table': table.astype(object).where(pd.notna(table), None).to_dict('records'),
            'settings': {
                'mk_assets': selected,
                'bl_model': BAYESIAN,
                'bl_reference': REFS[0],
                'bl_reference_weights': w.tolist(),
                'bl_market_capitalizations': caps,
                'bl_calibration': CAL[1],
                'bl_lambda': r['d'],
                'bl_views': spec,
                'bl_start': str(start),
                'bl_end': str(end),
                'bl_base': base,
                'bl_rf_sel': rf_key,
                'bl_rf_rate': rf.rate,
                'bl_limits': lim.to_dict() if lim else None,
                'bl_prior': prior.tolist(),
                'bl_covariance_estimator': estimates.method,
                'bl_historical_covariance': S.to_numpy().tolist(),
                'bl_posterior': front.mu.tolist(),
                'bl_covariance': front.sigma.to_numpy().tolist(),
                'bl_inputs': _inputs(ss),
                'bl_objective_parameters': {'objective': obj, 'value': requested},
            },
        }
        # JSON must not contain NaN; missing capitalization editor values are not accepted in cap mode.
        try:
            json.dumps(rep,allow_nan=False)
            saved_portfolios.validate(dict(rep,name=name.strip()))
            saved_portfolios.save_new(name,rep)
            st.success(f"Saved '{name.strip()}': see the Saved portfolios tab.")
        except (ValueError,TypeError,TimeoutError) as e: st.error(str(e))
