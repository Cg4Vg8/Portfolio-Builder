"""Independent, explicitly calculated Black-Litterman UI. No automatic fetches."""
from __future__ import annotations

import datetime as dt
import hashlib
import json

import numpy as np
import pandas as pd
import streamlit as st

import analyses
import black_litterman as bl
import cache_store as cs
import constraints as cn
import frontier as fr
import fx
import optimizer_tab as mk
import shares as sh
import ui
from bl_settings import (
    BAYESIAN,
    CAL,
    COVARIANCES,
    DEFAULT_VIEW_ERROR,
    INPUT_KEYS,
    METHODS,
    MIN_VIEW_ERROR,
    MODEL_OPTIONS,
    OBJECTIVES,
    REFS,
    VIEW_COLUMNS,
    VIEW_ERROR,
    VIEW_TYPES,
    VIEW_VALUE,
    absolute_relative_views,
    capitalization_currencies,
    objective_seed,
    validate_settings,
)
from bl_settings import DATES as _DATES
from indices import GLOBAL_BENCHMARK


def _inputs(ss) -> dict:
    out = {}
    for k in INPUT_KEYS:
        if k in ss:
            v = ss[k]
            if isinstance(v, dt.date):
                v = str(v)
            elif k == 'bl_limits_per':
                v = {t: list(x) for t, x in (v or {}).items()}
            out[k] = v
    return out


def _reset_editors(ss):
    """Use fresh editor identities: previous Streamlit cell edits must not
    replay on a different portfolio with the same tickers and prior."""
    ss['bl_form_revision'] = ss.get('bl_form_revision', 0) + 1
    for k in ('bl_seed_opinions','bl_seed_rows','bl_seed_custom','bl_seed_caps',
              'bl_pending_objective','bl_prior','bl_result','bl_saved_warning'):
        ss.pop(k,None)


def _apply_saved(ss, settings: dict, titles):
    """Restore only after validation; do not partially overwrite the current
    form on an invalid legacy/imported file."""
    validate_settings(settings, cs.is_valid_ticker)
    assets = settings['mk_assets']
    _reset_editors(ss)
    for k in INPUT_KEYS:
        ss.pop(k,None)
    ui.set_selection('bl_uni', [t for t in assets if t in titles])
    ss['bl_missing'] = [t for t in assets if t not in titles]
    ss['bl_source'] = 'Manual selection'
    for k, v in (settings.get('bl_inputs') or {}).items():
        if k not in INPUT_KEYS:
            continue
        if k in _DATES:
            v = dt.date.fromisoformat(v)
        elif k == 'bl_limits_per':
            v = {t: tuple(x) for t, x in v.items()}
        ss[k] = v
    # Early BL-1 exports did not contain every widget. Reuse explicitly saved
    # assumptions rather than retaining unrelated values from the previous form.
    # Without bl_model a saved analysis is BL-1 (validated as such): its method
    # follows its views, not today's default.
    if 'bl_method' not in ss and settings.get('bl_model') is None:
        ss['bl_method'] = METHODS[0] if 'opinions' in (settings.get('bl_views') or {}) else METHODS[1]
    for k, field in [('bl_method','bl_model'),('bl_ref','bl_reference'),
                     ('bl_cal','bl_calibration'),('bl_base','bl_base'),
                     ('bl_rf_sel','bl_rf_sel'),('bl_historical','bl_historical'),
                     ('bl_anchor','bl_anchor'),('bl_benchmark','bl_benchmark')]:
        if k not in ss and settings.get(field) is not None:
            ss[k] = settings[field]
    for k in _DATES:
        if k not in ss and k in settings:
            ss[k] = dt.date.fromisoformat(settings[k])
    # _rf_block normally reselects its default whenever base changes. The
    # saved risk-free choice (including a manual one) belongs to this base.
    if 'bl_base' in ss:
        ss['bl_rf_base'] = ss['bl_base']
    else:
        ss.pop('bl_rf_base',None)
    if ss.get('bl_cal') == CAL[1] and 'bl_lambda' not in ss and 'bl_lambda' in settings:
        ss['bl_lambda'] = settings['bl_lambda']
    elif 'bl_return' not in ss and settings.get('bl_assumption') is not None:
        ss['bl_return'] = settings['bl_assumption']*100
    ss['bl_limits_ver'] = ss.get('bl_limits_ver', 0) + 1
    w = settings.get('bl_reference_weights') or []
    if len(w) == len(assets):
        ss['bl_seed_custom'] = {t: float(x) * 100 for t, x in zip(assets, w)}
    caps = settings.get('bl_market_capitalizations') or []
    if caps:
        ss['bl_seed_caps'] = {c['Ticker']: c for c in caps}
    views = settings.get('bl_views') or {}
    if 'opinions' in views:
        ss['bl_seed_opinions'] = {assets[int(i)]: float(v) * 100 for i,v in views['opinions'].items()}
        ss.setdefault('bl_opinion_type','Target total returns' if views['mode']=='target' else 'Additive shocks')
        ss.setdefault('bl_gamma',round(views['confidence']*100))
    elif 'rows' in views:
        ss['bl_seed_rows'] = views['rows']
        ss.setdefault('bl_tau',views['tau'])
        ss.setdefault('bl_cov',views['covariance'])
    params = settings.get('bl_objective_parameters')
    if params:
        ss['bl_objective'] = params['objective']
        ss['bl_pending_objective'] = params
    elif ss.get('bl_objective') in OBJECTIVES[2:]:
        ss['bl_saved_warning'] = 'This older saved portfolio did not store its requested target. Select a target explicitly after recalculating.'
        ss['bl_pending_objective'] = {'objective':ss['bl_objective'],'value':None}


def _sig(*args):
    return hashlib.sha256(repr(args).encode()).hexdigest()


def _fetch_caps(titles):
    import yfinance as yf
    rows = []
    for t in titles:
        row = {'Ticker': t, 'Amount': None, 'Currency': '', 'Issuer': '', 'Source': 'Manual required'}
        if cs.is_private(t) or cs.asset_info(t).get('type') != 'Stock':
            rows.append(row); continue
        try:
            info = yf.Ticker(t).get_info()
            if info.get('quoteType') != 'EQUITY':
                raise ValueError('Not an equity')
            v = float(info['marketCap'])
            c = info.get('currency')
            # Yahoo market cap and minor-unit quotes can have different units.
            # Never guess in this case: require manual currency confirmation.
            if c in fx.MINOR_UNITS or not c or not np.isfinite(v) or v <= 0:
                raise ValueError('Missing or ambiguous capitalization currency/value')
            row.update(Amount=v, Currency=c, Issuer=str(info.get('longName') or info.get('shortName') or ''),
                       Source=CURRENT_SOURCE)
        except Exception as e:
            row['Source'] = f'Manual required: {e}'
        rows.append(row)
    return rows


CURRENT_SOURCE = 'Yahoo Finance (current; exact as-of unknown)'


def current_caps_allowed(end) -> bool:
    """Yahoo's current market caps (as-of date unknown) stand only for an end
    date of today: the same rule for the Fetch button and for the prior, also
    for a saved analysis reopened later. (The Close of a capitalization from
    the cache may be up to shares.PRICE_DAYS before the end date: weekends.)"""
    return end >= dt.date.today()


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
        [meta.get('shares', {}).get('checked'), meta.get('fund_assets'), cs.ticker_currency(ticker)],
        default=str), id(sh._doc()))
    if key not in _CAP_MEMO:
        info = cs.asset_info(ticker)
        cap, why = (None, 'not a stock, ETF or fund: enter its capitalization manually')
        if info.get('type') == 'Stock' or info.get('type') in sh.FUNDS:
            cap, why = sh.cap_at(ticker, end, cs.load_column(ticker, 'Close'),
                                 {**meta, 'info': {**(meta.get('info') or {}), 'type': info.get('type')}},
                                 cs.ticker_currency(ticker) or '', available=True)
        if cap is None:
            return None, why
        _CAP_MEMO[key] = {'Ticker': ticker, 'Amount': cap['value'], 'Currency': cap['currency'],
                          'Issuer': str(info.get('name') or ''), 'Source': cap['basis']}
    return dict(_CAP_MEMO[key]), None


def _fetch_missing(titles):
    """Yahoo records of the titles that have none, in parallel (a few seconds)."""
    from concurrent.futures import ThreadPoolExecutor

    def one(t):
        meta = cs._read_meta_ro(t)
        upd = sh.ensure(t, meta, force=True)
        if upd:
            meta.update(upd)
            cs._update_meta(t, {**upd, 'market_cap': sh.latest_cap(t, meta)})
    with ThreadPoolExecutor(max_workers=min(6, max(1, len(titles)))) as pool:
        list(pool.map(one, titles))


def _cache_caps(titles, end, base):
    """Capitalization rows from the cache (see _cap_from_cache); a manual row,
    with the reason in Source, where none can be computed."""
    rows = []
    for t in titles:
        row, why = _cap_from_cache(t, end)
        rows.append(row or {'Ticker': t, 'Amount': None, 'Currency': base, 'Issuer': '',
                            'Source': f'Manual ({why})'})
    return rows


def _reference_snapshot(stem):
    if not stem:
        return None
    data=analyses.load_allocation(stem)
    return {'weights':data.get('combined_weights') or data.get('weights') or {},
            'cash_share':data.get('cash_share',0)}


def _reference(titles, ref, hist, S, rf, caps, custom, saved_data, base, end):
    n = len(titles)
    if ref == REFS[0]:
        if not current_caps_allowed(end) and any(
                str(row.get('Source', '')).startswith(CURRENT_SOURCE) for row in caps):
            raise ValueError(f'Current Yahoo capitalizations stand only for an end date of today, '
                             f'not {end}: clear them to use the stored values at the end date, '
                             'or enter them manually.')
        amounts, issuers = [], []
        if [row.get('Ticker') for row in caps] != list(titles):
            raise ValueError('Capitalization rows must match the selected assets in order.')
        for row in caps:
            ticker = row['Ticker']
            try:
                value = float(row['Amount'])
            except (TypeError, ValueError):
                raise ValueError(f'{ticker}: enter a positive capitalization in the market cap table.') from None
            raw_currency = row['Currency']
            if not isinstance(raw_currency,str) or raw_currency.strip() in fx.MINOR_UNITS:
                raise ValueError('Enter capitalization in major currency units.')
            currencies = capitalization_currencies([row])
            if not currencies:
                raise ValueError('A valid capitalization currency is required.')
            currency = currencies[0]
            issuer = row['Issuer'].strip().casefold() if isinstance(row['Issuer'],str) else ''
            if not np.isfinite(value) or value <= 0 or not currency or not issuer:
                raise ValueError(f'{ticker}: enter a positive capitalization, a currency and an issuer.')
            issuers.append(issuer)
            if currency != base:
                rate, why = fx.resolve_rate(currency, base, fr.cache_rate, dates=pd.DatetimeIndex([pd.Timestamp(end)]))
                if rate is None:
                    raise ValueError(f'{ticker}: {why}')
                value *= float(rate.iloc[0])
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{row['Ticker']}: missing, stale or non-finite converted capitalization.")
            amounts.append(value)
        if len(set(issuers)) != len(issuers):
            raise ValueError('Duplicate issuer: use custom reference weights to avoid double counting.')
        return bl.normalize_weights(amounts)
    if ref in REFS[1:3]:
        p = fr.max_sharpe(hist, S, rf) if ref == REFS[1] else fr.min_variance(hist, S)
        if not p.ok or not p.certified:
            raise ValueError(p.message or 'Reference optimization not certified.')
        return bl.reference_weights(p.weights.reindex(titles), n)
    if ref == REFS[3]:
        return np.full(n, 1/n)
    if ref == REFS[4]:
        data = saved_data or {}
        w = data.get('combined_weights') or data.get('weights') or {}
        if data.get('cash_share', 0):
            raise ValueError('Saved reference must have no cash or borrowing.')
        if set(w) != set(titles):
            raise ValueError('Saved portfolio must have exactly the selected assets and no cash position. Use custom weights to adapt it.')
        return bl.reference_weights([w[t] for t in titles], n)
    return bl.reference_weights(np.asarray(custom, float)/100, n)


def _seed_rows_of(method):
    """The saved view rows written for `method` only: the two Bayesian editors
    have different columns, so rows of the other one are not carried over when
    the methodology changes."""
    mark = 'Asset' if method == BAYESIAN else 'Long group'
    return [r for r in (st.session_state.get('bl_seed_rows') or []) if isinstance(r, dict) and mark in r]


def _uncertainty_rows(titles):
    st.caption('Add an absolute return or a spread between two assets. Leave the table empty to use equilibrium returns.')
    seed = pd.DataFrame(_seed_rows_of(BAYESIAN), columns=VIEW_COLUMNS).astype({
        'Type': 'string', 'Asset': 'string', 'Versus': 'string', VIEW_VALUE: 'float64', VIEW_ERROR: 'float64',
    })
    editor = st.data_editor(
        seed, num_rows='dynamic', hide_index=True, width='stretch',
        key='bl_view_editor_'+_sig(titles, BAYESIAN, st.session_state.get('bl_form_revision', 0))[:12],
        column_config={
            'Type': st.column_config.SelectboxColumn(options=VIEW_TYPES, default='Absolute', required=True),
            'Asset': st.column_config.SelectboxColumn(options=titles, required=True),
            'Versus': st.column_config.SelectboxColumn(options=titles, help='Comparison asset for a relative view.'),
            VIEW_VALUE: st.column_config.NumberColumn(
                step=0.1, required=True, help='Example: 8 for an 8% annual return, or 2 for 2 percentage points of outperformance.',
            ),
            VIEW_ERROR: st.column_config.NumberColumn(
                min_value=MIN_VIEW_ERROR, default=DEFAULT_VIEW_ERROR, step=0.1, required=True,
                help='One standard error of your annual return or spread estimate. A smaller value gives the view more weight.',
            ),
        },
    )
    left, right = st.columns(2)
    tau = left.number_input(
        'Prior uncertainty (τ)', min_value=.000001, value=.05, step=.01, format='%.6f', key='bl_tau',
        help='Scales uncertainty about equilibrium returns. With view uncertainty fixed, a higher τ gives views more influence.',
    )
    cov = right.selectbox(
        'Covariance used for optimization', COVARIANCES, key='bl_cov',
        help='Historical uses the estimated return covariance. Posterior predictive also includes uncertainty about expected returns.',
    )
    rows = editor.astype(object).where(pd.notna(editor), None).to_dict('records')
    P, Q, errors = absolute_relative_views(titles, rows)
    return {'P': P, 'Q': Q, 'standard_errors': errors, 'tau': tau, 'covariance': cov, 'rows': rows}


def _rows(titles, method, prior, ref):
    if method == BAYESIAN:
        return _uncertainty_rows(titles)
    if method == METHODS[0]:
        mode = st.radio('Opinion type', ['Target total returns', 'Additive shocks'], key='bl_opinion_type')
        seed = st.session_state.get('bl_seed_opinions') or {}
        table = pd.DataFrame({'Ticker': titles, 'Market implied (%)': prior*100, 'Opinion (%) / pp': [seed.get(t) for t in titles]})
        table['Opinion (%) / pp'] = table['Opinion (%) / pp'].astype(float)
        ed = st.data_editor(table, hide_index=True, disabled=['Ticker','Market implied (%)'], key='bl_view_editor_'+_sig(titles, mode, prior.tolist(),st.session_state.get('bl_form_revision',0))[:12], width='stretch')
        gamma = st.slider('Overall confidence (%)', 0, 100, 50, key='bl_gamma')/100
        opinions = {i: float(v)/100 for i,v in enumerate(ed['Opinion (%) / pp']) if pd.notna(v)}
        spec = {'opinions': opinions, 'confidence': gamma, 'mode': 'target' if mode.startswith('Target') else 'shock'}
        return spec
    st.caption('Absolute: one ticker in Long group. Relative: one ticker on each side. Group relative: comma-separated tickers on each side. Values are total annual returns (%) or outperformance (percentage points).')
    empty = pd.DataFrame({'Type':pd.Series(dtype=str),'Long group':pd.Series(dtype=str),'Short group':pd.Series(dtype=str),'Value (%) / pp':pd.Series(dtype=float),'Confidence (%)':pd.Series(dtype=float),'Weighting':pd.Series(dtype=str)})
    seed_rows = _seed_rows_of(METHODS[1])
    if seed_rows:
        empty = pd.concat([empty, pd.DataFrame(seed_rows)], ignore_index=True)[list(empty.columns)]
    ed = st.data_editor(empty, num_rows='dynamic', hide_index=True, key='bl_view_editor_'+_sig(titles,st.session_state.get('bl_form_revision',0))[:12], width='stretch', column_config={
        'Type':st.column_config.SelectboxColumn(options=['Absolute','Relative','Group relative'], default='Absolute'),
        'Confidence (%)':st.column_config.NumberColumn(min_value=0,max_value=100,default=50),
        'Weighting':st.column_config.SelectboxColumn(options=['Equal','Reference'], default='Equal')})
    tau = st.number_input('Prior uncertainty (tau)', min_value=.000001, value=.05, format='%.6f', key='bl_tau')
    cov = st.radio('Covariance used for optimization', ['Historical','Posterior predictive'], key='bl_cov')
    P,Q,C=[],[],[]
    for _, row in ed.iterrows():
        def side(v):
            if pd.isna(v): return []
            xs = [x.strip().upper() for x in str(v).split(',') if x.strip()]
            if len(xs) != len(set(xs)) or any(x not in titles for x in xs):
                raise ValueError('Views must use unique tickers from the selected universe.')
            return [titles.index(x) for x in xs]
        a,b = side(row['Long group']),side(row['Short group'])
        typ = row['Type']; p = np.zeros(len(titles))
        if not a or typ not in ('Absolute','Relative','Group relative') or (typ=='Absolute' and (len(a)!=1 or b)) or (typ=='Relative' and (len(a)!=1 or len(b)!=1)) or (typ=='Group relative' and not b):
            raise ValueError('Complete every view with valid long and short groups.')
        for xs, sign in ((a,1),(b,-1)):
            if xs:
                weights=bl.normalize_weights(ref[xs]) if row['Weighting']=='Reference' else np.full(len(xs),1/len(xs))
                p[xs]+=sign*weights
        P.append(p.tolist()); Q.append(float(row['Value (%) / pp'])/100); C.append(float(row['Confidence (%)'])/100)
    rows = ed.astype(object).where(pd.notna(ed), None).to_dict('records')
    return {'P':P,'Q':Q,'confidence':C,'tau':tau,'covariance':cov,'rows':rows}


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
            st.warning(f"Saved target {pending['value']*100:.6g}% is outside this frontier's feasible interval [{lower:.6g}%, {upper:.6g}%].")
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
    st.subheader('Black-Litterman optimization')
    st.caption('Start with market-implied returns, add your views, and see how they change the portfolio.')
    titles=mk.cached_titles()
    if len(titles)<2:
        st.info('Download at least two investable assets in Catalog first.'); return
    saved_inputs=ss.pop('_bl_load_settings',None)
    if saved_inputs is not None:
        try:
            _apply_saved(ss,saved_inputs,titles)
            ss.pop('_bl_load_assets',None)
        except (ValueError,TypeError,ArithmeticError) as e:
            st.error('Saved Black-Litterman settings not loaded: '+str(e))
            return
    pending=ss.pop('_bl_load_assets',None)
    if pending is not None:
        _reset_editors(ss)
        ui.set_selection('bl_uni', [t for t in pending if t in titles]); ss['bl_missing']=[t for t in pending if t not in titles]
    st.markdown('### 1. Investment universe')
    source=st.radio('Asset selection',['Manual selection','Saved watchlist','Saved portfolio'],key='bl_source',horizontal=True)
    if source!='Manual selection':
        import watchlists
        opts=watchlists.names() if source=='Saved watchlist' else analyses.list_allocations()
        selected_source=st.selectbox('Source',opts,index=None,key='bl_source_id_'+source,format_func=(lambda x:analyses.summary(x)['name']) if source=='Saved portfolio' else str)
        if st.button('Use selected source',disabled=selected_source is None,key='btn_bl_source'):
            data=watchlists.load(selected_source) if source=='Saved watchlist' else analyses.load_allocation(selected_source)
            ss['_bl_load_assets']=data.get('tickers',data.get('assets',list(data.get('weights',{}))))
            st.rerun()
    missing=ss.get('bl_missing',[])
    if missing:
        st.warning('Missing from your investable cache: '+', '.join(missing))
        if st.button('Use available assets only',key='btn_bl_skip'):
            ss.pop('bl_missing',None); st.rerun()
    selected=ui.pick(mk._universe_table(titles),'bl_uni',filters=('Index','Country','Currency','Sector','Type','Coverage','Data'),height=240)
    today=dt.date.today(); c1,c2,c3=st.columns(3)
    start=c1.date_input('Start date',value=(pd.Timestamp(today)-pd.DateOffset(years=10)).date(),min_value=dt.date(1900,1,1),max_value=today,key='bl_start')
    end=c2.date_input('End date',value=today,min_value=dt.date(1900,1,1),max_value=today,key='bl_end')
    base=c3.selectbox('Analysis currency',fx.BASE_CURRENCIES,key='bl_base')
    adj_only=st.checkbox(mk.ADJ_ONLY_LABEL,value=True,key='bl_adj_only',help=mk.ADJ_ONLY_HELP)
    previous_rf=ss.get('bl_rf_sel') if ss.get('bl_rf_base')==base else None
    rf,rf_txt,rf_key,_=mk._rf_block(base,end,prefix='bl')
    if previous_rf and rf_key!=previous_rf:
        st.warning('The previous risk-free series is unavailable. Review the current selection before calculating.')
    st.markdown('### 2. Market equilibrium')
    with st.expander('Reference and model settings'):
        method = st.radio('Methodology', MODEL_OPTIONS, key='bl_method')
        ref = st.selectbox('Reference portfolio', REFS, key='bl_ref')
        cal = st.selectbox('Equilibrium calibration', CAL, index=CAL.index('Manual market risk aversion'), key='bl_cal')
        cov_in = mk.covariance_inputs('bl')
    if ref == REFS[0]:
        st.caption('Market weights use the end-date capitalizations in the selected universe. Fund size is used for ETFs and funds.')
    if len(selected)<2 or missing or start>=end or rf is None:
        st.info('Choose at least two eligible assets, resolve missing assets and choose a valid period and risk-free rate.'); return
    stat=fr.universe_status(selected,start,end,base,adj_only); bad=stat[stat['Status']=='Excluded']
    if not bad.empty:  # the same eligibility rules as Markowitz (frontier.universe_status)
        st.warning('Not eligible for this period and currency: '+'; '.join(f'{r.Ticker}: {r.Reason}' for r in bad.itertuples()))
        st.button(f'Remove ineligible assets from selection ({len(bad)})',key='btn_bl_remove_ineligible',on_click=ui.set_selection,args=('bl_uni',stat.loc[stat['Status']=='Eligible','Ticker'].tolist()))
        return
    caps=[]; custom=[]; saved=None
    if ref==REFS[0]:
        key=_sig(selected,str(end))[:12]
        if st.button('Fetch missing market capitalizations',key='btn_bl_caps',
                     help='Asks Yahoo, in parallel, only for the titles without a value below '
                          '(shares outstanding of a stock, fund size of an ETF or fund). Catalog '
                          'instruments ship with theirs. For a title Yahoo has none for, and only '
                          'for an end date of today, its current capitalization is used.'):
            with st.spinner('Fetching the missing market capitalizations...'):
                ss.pop('bl_seed_caps',None)
                missing=[r['Ticker'] for r in _cache_caps(selected,end,base) if r['Amount'] is None
                         and not cs.is_private(r['Ticker'])]
                _fetch_missing(missing)
                rows=_cache_caps(selected,end,base)
                still=[i for i,r in enumerate(rows) if r['Amount'] is None]
                if still and current_caps_allowed(end):
                    current=_fetch_caps([selected[i] for i in still])
                    for i,r in zip(still,current):
                        if r['Amount'] is not None: rows[i]=r
                ss['bl_cap_'+key]=rows
                ss['bl_cap_time_'+key]=dt.datetime.now(dt.UTC).isoformat()
                ss['bl_cap_revision_'+key]=ss.get('bl_cap_revision_'+key,0)+1
        defaults=_cache_caps(selected,end,base)
        loaded=ss.get('bl_seed_caps') or {}
        seed=([loaded.get(t,row) for t,row in zip(selected,defaults)] if loaded
              else ss.get('bl_cap_'+key,defaults))
        n_manual=sum(1 for r in seed if r.get('Amount') is None)
        st.caption(f'Capitalization at the end date ({end}), from the cache: stocks, shares outstanding '
                   'of the last report on or before it (restated on the split basis of the prices) × '
                   'Close of that date; ETFs and funds, the last fund size retrieved on or before it, '
                   'moved with the price in the fund currency (flows ignored). Only data known at the '
                   'end date. Converted at the exchange rate of the end date. Catalog instruments ship with their data (updated weekly); others '
                   'get it with their first download or update. Confirm issuer identity; one issuer '
                   'listed twice is double counted.'
                   + (f' {n_manual} row(s) without a value: press Fetch missing market capitalizations '
                      'or enter them.' if n_manual else '')
                   + (' Last fetch: '+ss['bl_cap_time_'+key] if 'bl_cap_time_'+key in ss else ''))
        df=pd.DataFrame(seed); df['Amount']=pd.to_numeric(df['Amount'],errors='coerce')
        caps=st.data_editor(df,hide_index=True,disabled=['Ticker','Source'],key='bl_ref_editor_'+_sig(key,ss.get('bl_cap_revision_'+key,0),ss.get('bl_form_revision',0),_sig(seed))[:16],width='stretch').to_dict('records')
    elif ref==REFS[5]:
        sc=ss.get('bl_seed_custom') or {}
        df=pd.DataFrame({'Ticker':selected,'Weight (%)':[sc.get(t,100/len(selected)) for t in selected]})
        custom=st.data_editor(df,hide_index=True,disabled=['Ticker'],key='bl_ref_editor_'+_sig(selected,ss.get('bl_form_revision',0))[:12],width='stretch')['Weight (%)'].tolist()
        st.caption(f'Total: {sum(custom):.6g}% — enter weights totaling 100%.')
    elif ref==REFS[4]:
        saved_options=analyses.list_allocations()
        if ss.get('bl_saved_ref') is not None and ss['bl_saved_ref'] not in saved_options:
            ss['bl_saved_ref']=None
            ss['bl_saved_warning']='The original reference portfolio is missing. Choose another one or use the saved reference weights in Custom weights.'
        saved=st.selectbox('Reference saved portfolio',saved_options,index=None,format_func=lambda x:analyses.summary(x)['name'],key='bl_saved_ref')
    if ss.get('bl_saved_warning'):
        st.warning(ss['bl_saved_warning'])
    historical=False; anchor=None; benchmark=None
    if cal==CAL[1]:
        value=st.number_input(
            'Market risk aversion (δ)', min_value=.000001, value=2.5, step=.1, key='bl_lambda',
            help='Scales the equilibrium excess returns implied by the reference weights.',
        )
    else:
        if cal==CAL[2]:
            benchmark=st.text_input('External benchmark ticker (IUSQ.DE = accumulating MSCI ACWI ETF)',value=GLOBAL_BENCHMARK,key='bl_benchmark').strip().upper()
            if st.button('Fetch benchmark history',key='btn_bl_benchmark'):
                try:
                    if not cs.is_valid_ticker(benchmark) or cs.is_private(benchmark): raise ValueError('Use a valid public benchmark ticker.')
                    with cs.own_job():
                        df,src=cs.get_data(benchmark,extras=True,start=pd.Timestamp(start),end=pd.Timestamp(end) if end<today else None,add=True)
                    if df is None or df.empty: raise ValueError('Benchmark unavailable.')
                    st.success(f'{benchmark}: {src}')
                except Exception as e: st.error(str(e))
        if cal==CAL[3]:
            anchor=st.selectbox('Anchor asset',selected,key='bl_anchor')
        historical=st.checkbox('Use historical return estimate',key='bl_historical')
        value=None
        if not historical:
            val=st.number_input('Expected annual arithmetic return (%)',value=None,key='bl_return')
            value=None if val is None else val/100
    cov_est,cov_freq=cov_in['bl_cov_estimator'],cov_in['bl_cov_frequency']
    if benchmark is not None and (not cs.is_valid_ticker(benchmark) or cs.is_private(benchmark)):
        st.warning('Enter a valid benchmark ticker.'); return
    for row in caps:
        currencies=capitalization_currencies([row])
        if currencies: row['Currency']=currencies[0]
    dependencies=selected+([benchmark] if benchmark else [])
    currencies=[cs.ticker_currency(t) for t in dependencies]+capitalization_currencies(caps)
    deps=mk.data_inputs(dependencies,currencies,base,rf_key)
    fp=cs.fingerprint(deps)
    # A saved reference can be edited in another session without changing its ID.
    try:
        saved_data=_reference_snapshot(saved)
    except (OSError,ValueError) as e:
        st.warning('Reference portfolio unavailable: '+str(e)); return
    sig=_sig(selected,start,end,base,adj_only,rf.rate,rf_key,method,ref,caps,custom,saved,saved_data,cal,value,historical,anchor,benchmark,fp,cov_est,cov_freq)
    if st.button('Calculate market-implied returns',key='btn_bl_prior',type='primary'):
        ss.pop('bl_prior',None); ss.pop('bl_result',None)
        if cal!=CAL[1] and not historical and value is None:
            st.warning('Enter the expected annual arithmetic return, or tick "Use historical return estimate".'); return
        try:
            panel=fr.build_panel(selected,start,end,base,adj_only); est=fr.estimate_panel(panel,cov_freq,cov_est); hist,S=est.mu,est.sigma
            w=_reference(selected,ref,hist,S,rf.rate,caps,custom,saved_data,base,end)
            if cal==CAL[2]:
                if not benchmark or cs.is_private(benchmark): raise ValueError('Choose a public benchmark.')
                bp=fr.build_panel([benchmark],start,end,base,adj_only); be=fr.estimate_panel(bp,est.frequency); bh,bs=be.mu,be.sigma   # same return frequency as Σ
                d=bl.calibrate(S,w,rf.rate,'external',float(bh.iloc[0]) if historical else value,benchmark_variance=float(bs.iloc[0,0]))
            elif cal==CAL[3]:
                d=bl.calibrate(S,w,rf.rate,'anchor',float(hist[anchor]) if historical else value,anchor=selected.index(anchor))
            elif cal==CAL[1]: d=bl.calibrate(S,w,rf.rate,'manual',value)
            else: d=bl.calibrate(S,w,rf.rate,'reference',float(w@hist) if historical else value)
            prior=bl.prior(S,w,d,rf.rate)
            if cs.fingerprint(deps)!=fp or (saved and _reference_snapshot(saved)!=saved_data):
                raise ValueError('Reference data changed during calculation. Calculate the prior again.')
            ss['bl_prior']={'sig':sig,'panel':panel,'hist':hist,'S':S,'w':w,'d':d,'prior':prior,'deps':deps,'fp':fp,'estimates':est}
        except (ValueError,TypeError,fr.FrontierError,ArithmeticError,OSError) as e: st.error(str(e))
    r=ss.get('bl_prior')
    if r is None or r['sig']!=sig:
        if r is not None: st.warning('Prior is outdated. Calculate again.')
        return
    panel,hist,S,w,prior=r['panel'],r['hist'],r['S'],r['w'],r['prior']
    st.caption(f'Sample: {panel.prices.index[0].date()} to {panel.prices.index[-1].date()} · {panel.T} returns · δ {r["d"]:.6g}')
    for note in panel.notes: st.warning(note)
    if r.get('estimates') is not None:
        e=r['estimates']
        st.caption(f"Σ: {mk.COV_LABELS.get(e.method,e.method)}, {e.observations} {e.frequency.lower()} returns · {e.reason}"
                   +(f" · shrinkage intensity {e.intensity:.2%}" if e.intensity is not None else ''))
        for note in e.notes: st.warning(note)
    ui.show_df(pd.DataFrame({'Ticker':selected,'Reference weight':w,'Historical return':hist.to_numpy(),'Market-implied return':prior}),hide_index=True,column_config={c:ui.pct_col() for c in ['Reference weight','Historical return','Market-implied return']})
    st.markdown('### 3. Investor views')
    try: spec=_rows(selected,method,prior,w)
    except (ValueError,TypeError) as e: st.warning(str(e)); return
    st.markdown('### 4. Portfolio optimization')
    with st.expander('Portfolio constraints and comparison', expanded=bool(ss.get('bl_cons_on'))):
        lim=mk._limits_block(selected,prefix='bl')
        compare=st.checkbox('Compare with historical Markowitz',key='bl_compare')
    result_sig=_sig(sig,spec,lim,compare)
    if st.button('Calculate Black-Litterman portfolio',type='primary',key='btn_bl_calc',disabled=bool(lim and cn.feasibility(lim,selected))):
        ss.pop('bl_result',None)
        try:
            if method==METHODS[0]:
                result=bl.textbook(S,prior,spec['opinions'],spec['confidence'],mode=spec['mode']); post=result.adjusted; cov=S
            else:
                errors = spec.get('standard_errors')
                omega = np.diag(np.square(errors)) if errors is not None else None
                result = bl.bayesian(S, prior, spec['P'], spec['Q'], spec.get('confidence'),
                                     spec['tau'], rf=rf.rate, omega=omega)
                post = result.adjusted
                cov = (pd.DataFrame(result.predictive_covariance, index=selected, columns=selected)
                       if spec['covariance'] == 'Posterior predictive' else S)
            front=fr.compute_frontier(pd.Series(post,index=selected),cov,rf=rf.rate,limits=lim)
            comparison=fr.compute_frontier(hist,S,rf=rf.rate,limits=lim) if compare else None
            prior_front=fr.compute_frontier(pd.Series(prior,index=selected),S,rf=rf.rate,limits=lim) if compare else None
            ss['bl_result']={'sig':result_sig,'front':front,'comparison':comparison,'prior_front':prior_front,'result':result}
        except (ValueError,TypeError,fr.FrontierError,ArithmeticError,OSError) as e: st.error(str(e))
    out=ss.get('bl_result')
    if out is None or out['sig']!=result_sig:
        if out is not None: st.warning('Results are outdated. Calculate again.')
        return
    front=out['front']; names={t:mk.label(t) for t in selected}
    available=OBJECTIVES[:4]+([OBJECTIVES[4]] if fr.cml_bounds(front) is not None and fr.cml_bounds(front)[0]>0 else [])
    if ss.get('bl_objective') not in available and ss.get('bl_objective') is not None:
        st.warning('The previous objective is not available on this frontier. Choose another objective.')
        ss['bl_objective']=None
    obj=st.selectbox('Portfolio objective',available,key='bl_objective',index=0)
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
    ui.metric_row([('Expected return',f'{p.ret:.2%}'),('Volatility',f'{p.vol:.2%}'),('Sharpe',f'{sr:.3f}' if np.isfinite(sr) else 'Undefined')])
    optimized = p.weights.reindex(selected).fillna(0).to_numpy()
    reference_label = 'Market weight' if ref == REFS[0] else 'Reference weight'
    allocation = pd.DataFrame({'Ticker': selected, reference_label: w,
                               'Optimized weight': optimized, 'Weight change': optimized - w})
    ui.show_df(allocation, hide_index=True, column_config={
        column: ui.pct_col() for column in allocation.columns if column != 'Ticker'
    })
    with st.expander("Expected returns and view diagnostics"):
        ret=pd.DataFrame({'Ticker':selected,'Historical':hist.to_numpy(),'Prior':prior,'Adjusted':front.mu.to_numpy(),'Difference vs prior':front.mu.to_numpy()-prior})
        if method==METHODS[0]: ret['Fully opinion adjusted']=out['result'].full
        ui.show_df(ret,hide_index=True,column_config={c:ui.pct_col() for c in ret.columns if c!='Ticker'})
        if method != METHODS[0] and len(out['result'].P):
            result = out['result']
            view_returns = pd.DataFrame({
                'View': range(1, len(result.P) + 1),
                'Equilibrium': result.P @ prior,
                'View target': result.Q + rf.rate * result.P.sum(axis=1),
                'Posterior': result.P @ front.mu.to_numpy(),
                'View uncertainty': np.sqrt(np.diag(result.omega)),
            })
            ui.show_df(view_returns, hide_index=True, column_config={
                column: ui.pct_col() for column in view_returns.columns if column != 'View'
            })
            with st.expander('Model matrices'):
                st.write('View exposures (P)')
                ui.show_df(pd.DataFrame(result.P, columns=selected))
                st.write('View targets in excess-return units (Q)')
                ui.show_df(pd.DataFrame({'Q': result.Q}))
                st.write('View error covariance (Ω)')
                ui.show_df(pd.DataFrame(result.omega))
        st.download_button('Export expected returns CSV',ret.to_csv(index=False),'bl_returns.csv',key='dl_bl_returns')
    with st.expander("Efficient frontier"):
        st.altair_chart(mk.frontier_chart(front,0,names),width='stretch',theme=None)
        if out['comparison'] is not None:
            st.caption('Historical Markowitz: same constraints, different expected returns. Not a forecast comparison.')
            import altair as alt
            rows=[]
            for model,f in [('Historical Markowitz',out['comparison']),('Reference prior',out['prior_front']),('Black-Litterman',front)]:
                segment=0
                for point in f.points:
                    if point.ok: rows.append({'Model':model,'Risk':point.vol,'Return':point.ret,'Target':point.target,'Segment':segment})
                    else: segment+=1
            st.altair_chart(alt.Chart(pd.DataFrame(rows)).mark_line().encode(x=alt.X('Risk:Q',axis=alt.Axis(format='.0%')),y=alt.Y('Return:Q',axis=alt.Axis(format='.0%')),color='Model:N',detail='Segment:N',order='Target:Q'),width='stretch')
    cap=st.number_input(f'Capital ({base})',min_value=1.,value=10000.,key='bl_capital')
    table,alloc,note=mk.weights_table(p,names,cap,fr.end_prices(selected,panel.prices.index[-1],base),base=base)
    ui.show_df(table,hide_index=True,column_config=mk.table_config(table))
    if note: st.caption(note)
    mk._var_block({'panel':panel,'frontier':front},p,cap,prefix='bl')
    name=st.text_input('Save portfolio as',key='bl_save_name')
    if st.button('Save Black-Litterman portfolio',disabled=not name.strip(),key='btn_bl_save'):
        import workspace
        # Hold the user lock across the collision check and save.
        if len(name.strip())>120: st.error('Use a name of at most 120 characters.'); return
        rep={'kind':'black_litterman','optimization_model':'Black-Litterman','calc_version':'bl-2' if method == BAYESIAN else 'bl-1','objective':obj,'weights':{t:float(v) for t,v in p.weights.items()},'cash_share':float(getattr(p,'cash',0.0)),'expected_return':float(p.ret),'volatility':float(p.vol),'sharpe':float(sr) if np.isfinite(sr) else None,'risk_free_rate':rf.rate,'risk_free':rf_txt,'base_currency':base,'effective_period':[str(panel.prices.index[0].date()),str(panel.prices.index[-1].date())],'assets':selected,'data_fingerprint':fr.fingerprint(panel.R),'table':table.astype(object).where(pd.notna(table),None).to_dict('records'),'settings':{'mk_assets':selected,'bl_model':method,'bl_reference':ref,'bl_reference_weights':w.tolist(),'bl_market_capitalizations':caps,'bl_calibration':cal,'bl_lambda':r['d'],'bl_assumption':value,'bl_historical':historical,'bl_anchor':anchor,'bl_benchmark':benchmark,'bl_views':spec,'bl_start':str(start),'bl_end':str(end),'bl_base':base,'bl_rf_sel':rf_key,'bl_rf_rate':rf.rate,'bl_limits':lim.to_dict() if lim else None,'bl_prior':prior.tolist(),'bl_historical_covariance':S.to_numpy().tolist(),'bl_posterior':front.mu.tolist(),'bl_covariance':front.sigma.to_numpy().tolist(),'bl_inputs':_inputs(ss),'bl_objective_parameters':{'objective':obj,'value':requested}}}
        # JSON must not contain NaN; missing capitalization editor values are not accepted in cap mode.
        try:
            json.dumps(rep,allow_nan=False)
            with workspace.user_lock():
                if any(analyses.summary(i)['name'].casefold()==name.strip().casefold() for i in analyses.list_allocations()):
                    raise ValueError('Choose a new name (existing portfolio preserved).')
                analyses.validate(dict(rep,name=name.strip()))
                analyses.save_allocation(name.strip(),rep)
            st.success('Saved.')
        except (ValueError,TypeError,TimeoutError) as e: st.error(str(e))
