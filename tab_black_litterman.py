"""Independent, explicitly calculated Black-Litterman UI. No automatic fetches."""
from __future__ import annotations
import datetime as dt
import hashlib
import json
import numpy as np
import pandas as pd
import streamlit as st
import black_litterman as bl
import frontier as fr
import optimizer_tab as mk
import ui
import constraints as cn
import analyses
import cache_store as cs
import fx

METHODS = ['Textbook — Benninga–Mofkadi', 'Bayesian — individual confidence']
REFS = ['Market capitalization weighted', 'Maximum Sharpe Ratio', 'Global Minimum Variance', 'Equal weighted', 'Saved portfolio', 'Custom weights']
CAL = ['Expected reference portfolio return', 'Manual market risk aversion', 'External market benchmark', 'Anchor asset expected return']


# widget values saved with a portfolio and put back when it is reopened
INPUT_KEYS = ('bl_start', 'bl_end', 'bl_base', 'bl_rf_sel', 'bl_rf', 'bl_method', 'bl_ref',
              'bl_cal', 'bl_lambda', 'bl_benchmark', 'bl_anchor', 'bl_historical', 'bl_return',
              'bl_opinion_type', 'bl_gamma', 'bl_tau', 'bl_cov', 'bl_cons_on', 'bl_short',
              'bl_lo', 'bl_lo_s', 'bl_hi', 'bl_gross', 'bl_borrow', 'bl_limits_per',
              'bl_objective', 'bl_capital', 'bl_saved_ref')
_DATES = ('bl_start', 'bl_end')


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


def _apply_saved(ss, settings: dict, titles):
    """Put the inputs of a saved Black-Litterman portfolio back in the form:
    universe, every widget value, reference weights / capitalizations and the
    views (seeded into their editors)."""
    assets = [t for t in settings.get('mk_assets', []) if isinstance(t, str)]
    ui.set_selection('bl_uni', [t for t in assets if t in titles])
    ss['bl_missing'] = [t for t in assets if t not in titles]
    ss['bl_source'] = 'Manual selection'
    for k, v in (settings.get('bl_inputs') or {}).items():
        if k not in INPUT_KEYS:
            continue
        if k in _DATES:
            try:
                v = pd.Timestamp(v).date()
            except (TypeError, ValueError):
                continue
        elif k == 'bl_limits_per':
            v = {t: tuple(x) for t, x in (v or {}).items()}
        ss[k] = v
    ss['bl_limits_ver'] = ss.get('bl_limits_ver', 0) + 1
    w = settings.get('bl_reference_weights') or []
    if len(w) == len(assets):
        ss['bl_seed_custom'] = {t: float(x) * 100 for t, x in zip(assets, w)}
    caps = settings.get('bl_market_capitalizations') or []
    if caps and [c.get('Ticker') for c in caps] == assets:
        ss['bl_cap_' + _sig(assets)[:12]] = caps
    views = settings.get('bl_views') or {}
    if 'opinions' in views:
        ss['bl_seed_opinions'] = {assets[int(i)]: float(v) * 100
                                  for i, v in views['opinions'].items() if int(i) < len(assets)}
    if views.get('rows'):
        ss['bl_seed_rows'] = views['rows']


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
                       Source='Yahoo Finance (current; exact as-of unknown)')
        except Exception as e:
            row['Source'] = f'Manual required: {e}'
        rows.append(row)
    return rows


def _reference(titles, ref, hist, S, rf, caps, custom, saved, base, end):
    n = len(titles)
    if ref == REFS[0]:
        if end < dt.date.today():
            raise ValueError('Current capitalizations cannot be used at a historical valuation date. Choose manual reference weights.')
        amounts, issuers = [], []
        for row in caps:
            value = float(row['Amount'])
            currency = str(row['Currency']).strip()
            issuer = str(row['Issuer']).strip().casefold()
            if not np.isfinite(value) or value <= 0 or not currency or not issuer:
                raise ValueError('Positive capitalization, currency and issuer required for every asset.')
            issuers.append(issuer)
            if currency != base:
                if currency in fx.MINOR_UNITS:
                    raise ValueError('Enter capitalization in major currency units.')
                rate, why = fx.resolve_rate(currency, base, fr.cache_rate)
                if rate is None:
                    raise ValueError(str(why))
                value *= float(fx.as_of(rate, pd.DatetimeIndex([pd.Timestamp(end)])).iloc[0])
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
        data = analyses.load_allocation(saved) if saved else {}
        w = data.get('combined_weights') or data.get('weights') or {}
        if data.get('cash_share', 0):
            raise ValueError('Saved reference must have no cash or borrowing.')
        if set(w) != set(titles):
            raise ValueError('Saved portfolio must have exactly the selected assets and no cash position. Use custom weights to adapt it.')
        return bl.reference_weights([w[t] for t in titles], n)
    return bl.reference_weights(np.asarray(custom, float)/100, n)


def _rows(titles, method, prior, ref):
    if method == METHODS[0]:
        mode = st.radio('Opinion type', ['Target total returns', 'Additive shocks'], key='bl_opinion_type')
        seed = st.session_state.get('bl_seed_opinions') or {}
        table = pd.DataFrame({'Ticker': titles, 'Market implied (%)': prior*100, 'Opinion (%) / pp': [seed.get(t) for t in titles]})
        table['Opinion (%) / pp'] = table['Opinion (%) / pp'].astype(float)
        ed = st.data_editor(table, hide_index=True, disabled=['Ticker','Market implied (%)'], key='bl_view_editor_'+_sig(titles, mode, prior.tolist())[:12], width='stretch')
        gamma = st.slider('Overall confidence (%)', 0, 100, 50, key='bl_gamma')/100
        opinions = {i: float(v)/100 for i,v in enumerate(ed['Opinion (%) / pp']) if pd.notna(v)}
        spec = {'opinions': opinions, 'confidence': gamma, 'mode': 'target' if mode.startswith('Target') else 'shock'}
        return spec
    st.caption('Absolute: one ticker in Long group. Relative: one ticker on each side. Group relative: comma-separated tickers on each side. Values are total annual returns (%) or outperformance (percentage points).')
    empty = pd.DataFrame({'Type':pd.Series(dtype=str),'Long group':pd.Series(dtype=str),'Short group':pd.Series(dtype=str),'Value (%) / pp':pd.Series(dtype=float),'Confidence (%)':pd.Series(dtype=float),'Weighting':pd.Series(dtype=str)})
    seed_rows = st.session_state.get('bl_seed_rows')
    if seed_rows:
        empty = pd.concat([empty, pd.DataFrame(seed_rows)], ignore_index=True)[list(empty.columns)]
    ed = st.data_editor(empty, num_rows='dynamic', hide_index=True, key='bl_view_editor_'+_sig(titles)[:12], width='stretch', column_config={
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


def render():
    ss=st.session_state
    st.subheader('Black-Litterman optimization')
    st.caption('Market or hypothetical reference equilibrium, investor views and a shared mean-variance optimizer. All expected returns use annual arithmetic units.')
    titles=mk.cached_titles()
    if len(titles)<2:
        st.info('Download at least two investable assets in Catalog first.'); return
    saved_inputs=ss.pop('_bl_load_settings',None)
    if saved_inputs is not None:
        _apply_saved(ss,saved_inputs,titles)
    pending=ss.pop('_bl_load_assets',None)
    if pending is not None:
        for k in ('bl_seed_opinions','bl_seed_rows','bl_seed_custom'): ss.pop(k,None)
        ui.set_selection('bl_uni', [t for t in pending if t in titles]); ss['bl_missing']=[t for t in pending if t not in titles]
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
    start=c1.date_input('Start date',value=(pd.Timestamp(today)-pd.DateOffset(years=10)).date(),max_value=today,key='bl_start')
    end=c2.date_input('End date',value=today,max_value=today,key='bl_end')
    base=c3.selectbox('Analysis currency',fx.BASE_CURRENCIES,key='bl_base')
    rf,rf_txt,rf_key,_=mk._rf_block(base,end,prefix='bl')
    method=st.radio('Methodology',METHODS,key='bl_method')
    ref=st.selectbox('Reference portfolio',REFS,key='bl_ref')
    st.caption('A reference portfolio is assumed efficient for reverse optimization; it is not necessarily the actual market. Historical Max Sharpe can reproduce unstable historical means. GMV is a hypothetical risk-based reference.')
    if len(selected)<2 or missing or start>=end or rf is None:
        st.info('Choose at least two eligible assets, resolve missing assets and choose a valid period and risk-free rate.'); return
    caps=[]; custom=[]; saved=None
    if ref==REFS[0]:
        key=_sig(selected)[:12]
        if st.button('Fetch / refresh market capitalizations',key='btn_bl_caps'):
            with st.spinner('Fetching current market capitalizations...'):
                ss['bl_cap_'+key]=_fetch_caps(selected)
                ss['bl_cap_time_'+key]=dt.datetime.now(dt.timezone.utc).isoformat()
                ss['bl_cap_revision_'+key]=ss.get('bl_cap_revision_'+key,0)+1
        seed=ss.get('bl_cap_'+key,[{'Ticker':t,'Amount':None,'Currency':base,'Issuer':'','Source':'Manual'} for t in selected])
        st.caption('Current data only. Confirm issuer identity and capitalization currency in major units; enter missing values manually. Retrieved: '+ss.get('bl_cap_time_'+key,'not fetched'))
        df=pd.DataFrame(seed); df['Amount']=pd.to_numeric(df['Amount'],errors='coerce')
        caps=st.data_editor(df,hide_index=True,disabled=['Ticker','Source'],key='bl_ref_editor_'+key+str(ss.get('bl_cap_revision_'+key,0)),width='stretch').to_dict('records')
    elif ref==REFS[5]:
        sc=ss.get('bl_seed_custom') or {}
        df=pd.DataFrame({'Ticker':selected,'Weight (%)':[sc.get(t,100/len(selected)) for t in selected]})
        custom=st.data_editor(df,hide_index=True,disabled=['Ticker'],key='bl_ref_editor_'+_sig(selected)[:12],width='stretch')['Weight (%)'].tolist()
        st.caption(f'Total: {sum(custom):.6g}% — enter weights totaling 100%.')
    elif ref==REFS[4]:
        saved=st.selectbox('Reference saved portfolio',analyses.list_allocations(),index=None,format_func=lambda x:analyses.summary(x)['name'],key='bl_saved_ref')
    cal=st.selectbox('Equilibrium calibration',CAL,key='bl_cal')
    historical=False; anchor=None; benchmark=None
    if cal==CAL[1]:
        value=st.number_input('Market risk aversion (lambda)',min_value=.000001,value=2.5,key='bl_lambda')
    else:
        if cal==CAL[2]:
            benchmark=st.text_input('External benchmark ticker (ACWI = iShares ETF proxy, not the index)',value='ACWI',key='bl_benchmark').strip().upper()
            if st.button('Fetch benchmark history',key='btn_bl_benchmark'):
                try:
                    if not cs.is_valid_ticker(benchmark) or cs.is_private(benchmark): raise ValueError('Use a valid public benchmark ticker.')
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
    if benchmark is not None and (not cs.is_valid_ticker(benchmark) or cs.is_private(benchmark)):
        st.warning('Enter a valid benchmark ticker.'); return
    deps=mk.data_inputs(selected+[benchmark] if benchmark else selected,[cs.ticker_currency(t) for t in selected+([benchmark] if benchmark else [])],base,rf_key)
    sig=_sig(selected,start,end,base,rf.rate,rf_key,method,ref,caps,custom,saved,cal,value,historical,anchor,benchmark,cs.fingerprint(deps))
    if st.button('Calculate market-implied returns',key='btn_bl_prior',type='primary'):
        ss.pop('bl_prior',None); ss.pop('bl_result',None)
        try:
            panel=fr.build_panel(selected,start,end,base); hist,S=fr.estimate(panel.R)
            w=_reference(selected,ref,hist,S,rf.rate,caps,custom,saved,base,end)
            if cal==CAL[2]:
                if not benchmark or cs.is_private(benchmark): raise ValueError('Choose a public benchmark.')
                bp=fr.build_panel([benchmark],start,end,base); bh,bs=fr.estimate(bp.R)
                d=bl.calibrate(S,w,rf.rate,'external',float(bh.iloc[0]) if historical else value,benchmark_variance=float(bs.iloc[0,0]))
            elif cal==CAL[3]:
                d=bl.calibrate(S,w,rf.rate,'anchor',float(hist[anchor]) if historical else value,anchor=selected.index(anchor))
            elif cal==CAL[1]: d=bl.calibrate(S,w,rf.rate,'manual',value)
            else: d=bl.calibrate(S,w,rf.rate,'reference',float(w@hist) if historical else value)
            prior=bl.prior(S,w,d,rf.rate)
            ss['bl_prior']={'sig':sig,'panel':panel,'hist':hist,'S':S,'w':w,'d':d,'prior':prior,'deps':deps,'fp':cs.fingerprint(deps)}
        except (ValueError,TypeError,fr.FrontierError,ArithmeticError) as e: st.error(str(e))
    r=ss.get('bl_prior')
    if r is None or r['sig']!=sig:
        if r is not None: st.warning('Prior is outdated. Calculate again.')
        return
    panel,hist,S,w,prior=r['panel'],r['hist'],r['S'],r['w'],r['prior']
    st.caption(f'Sample: {panel.prices.index[0].date()} to {panel.prices.index[-1].date()} · {panel.T} returns · lambda {r["d"]:.6g}')
    for note in panel.notes: st.warning(note)
    ui.show_df(pd.DataFrame({'Ticker':selected,'Reference weight':w,'Historical return':hist.to_numpy(),'Market-implied return':prior}),hide_index=True,column_config={c:ui.pct_col() for c in ['Reference weight','Historical return','Market-implied return']})
    st.subheader('Investor views')
    try: spec=_rows(selected,method,prior,w)
    except (ValueError,TypeError) as e: st.warning(str(e)); return
    lim=mk._limits_block(selected,prefix='bl')
    compare=st.checkbox('Compare with historical Markowitz',key='bl_compare')
    result_sig=_sig(sig,spec,lim,compare)
    if st.button('Calculate Black-Litterman portfolio',type='primary',key='btn_bl_calc',disabled=bool(lim and cn.feasibility(lim,selected))):
        ss.pop('bl_result',None)
        try:
            if method==METHODS[0]:
                result=bl.textbook(S,prior,spec['opinions'],spec['confidence'],mode=spec['mode']); post=result.adjusted; cov=S
            else:
                result=bl.bayesian(S,prior,spec['P'],spec['Q'],spec['confidence'],spec['tau'],rf=rf.rate); post=result.adjusted
                cov=pd.DataFrame(result.predictive_covariance,index=selected,columns=selected) if spec['covariance']=='Posterior predictive' else S
            front=fr.compute_frontier(pd.Series(post,index=selected),cov,rf=rf.rate,limits=lim)
            comparison=fr.compute_frontier(hist,S,rf=rf.rate,limits=lim) if compare else None
            prior_front=fr.compute_frontier(pd.Series(prior,index=selected),S,rf=rf.rate,limits=lim) if compare else None
            ss['bl_result']={'sig':result_sig,'front':front,'comparison':comparison,'prior_front':prior_front,'result':result}
        except (ValueError,TypeError,fr.FrontierError,ArithmeticError) as e: st.error(str(e))
    out=ss.get('bl_result')
    if out is None or out['sig']!=result_sig:
        if out is not None: st.warning('Results are outdated. Calculate again.')
        return
    front=out['front']; names={t:mk.label(t) for t in selected}
    ret=pd.DataFrame({'Ticker':selected,'Historical':hist.to_numpy(),'Prior':prior,'Adjusted':front.mu.to_numpy(),'Difference vs prior':front.mu.to_numpy()-prior})
    if method==METHODS[0]: ret['Fully opinion adjusted']=out['result'].full
    ui.show_df(ret,hide_index=True,column_config={c:ui.pct_col() for c in ret.columns if c!='Ticker'})
    if method==METHODS[1]:
        with st.expander('Advanced model details'):
            st.write('P (ticker order: '+', '.join(selected)+')'); ui.show_df(pd.DataFrame(out['result'].P,columns=selected))
            st.write('Q (excess returns)'); ui.show_df(pd.DataFrame({'Q':out['result'].Q}))
            st.write('Omega'); ui.show_df(pd.DataFrame(out['result'].omega))
            st.caption(f'Numerical rank: {out["result"].rank}')
    st.download_button('Export expected returns CSV',ret.to_csv(index=False),'bl_returns.csv',key='dl_bl_returns')
    st.subheader('Efficient frontier')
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
    obj=st.selectbox('Portfolio objective',['Maximum Sharpe Ratio','Global Minimum Variance','Target expected return','Target volatility']+(['Capital Market Line'] if fr.cml_bounds(front) is not None and fr.cml_bounds(front)[0]>0 else []),key='bl_objective')
    if obj=='Maximum Sharpe Ratio': p=front.tangency
    elif obj=='Global Minimum Variance': p=front.gmv
    elif obj=='Target expected return':
        a,b=front.ok_points[0].ret*100,front.ok_points[-1].ret*100
        target=st.number_input('Target return (%)',min_value=float(a),max_value=float(b),value=float(a),key='bl_target_'+result_sig[:8]) if b>a+1e-10 else a; p=fr.frontier_point(front,target/100)
    elif obj=='Target volatility':
        a,b=front.ok_points[0].vol*100,front.ok_points[-1].vol*100
        target=st.number_input('Target volatility (%)',min_value=float(a),max_value=float(b),value=float(a),key='bl_vol_'+result_sig[:8]) if b>a+1e-10 else a; p=fr.frontier_point_for_vol(front,target/100)
    else:
        a=st.number_input('Risky allocation (%)',min_value=0.,max_value=float(fr.cml_bounds(front)[0]*100),value=100.,key='bl_alpha_'+result_sig[:8]); p=fr.cml_point(front,a/100)
    if p is None or not getattr(p,'ok',True): st.warning(front.tangency_note or 'No feasible selected portfolio.'); return
    if hasattr(p,'certified') and not p.certified:
        st.warning('Solver did not certify optimality: '+(p.message or 'see solver diagnostics')); return
    sr=p.sharpe(rf.rate)
    ui.metric_row([('Expected return',f'{p.ret:.2%}'),('Volatility',f'{p.vol:.2%}'),('Sharpe',f'{sr:.3f}' if np.isfinite(sr) else 'Undefined')])
    ui.show_df(pd.DataFrame({'Ticker':selected,'Reference':w,'Optimized':p.weights.reindex(selected).fillna(0).to_numpy()}),hide_index=True,column_config={'Reference':ui.pct_col(),'Optimized':ui.pct_col()})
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
        rep={'kind':'black_litterman','optimization_model':'Black-Litterman','calc_version':'bl-1','objective':obj,'weights':{t:float(v) for t,v in p.weights.items()},'cash_share':float(getattr(p,'cash',0.0)),'expected_return':float(p.ret),'volatility':float(p.vol),'sharpe':float(sr) if np.isfinite(sr) else None,'risk_free_rate':rf.rate,'risk_free':rf_txt,'base_currency':base,'effective_period':[str(panel.prices.index[0].date()),str(panel.prices.index[-1].date())],'assets':selected,'data_fingerprint':fr.fingerprint(panel.R),'table':table.astype(object).where(pd.notna(table),None).to_dict('records'),'settings':{'mk_assets':selected,'bl_model':method,'bl_reference':ref,'bl_reference_weights':w.tolist(),'bl_market_capitalizations':caps,'bl_calibration':cal,'bl_lambda':r['d'],'bl_assumption':value,'bl_historical':historical,'bl_anchor':anchor,'bl_benchmark':benchmark,'bl_views':spec,'bl_start':str(start),'bl_end':str(end),'bl_base':base,'bl_rf_sel':rf_key,'bl_rf_rate':rf.rate,'bl_limits':lim.to_dict() if lim else None,'bl_prior':prior.tolist(),'bl_historical_covariance':S.to_numpy().tolist(),'bl_posterior':front.mu.tolist(),'bl_covariance':front.sigma.to_numpy().tolist(),'bl_inputs':_inputs(ss)}}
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
