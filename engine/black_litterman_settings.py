"""Validation of saved Black-Litterman forms, without Streamlit or network.

Legacy BL files may omit fields that were not saved by the first release.
Present fields must still be safe and internally consistent. No normalization,
coercion or silent correction of an imported assumption is performed here.
"""
from __future__ import annotations

import datetime as dt
import math
import re

import numpy as np

from engine import black_litterman as bl
from engine import fx
from engine.capm_settings import COV_ESTIMATORS, COV_FREQUENCIES, LEGACY_COV

METHODS = ['Textbook — Benninga–Mofkadi', 'Bayesian — individual confidence']
BAYESIAN = 'Bayesian — view uncertainty'
MODEL_OPTIONS = (BAYESIAN, *METHODS)
VIEW_TYPES = ('Absolute', 'Relative')
VIEW_VALUE = 'Return (%) / spread (pp)'
VIEW_ERROR = 'Uncertainty (pp)'
VIEW_COLUMNS = ('Type', 'Asset', 'Versus', VIEW_VALUE, VIEW_ERROR)
DEFAULT_VIEW_ERROR = 3.0
MIN_VIEW_ERROR = 0.000001
REFS = ['Market capitalization weighted', 'Maximum Sharpe Ratio', 'Global Minimum Variance',
        'Equal weighted', 'Saved portfolio', 'Custom weights']
CAL = ['Expected reference portfolio return', 'Manual market risk aversion',
       'External market benchmark', 'Anchor asset expected return']
OBJECTIVES = ['Maximum Sharpe Ratio', 'Global Minimum Variance', 'Target expected return',
              'Target volatility', 'Capital Market Line']
OPINION_TYPES = ['Target total returns', 'Additive shocks']
COVARIANCES = ['Historical', 'Posterior predictive']
INPUT_KEYS = ('bl_start', 'bl_end', 'bl_base', 'bl_rf_sel', 'bl_rf', 'bl_method', 'bl_ref',
              'bl_cal', 'bl_lambda', 'bl_benchmark', 'bl_anchor', 'bl_historical', 'bl_return',
              'bl_opinion_type', 'bl_gamma', 'bl_tau', 'bl_cov', 'bl_cons_on', 'bl_short',
              'bl_lo', 'bl_lo_s', 'bl_hi', 'bl_gross', 'bl_borrow', 'bl_limits_per',
              'bl_objective', 'bl_capital', 'bl_saved_ref', 'bl_compare', 'bl_adj_only',
              'bl_cov_estimator', 'bl_cov_frequency')
DATES = ('bl_start', 'bl_end')
PARAMETER_OBJECTIVES = OBJECTIVES[2:]


def _require(ok, field):
    if not ok:
        raise ValueError(f'Black-Litterman: invalid {field}.')


def _number(v, lo=-math.inf, hi=math.inf):
    # math.isfinite on a huge JSON integer can itself raise OverflowError.
    try:
        return (isinstance(v, (int, float)) and not isinstance(v, bool)
                and math.isfinite(v) and lo <= v <= hi)
    except (OverflowError, TypeError):
        return False


def _vector(v, n, field):
    _require(isinstance(v, list) and len(v) == n and all(_number(x) for x in v), field)


def _matrix(v, rows, cols, field):
    _require(isinstance(v, list) and len(v) == rows, field)
    for r in v:
        _vector(r, cols, field)


def _date(v, field):
    try:
        d = dt.date.fromisoformat(v) if isinstance(v, str) else None
    except ValueError:
        d = None
    _require(d is not None and dt.date(1900, 1, 1) <= d <= dt.date.today(), field)
    return d


def _choice(v, options, field):
    _require(isinstance(v, str) and v in options, field)


def absolute_relative_views(assets, rows):
    """Compile annual arithmetic views and positive standard errors from the editor.

    Absolute targets are total returns. Relative targets are signed spreads.
    We keep both on the same percent input scale until compiling Q.
    """
    _require(isinstance(rows, list) and len(rows) <= 2000, 'views')
    positions = {t: i for i, t in enumerate(assets)}
    P, Q, errors = [], [], []
    row_numbers = dict.fromkeys(VIEW_TYPES, 0)
    for i, row in enumerate(rows, start=1):
        field = f'view {i}'
        _require(isinstance(row, dict), field)
        kind, asset, versus = (row.get(k) for k in ('Type', 'Asset', 'Versus'))
        _choice(kind, VIEW_TYPES, f'{field} type')
        row_numbers[kind] += 1
        field = f'{kind} view {row_numbers[kind]}'
        _require(isinstance(asset, str) and asset in positions, f'{field}: choose an asset')
        weights = [0.0] * len(assets)
        weights[positions[asset]] = 1.0
        if kind == 'Relative':
            _require(isinstance(versus, str) and versus in positions and versus != asset,
                     f'{field}: choose a different comparison asset')
            weights[positions[versus]] = -1.0
        else:
            _require(versus in (None, ''), f'{field}: clear the comparison asset')
        value, error = row.get(VIEW_VALUE), row.get(VIEW_ERROR)
        _require(_number(value), f'{field}: enter a numeric return or spread')
        _require(_number(error, MIN_VIEW_ERROR), f'{field}: enter a positive uncertainty')
        P.append(weights)
        Q.append(value / 100)
        errors.append(error / 100)
    return P, Q, errors


def _validate_uncertainty_views(views, assets):
    P, Q, errors = absolute_relative_views(assets, views.get('rows'))
    _matrix(views.get('P'), len(P), len(assets), 'picking matrix')
    _vector(views.get('Q'), len(Q), 'view returns')
    _vector(views.get('standard_errors'), len(errors), 'view standard errors')
    _require(views['P'] == P and views['Q'] == Q and views['standard_errors'] == errors,
             'inconsistent view rows')
    _require(_number(views.get('tau'), .000001), 'tau')
    _choice(views.get('covariance'), COVARIANCES, 'covariance method')


def validate_settings(s, is_ticker):
    """Reject malformed saved inputs before a JSON import or before UI loading."""
    _require(isinstance(s, dict), 'settings')
    assets = s.get('mk_assets')
    _require(isinstance(assets, list) and 2 <= len(assets) <= 2000
             and all(isinstance(t, str) and is_ticker(t) for t in assets)
             and len(set(assets)) == len(assets), 'selected assets')
    n = len(assets)
    choices = {'bl_model': MODEL_OPTIONS, 'bl_reference': REFS, 'bl_calibration': CAL,
               'bl_base': fx.BASE_CURRENCIES, 'bl_covariance_estimator': COV_ESTIMATORS}
    for k, options in choices.items():
        if k in s:
            _choice(s[k], options, k)
    for k in ('bl_start', 'bl_end'):
        if k in s:
            _date(s[k], k)
    if all(k in s for k in DATES):
        _require(_date(s['bl_start'], 'start') < _date(s['bl_end'], 'end'), 'date range')
    for k in ('bl_lambda', 'bl_rf_rate', 'bl_assumption'):
        if k in s and not (k == 'bl_assumption' and s[k] is None):
            _require(_number(s[k]) and (k != 'bl_lambda' or s[k] > 0), k)
    for k in ('bl_historical',):
        if k in s:
            _require(isinstance(s[k], bool), k)
    for k in ('bl_anchor', 'bl_benchmark', 'bl_rf_sel'):
        if s.get(k) is not None:
            _require(isinstance(s[k], str) and (is_ticker(s[k]) or (k=='bl_rf_sel' and s[k]=='custom')), k)
    if s.get('bl_anchor') is not None:
        _require(s['bl_anchor'] in assets, 'anchor asset')
    if 'bl_reference_weights' in s:
        w = s['bl_reference_weights']
        _vector(w, n, 'reference weights')
        bl.reference_weights(w, n)
    for k in ('bl_prior', 'bl_posterior'):
        if k in s:
            _vector(s[k], n, k)
    for k in ('bl_historical_covariance', 'bl_covariance'):
        if k in s:
            _matrix(s[k], n, n, k)
            # Dimensions/finite/symmetric/PSD: this is a persisted financial input.
            try:
                with np.errstate(over='ignore',invalid='ignore'):
                    _require(np.isfinite(bl._psd(s[k], n)).all(),k)
            except (np.linalg.LinAlgError, ArithmeticError) as e:
                raise ValueError(f'Black-Litterman: invalid {k}.') from e
    caps = s.get('bl_market_capitalizations', [])
    _require(isinstance(caps, list) and len(caps) in (0, n), 'capitalizations')
    for i, row in enumerate(caps):
        _require(isinstance(row, dict) and row.get('Ticker') == assets[i], 'capitalization ticker/order')
        _require(_number(row.get('Amount'), 0) and row['Amount'] > 0, 'capitalization amount')
        _require(bool(capitalization_currencies([row])), 'capitalization currency')
        _require(isinstance(row.get('Issuer'), str) and bool(row['Issuer'].strip()), 'capitalization issuer')
        _require(isinstance(row.get('Source'), str), 'capitalization source')
    if caps:
        _require(len({r['Issuer'].strip().casefold() for r in caps}) == n, 'duplicate issuers')
    lim = s.get('bl_limits')
    if lim is not None:
        _require(isinstance(lim, dict), 'constraints')
        for k in ('lo', 'hi'):
            _vector(lim.get(k), n, 'constraint ' + k)
        _require(all(-1 <= a <= 2 and -1 <= b <= 2 and a <= b for a,b in zip(lim['lo'],lim['hi'])), 'constraint bounds')
        _require(sum(lim['lo']) <= 1+1e-8 and sum(lim['hi']) >= 1-1e-8, 'constraint feasibility')
        _require(lim.get('gross') is None or _number(lim['gross'], 1, 5), 'gross exposure')
        _require(_number(lim.get('borrow_cost',0),0,.5), 'borrowing cost')
    views = s.get('bl_views')
    if views is not None:
        _require(isinstance(views, dict), 'views')
        if 'opinions' in views:
            _require(s.get('bl_model', METHODS[0]) == METHODS[0], 'view methodology')
            opinions = views['opinions']
            _require(isinstance(opinions, dict) and len(opinions) <= n, 'opinions')
            for i, v in opinions.items():
                # Saved JSON has string keys; in-memory validation before save has ints.
                _require((type(i) is int or (isinstance(i,str) and re.fullmatch(r'0|[1-9][0-9]{0,3}',i)))
                         and 0 <= int(i) < n and _number(v), 'opinion index/value')
            _require(len({int(i) for i in opinions}) == len(opinions), 'duplicate opinions')
            _require(_number(views.get('confidence'), 0, 1), 'global confidence')
            _choice(views.get('mode'), ['target','shock'], 'opinion mode')
        elif s.get('bl_model') == BAYESIAN:
            _validate_uncertainty_views(views, assets)
        else:
            _require(s.get('bl_model', METHODS[1]) == METHODS[1], 'view methodology')
            P = views.get('P')
            _require(isinstance(P,list) and len(P) <= 2000, 'picking matrix')
            k = len(P)
            _matrix(P,k,n,'picking matrix')
            _vector(views.get('Q'),k,'view returns')
            _vector(views.get('confidence'),k,'view confidence')
            _require(all(0 <= c <= 1 for c in views['confidence']), 'view confidence')
            _require(_number(views.get('tau'), .000001), 'tau')
            _choice(views.get('covariance'),COVARIANCES,'covariance method')
            rows = views.get('rows', [])
            _require(isinstance(rows,list) and len(rows) == k, 'view editor rows')
            for j,row in enumerate(rows):
                _require(isinstance(row,dict), 'view row')
                _choice(row.get('Type'), ['Absolute','Relative','Group relative'], 'view type')
                sides = []
                for name in ('Long group','Short group'):
                    v = row.get(name)
                    _require(v is None or isinstance(v,str), name)
                    tickers = [x.strip().upper() for x in (v or '').split(',') if x.strip()]
                    _require(len(set(tickers)) == len(tickers) and all(t in assets for t in tickers),name)
                    sides.append(tickers)
                a,b = sides
                typ = row['Type']
                _require(bool(a) and ((typ=='Absolute' and len(a)==1 and not b)
                         or (typ=='Relative' and len(a)==len(b)==1)
                         or (typ=='Group relative' and bool(b))), 'view groups')
                _require(_number(row.get('Value (%) / pp')) and _number(row.get('Confidence (%)'),0,100), 'view row value/confidence')
                # The editor historically treats blank weighting as Equal.
                _require(row.get('Weighting') in (None,'','Equal','Reference'), 'view weighting')
                p = np.zeros(n)
                for side,sign in ((a,1),(b,-1)):
                    if not side:
                        continue
                    ix = [assets.index(t) for t in side]
                    if row.get('Weighting')=='Reference':
                        _require('bl_reference_weights' in s,'view reference weights')
                        weights = bl.normalize_weights([s['bl_reference_weights'][i] for i in ix])
                    else:
                        weights = np.full(len(ix),1/len(ix))
                    p[ix] += sign*weights
                _require(np.allclose(p,P[j],rtol=0,atol=1e-10)
                         and math.isclose(views['Q'][j],row['Value (%) / pp']/100,rel_tol=1e-10,abs_tol=1e-12)
                         and math.isclose(views['confidence'][j],row['Confidence (%)']/100,rel_tol=0,abs_tol=1e-12), 'inconsistent view row')
                _require(np.any(p) or views['confidence'][j]==0,'zero-exposure view')
    inputs = s.get('bl_inputs', {})
    _require(isinstance(inputs, dict), 'form inputs')
    if inputs.get('bl_cov_estimator') in LEGACY_COV:       # Ledoit–Wolf targets no longer offered
        inputs['bl_cov_estimator'] = LEGACY_COV[inputs['bl_cov_estimator']]
    options = {'bl_base': fx.BASE_CURRENCIES, 'bl_method': MODEL_OPTIONS, 'bl_ref': REFS,
               'bl_cal': CAL, 'bl_opinion_type': OPINION_TYPES, 'bl_cov': COVARIANCES,
               'bl_objective': OBJECTIVES, 'bl_cov_estimator': COV_ESTIMATORS,
               'bl_cov_frequency': COV_FREQUENCIES}
    ranges = {'bl_rf':(-99,1000), 'bl_lambda':(.000001,math.inf), 'bl_return':(-math.inf,math.inf),
              'bl_gamma':(0,100), 'bl_tau':(.000001,math.inf), 'bl_lo':(0,100),
              'bl_lo_s':(-100,100),'bl_hi':(-100,200),'bl_gross':(100,500),
              'bl_borrow':(0,50),'bl_capital':(1,math.inf)}
    for k,v in inputs.items():
        if k not in INPUT_KEYS:
            continue  # never applied; allow extension metadata from future files
        if k in DATES:
            _date(v,k)
        elif k in options:
            _choice(v,options[k],k)
        elif k in ranges:
            _require((k=='bl_return' and v is None) or _number(v,*ranges[k]), k)
            if k=='bl_gamma':
                _require(type(v) is int,k)
        elif k in ('bl_historical','bl_cons_on','bl_short','bl_compare'):
            _require(type(v) is bool,k)
        elif k in ('bl_rf_sel','bl_anchor'):
            _require(v is None or (isinstance(v,str) and (is_ticker(v) or (k=='bl_rf_sel' and v=='custom'))), k)
            # Inactive anchor widget may retain a previous asset; active calibration is checked above.
        elif k=='bl_benchmark':
            _require(isinstance(v,str) and len(v)<=1000,k)  # raw free-text widget, may be inactive
        elif k=='bl_saved_ref':
            _require(v is None or (isinstance(v,str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}',v) and v.casefold()!='index'),k)
        elif k=='bl_limits_per':
            _require(isinstance(v,dict) and len(v)<=2000,k)
            for t, pair in v.items():
                _require(isinstance(t,str) and is_ticker(t) and isinstance(pair,(list,tuple)) and len(pair)==2
                         and all(x is None or _number(x,-100,200) for x in pair),k)
                _require(None in pair or pair[0]<=pair[1],k)
    if all(k in inputs for k in DATES):
        _require(_date(inputs['bl_start'],'start') < _date(inputs['bl_end'],'end'),'form date range')
    for k, field in [('bl_method','bl_model'),('bl_ref','bl_reference'),('bl_cal','bl_calibration'),('bl_start','bl_start'),('bl_end','bl_end'),('bl_base','bl_base')]:
        if k in inputs and field in s:
            _require(inputs[k]==s[field], 'inconsistent '+k)
    if views is not None:
        if 'opinions' in views:
            if 'bl_gamma' in inputs:
                _require(math.isclose(inputs['bl_gamma']/100,views['confidence'],abs_tol=1e-12),'inconsistent confidence')
            if 'bl_opinion_type' in inputs:
                _require(inputs['bl_opinion_type']==('Target total returns' if views['mode']=='target' else 'Additive shocks'),'inconsistent opinion type')
        else:
            if 'bl_tau' in inputs:
                _require(inputs['bl_tau']==views['tau'],'inconsistent tau')
            if 'bl_cov' in inputs:
                _require(inputs['bl_cov']==views['covariance'],'inconsistent covariance method')
    params = s.get('bl_objective_parameters')
    if params is not None:
        _require(isinstance(params,dict), 'objective parameters')
        _choice(params.get('objective'),OBJECTIVES,'objective')
        if 'bl_objective' in inputs:
            _require(params['objective']==inputs['bl_objective'],'inconsistent objective')
        value = params.get('value')
        if params['objective'] in PARAMETER_OBJECTIVES:
            _require(_number(value) and (params['objective']==OBJECTIVES[2] or value>=0),'objective value')
        else:
            _require(value is None,'unexpected objective value')
    return s


def capitalization_currencies(rows):
    """Currencies of actual capitalization inputs, not stock quote currencies.
    Invalid editor cells are ignored for fingerprints, then rejected on calculation.
    """
    return [v.strip().upper() for r in rows if isinstance(r,dict)
            for v in [r.get('Currency')] if isinstance(v,str) and v.strip() not in fx.MINOR_UNITS
            and v.strip().upper() not in fx.MINOR_UNITS
            and re.fullmatch(r'[A-Za-z]{3}',v.strip())]


def objective_seed(params, objective, lower, upper):
    """Return a percent widget seed and whether a saved value is outside the
    feasible interval. Never silently clamp a saved requested target.
    """
    if not params or params.get('objective') != objective:
        return None, False
    value = params.get('value')
    if not _number(value):
        return None, False
    percent = value*100
    if not math.isfinite(percent) or percent < lower-1e-9 or percent > upper+1e-9:
        return None, True
    return min(max(percent,lower),upper), False
