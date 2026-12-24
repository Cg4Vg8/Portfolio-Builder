"""CAPM mathematical and persistence regressions. Offline synthetic prices only."""
import json

import numpy as np
import pandas as pd
import pytest

from data import cache_store as cs
from data import catalog, indices
from engine import capm
from engine import capm_settings as cfg
from engine import frontier as fr


def prices():
    rng=np.random.default_rng(42)
    idx=pd.bdate_range('2019-01-01',periods=1305)
    m=rng.normal(.0003,.012,len(idx)-1)
    return pd.DataFrame({'M':100*np.r_[1,np.cumprod(1+m)],
                         'A':100*np.r_[1,np.cumprod(1+.0002+1.5*m)],
                         'B':100*np.r_[1,np.cumprod(1+.0001-.6*m)]},index=idx)


def test_known_beta_and_premium():
    p=prices()
    r=capm.pair_estimate(p,'A','M','Daily',.03,.06)
    assert r['beta']==pytest.approx(1.5,abs=1e-12)
    assert r['expected_return']==pytest.approx(.12)
    r=capm.pair_estimate(p,'B','M','Daily',.03,.06)
    assert r['beta']==pytest.approx(-.6,abs=1e-12)
    assert r['expected_return']==pytest.approx(-.006)


@pytest.mark.parametrize('frequency',['Daily','Weekly','Monthly'])
def test_beta_of_benchmark_itself(frequency):
    r=capm.pair_estimate(prices(),'M','M',frequency,.03,.06)
    assert r['beta']==pytest.approx(1.0)
    assert r['expected_return']==pytest.approx(.09)


@pytest.mark.parametrize('frequency',['Daily','Weekly','Monthly'])
def test_beta_from_joint_price_endpoints(frequency):
    p=prices(); p.loc[p.index[::4],'A']=np.nan
    joint=p[['A','M']].dropna()
    if frequency!='Daily':
        period = joint.index.to_period('W-FRI' if frequency == 'Weekly' else 'M')
        joint = joint[period.end_time.normalize() <= joint.index[-1]].groupby(
            period[period.end_time.normalize() <= joint.index[-1]]).tail(1)
    r=joint.pct_change(fill_method=None).dropna()
    actual=capm.pair_estimate(p,'A','M',frequency,.03,.06)
    assert actual['beta']==pytest.approx(r.A.cov(r.M)/r.M.var())
    assert actual['observations']==len(r)


def test_skips_missing_calendar_bucket():
    p=prices(); p=p[p.index.to_period('M')!=pd.Period('2021-06')]
    r=capm._returns_with_starts(p,'Monthly')[0]
    assert pd.Period('2021-07') not in set(r.index.to_period('M'))


@pytest.mark.parametrize('case',['flat','insufficient','negative','duplicate','infinite'])
def test_invalid_pairs(case):
    p=prices()
    if case=='flat': p['M']=100.
    if case=='insufficient': p=p.iloc[:10]
    if case=='negative': p.iloc[5,0]=-1
    if case=='duplicate': p=pd.concat([p,p.iloc[-1:]])
    if case=='infinite': p.iloc[5,0]=np.inf
    with pytest.raises(ValueError): capm.pair_estimate(p,'A','M','Daily',.03,.06)


def test_benchmark_mapping():
    assert capm.benchmark_map(['AAPL','ENI.MI'],'Global',cfg.GLOBAL,cfg.LOCAL)=={'AAPL':'ACWI','ENI.MI':'ACWI'}
    assert capm.benchmark_map(['AAPL','SAP.DE','ENI.MI','VOD.L'],'Local',cfg.GLOBAL,cfg.LOCAL)==dict(zip(['AAPL','SAP.DE','ENI.MI','VOD.L'],['OEF','EXS1.DE','MIBA.MI','CUKX.L']))
    with pytest.raises(ValueError,match='explicitly'): capm.benchmark_map(['CUSTOM'],'Local',cfg.GLOBAL,cfg.LOCAL)
    assert capm.benchmark_map(['CUSTOM'],'Local',cfg.GLOBAL,cfg.LOCAL,{'CUSTOM':'M'})=={'CUSTOM':'M'}


def settings(method='CAPM',alpha=50.,premium_mode='Manual'):
    return {**cfg.DEFAULTS,'mk_capm_frequency':'Daily','mk_estimator':method,'mk_capm_alpha':alpha,
            'mk_capm_premium_mode':premium_mode,'mk_capm_mapping':{'A':'M','B':'M'},
            'mk_capm_premiums':{'M':6.}}


@pytest.mark.parametrize('alpha',[0.,50.,100.])
def test_hybrid_endpoints_and_historical_covariance(monkeypatch,alpha):
    p=prices(); monkeypatch.setattr(fr,'load_adjusted',lambda ts:(p[ts],{t:'USD' for t in ts},{}))
    hist,S=fr.estimate(p[['A','B']].pct_change().dropna()); S0=S.copy()
    mu,rows,ccys=capm.estimate_cached(['A','B'],p.index[-1],'USD',.03,hist,settings('Hybrid',alpha))
    assert mu.tolist()==pytest.approx((1-alpha/100)*hist+alpha/100*pd.Series({'A':.12,'B':-.006}))
    assert S.equals(S0) and set(ccys)=={'USD'}
    f=fr.compute_frontier(mu,S,rf=.03)
    assert f.sigma.equals(S)


def test_historical_premium_is_common_even_with_different_matched_samples(monkeypatch):
    p=prices(); p.loc[p.index[:500],'B']=np.nan
    monkeypatch.setattr(fr,'load_adjusted',lambda ts:(p[ts],{t:'USD' for t in ts},{}))
    hist=pd.Series({'A':.12,'B':.02})
    _,rows,_=capm.estimate_cached(['A','B'],p.index[-1],'USD',.03,hist,settings(premium_mode='Historical'))
    expected=p.loc[p.index[-1]-pd.DateOffset(years=5):,'M'].pct_change().dropna().mean()*252-.03
    assert rows['A']['premium']==pytest.approx(expected)
    assert rows['B']['premium']==pytest.approx(expected)
    assert rows['A']['observations']>rows['B']['observations']


def test_fx_conversion_precedes_estimation_and_future_prices_ignored(monkeypatch):
    p=prices(); end=p.index[-6]; rate=pd.Series(np.linspace(.8,1.1,len(p)),index=p.index)
    monkeypatch.setattr(fr,'load_adjusted',lambda ts:(p[ts],{'A':'EUR','B':'EUR','M':'USD'},{}))
    monkeypatch.setattr(fr,'cache_rate',{'USDEUR=X':rate}.get)
    hist=pd.Series({'A':.12,'B':.02})
    mu,rows,_=capm.estimate_cached(['A','B'],end,'EUR',.03,hist,settings())
    manual=p.loc[end-pd.DateOffset(years=5):end].copy(); manual['M']*=rate
    assert rows['A']['beta']==pytest.approx(capm.pair_estimate(manual,'A','M','Daily',.03,.06)['beta'])
    assert rows['A']['end']==str(end.date())
    assert np.isfinite(mu).all()


def test_missing_benchmark_and_fx_not_silently_substituted(monkeypatch):
    p=prices(); hist=pd.Series({'A':.12,'B':.02})
    monkeypatch.setattr(fr,'load_adjusted',lambda ts:(p[['A','B']],{}, {'M':'missing'}))
    with pytest.raises(fr.DataError,match='CAPM history'): capm.estimate_cached(['A','B'],p.index[-1],'EUR',.03,hist,settings())
    monkeypatch.setattr(fr,'load_adjusted',lambda ts:(p[ts],{t:'USD' for t in ts},{}))
    monkeypatch.setattr(fr,'cache_rate',lambda t:None)
    with pytest.raises(fr.DataError,match='FX conversion'): capm.estimate_cached(['A','B'],p.index[-1],'EUR',.03,hist,settings())


@pytest.mark.parametrize('key,value',[('mk_estimator','Other'),('mk_capm_frequency',[]),('mk_capm_years',True),('mk_capm_alpha',101),('mk_capm_premiums',{'M':float('nan')}),('mk_capm_mapping',{'A':'../bad'}),('mk_capm_compare','yes')])
def test_invalid_saved_settings(key,value):
    s=settings(); s[key]=value
    with pytest.raises(ValueError): cfg.validate_settings(s,cs.is_valid_ticker)


def test_saved_and_backup_settings_roundtrip():
    from data import backup, saved_portfolios
    s={**settings('Hybrid'), 'mk_assets':['A','B']}
    pf={'name':'CAPM test','kind':'frontier','weights':{'A':.5,'B':.5},'settings':s}
    assert saved_portfolios.parse_import(json.dumps(pf).encode())[0]['settings']==s
    cfg.validate_settings(backup._settings(s),cs.is_valid_ticker)
    assert backup._settings(s)['mk_capm_mapping']==s['mk_capm_mapping']
    # apply_pending restores dynamic premium widgets before render; avoid UI-only asset selection
    state={backup.PENDING:{k:v for k,v in s.items() if k!='mk_assets'}}
    backup.apply_pending(state)
    assert state['mk_estimator']=='Hybrid' and state['mk_capm_erp_M']==6.
    assert state['mk_capm_override_A']=='M'


def test_catalog_count_and_global_core_configuration():
    from data import market_update
    assert len(indices.FTSE100)==len(set(indices.FTSE100))==100
    assert len(indices.catalog_tickers())==294
    assert set(catalog.load().Ticker)==set(indices.catalog_tickers())
    assert len(indices.core_tickers())==13 and cs.is_core('ACWI')
    assert 'ACWI' in market_update.tickers_to_update(personal=False)
    for old in ('IUSQ.DE', 'SXR8.DE', 'SXRW.DE', 'IMIB.MI', 'ISF.L'):   # earlier benchmarks
        assert not cs.is_core(old) and old not in set(catalog.load().Ticker)
        assert old not in market_update.tickers_to_update(personal=False)
    assert set(cfg.LOCAL.values()) <= set(market_update.tickers_to_update(personal=False))
    assert '^FTSE' not in indices.core_tickers()


def test_weekly_source_cannot_supply_daily_historical_erp(monkeypatch):
    p = prices().iloc[::5]
    monkeypatch.setattr(fr, 'load_adjusted', lambda ts: (p[ts], {t: 'USD' for t in ts}, {}))
    with pytest.raises(fr.DataError, match='Invalid benchmark history'):
        capm.estimate_cached(['A', 'B'], p.index[-1], 'USD', .03, pd.Series({'A': 0., 'B': 0.}),
                             settings(premium_mode='Historical'))


def test_saved_default_benchmarks_of_earlier_versions_load_as_local_currency_listings():
    s = {'mk_capm_global': 'IUSQ.DE', 'mk_capm_local_0': 'SXR8.DE',      # positional, legacy
         cfg.local_key('ftse100'): 'SXRW.DE', cfg.local_key('dax40'): 'EXS1.DE'}
    cfg.validate_settings(s, lambda t: True)
    assert s['mk_capm_global'] == 'ACWI'
    assert s[cfg.local_key('sp100')] == 'OEF' and s[cfg.local_key('ftse100')] == 'CUKX.L'
    assert s[cfg.local_key('dax40')] == 'EXS1.DE'
    s = {'mk_capm_global': 'IUSQ.DE', 'mk_capm_premiums': {'IUSQ.DE': 4.0},
         'mk_capm_mapping': {'AAPL': 'IUSQ.DE'}}
    cfg.validate_settings(s, lambda t: True)
    assert s['mk_capm_premiums'] == {'ACWI': 4.0} and s['mk_capm_mapping'] == {'AAPL': 'ACWI'}
    typed = {'mk_capm_global': 'VWCE.DE'}                     # a user's own choice stays
    cfg.validate_settings(typed, lambda t: True)
    assert typed['mk_capm_global'] == 'VWCE.DE'
