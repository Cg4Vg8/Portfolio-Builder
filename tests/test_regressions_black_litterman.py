"""Regression tests for the follow-up to 66ae3a0 (no network or Streamlit)."""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from data import backup, saved_portfolios
from data import cache_store as cs
from data import watchlists as wl
from data import workspace as ws
from engine import black_litterman_settings as bs


def _saved(method=bs.METHODS[0]):
    s = {'mk_assets':['AAPL','MSFT'], 'bl_model':method,
         'bl_reference':bs.REFS[3], 'bl_reference_weights':[.5,.5],
         'bl_calibration':bs.CAL[1], 'bl_lambda':2.5,
         'bl_start':'2020-01-01', 'bl_end':'2024-12-31', 'bl_base':'USD',
         'bl_rf_sel':'custom', 'bl_rf_rate':.02,
         'bl_prior':[.08,.12], 'bl_posterior':[.08,.12],
         'bl_historical_covariance':[[.04,.01],[.01,.09]],
         'bl_covariance':[[.04,.01],[.01,.09]],
         'bl_market_capitalizations':[], 'bl_limits':None,
         'bl_inputs':{'bl_method':method,'bl_objective':bs.OBJECTIVES[2]},
         'bl_objective_parameters':{'objective':bs.OBJECTIVES[2],'value':.09}}
    if method == bs.METHODS[0]:
        s['bl_views'] = {'opinions':{'0':.08},'confidence':.5,'mode':'target'}
    else:
        s['bl_views'] = {'P':[[1.,-1.]],'Q':[.03],'confidence':[.7],
                         'tau':.05,'covariance':'Historical', 'rows':[
            {'Type':'Relative','Long group':'AAPL','Short group':'MSFT',
             'Value (%) / pp':3.,'Confidence (%)':70.,'Weighting':'Equal'}]}
    return {'name':'BL saved','kind':'black_litterman','optimization_model':'Black-Litterman',
            'objective':bs.OBJECTIVES[2], 'weights':{'AAPL':.5,'MSFT':.5},'settings':s}


@pytest.mark.parametrize('method', bs.METHODS)
def test_valid_bl_file_and_legacy_roundtrip(method):
    p = _saved(method)
    assert saved_portfolios.parse_import(json.dumps(p).encode()) == [p]
    del p['settings']['bl_objective_parameters']
    assert saved_portfolios.parse_import(json.dumps(p).encode()) == [p]


@pytest.mark.parametrize('key,value', [
    ('bl_reference_weights',[1.,1.]), ('bl_reference_weights',[1.]),
    ('bl_reference_weights',[-.1,1.1]), ('bl_lambda',-1),
    ('bl_lambda',float('inf')), ('bl_anchor','GOOG'),
    ('bl_start','not a date'), ('bl_base','INVALID'),
    ('bl_model','invalid'), ('bl_prior',[.1]),
    ('bl_covariance',[[1.,2.],[2.,1.]]),
    ('bl_historical_covariance',[[1.,.1],[.2,1.]]),
    ('bl_limits',{'lo':[0,0],'hi':[.1,.1],'gross':None,'borrow_cost':0}),
    ('bl_inputs',{'bl_gamma':101}), ('bl_inputs',{'bl_tau':0}),
    ('bl_inputs',{'bl_capital':'10k'}), ('bl_inputs',{'bl_short':'yes'}),
    ('bl_inputs',{'bl_limits_per':{'AAPL':[100,0]}}),
    ('bl_views',{'opinions':{'2':.1},'confidence':.5,'mode':'target'}),
    ('bl_views',{'opinions':{'0':.1},'confidence':-1,'mode':'target'}),
    ('bl_objective_parameters',{'objective':bs.OBJECTIVES[2],'value':'9%'})])
def test_invalid_bl_import_rejected_before_writing(key,value):
    p = _saved()
    p['settings'][key] = value
    with pytest.raises(ValueError):
        saved_portfolios.parse_import(json.dumps(p).encode())
    assert saved_portfolios.list_allocations() == []


@pytest.mark.parametrize('key,value', [('tau',0),('confidence',[1.1]),
    ('confidence',[]),('P',[[1.]]),('P',[[0.,0.]]),('Q',[.03,.04]),
    ('rows',[{'Type':'Relative','Long group':'GOOG','Short group':'MSFT',
              'Value (%) / pp':3.,'Confidence (%)':70.,'Weighting':'Equal'}])])
def test_bayesian_view_payload_validation(key,value):
    p = _saved(bs.METHODS[1])
    p['settings']['bl_views'][key] = value
    with pytest.raises(ValueError):
        saved_portfolios.validate(p)


@pytest.mark.parametrize('obj,value', [(bs.OBJECTIVES[2],.09),
    (bs.OBJECTIVES[3],.15),(bs.OBJECTIVES[4],.75)])
def test_objective_saved_and_restored_exactly(obj,value):
    p = _saved()
    p['objective']=p['settings']['bl_inputs']['bl_objective']=obj
    p['settings']['bl_objective_parameters']={'objective':obj,'value':value}
    saved_portfolios.import_portfolios(saved_portfolios.parse_import(json.dumps(p).encode()))
    saved = saved_portfolios.load_allocation(saved_portfolios.find(p['name']))
    params = saved['settings']['bl_objective_parameters']
    assert bs.objective_seed(params,obj,0.,100.) == (value*100,False)
    assert bs.objective_seed(params,obj,0.,value*50) == (None,True)
    # The workspace backup must preserve the target, not infer it from output.
    raw=backup.export_json({})
    report=backup.restore(*backup.parse(raw,'backup.json'))
    other=saved_portfolios.load_allocation(saved_portfolios.find(report['portfolios'][0]))
    assert other['settings']['bl_objective_parameters']==params


def test_legacy_objective_missing_is_not_invented():
    assert bs.objective_seed(None,bs.OBJECTIVES[2],0.,100.)==(None,False)
    assert bs.objective_seed({'objective':bs.OBJECTIVES[2],'value':None},bs.OBJECTIVES[2],0.,100.)==(None,False)


def test_backup_invalid_bl_is_rejected_before_any_mutation():
    wl.save('Keep',['AAPL'])
    cfg=backup.export_config({})
    p=_saved();p['settings']['bl_reference_weights']=[-1.,2.]
    cfg['portfolios']=[p];cfg['watchlists']=[{'name':'Do not write','tickers':['MSFT']}]
    with pytest.raises(ValueError): backup.restore(cfg,{})
    assert wl.names()==['Keep'] and saved_portfolios.list_allocations()==[]


def test_capitalization_currency_inputs_are_independent_of_quote_currency():
    assert bs.capitalization_currencies([{'Currency':' CHF '},{'Currency':'usd'},
        {'Currency':'GBp'},{'Currency':'GBX'},{'Currency':None},{'Currency':'x'}]) == ['CHF','USD']


def test_old_live_lock_cannot_be_stolen_by_another_thread():
    errors=[]
    def contender():
        try:
            with ws.user_lock(timeout=.05):
                errors.append('acquired live lock')
        except TimeoutError:
            pass
        except BaseException as e:
            errors.append(e)
    with ws.user_lock():
        sidecar=ws.lock_file(ws.folder()/'.user')
        old=time.time()-3600
        os.utime(sidecar,(old,old))
        t=threading.Thread(target=contender); t.start();t.join(3)
        assert not t.is_alive() and not errors
    with ws.user_lock(timeout=.05):
        pass


def test_dead_process_releases_lock(private_space,tmp_path):
    ready=tmp_path/'ready'
    code=('import os,time\nfrom pathlib import Path\nfrom data import workspace as w\n'
          'with w.user_lock():\n Path(os.environ["LOCK_READY"]).touch()\n time.sleep(60)\n')
    child=subprocess.Popen([sys.executable,'-c',code],cwd=ws.APP_DIR,
                           env={**os.environ,'LOCK_READY':str(ready)})
    try:
        until=time.monotonic()+10
        while not ready.exists() and child.poll() is None and time.monotonic()<until:
            time.sleep(.02)
        assert ready.exists()
        with pytest.raises(TimeoutError), ws.user_lock(timeout=.05): pass
        child.kill();child.wait(timeout=5)
        with ws.user_lock(timeout=1): pass
    finally:
        if child.poll() is None:
            child.kill();child.wait(timeout=5)


def test_fetch_timeout_does_not_bypass_the_lock(monkeypatch,tmp_path):
    monkeypatch.setattr(cs,'CACHE_DIR',tmp_path/'cache')
    monkeypatch.setattr(cs,'FETCH_WAIT_S',.05)
    errors=[]
    def contender():
        try:
            with cs._fetch_lock('AAPL'): errors.append('entered live fetch')
        except TimeoutError: pass
        except BaseException as e: errors.append(e)
    with cs._fetch_lock('AAPL'):
        t=threading.Thread(target=contender);t.start();t.join(3)
        assert not t.is_alive() and not errors


@pytest.mark.parametrize('rollback',[False,True])
def test_reader_waits_until_restore_commits_or_rolls_back(monkeypatch,rollback):
    wl.save('Old',['AAPL']); ws.add_assets(['AAPL'])
    cfg=backup.export_config({})
    cfg.update(watchlists=[{'name':'New','tickers':['MSFT']}],assets={'MSFT':{}})
    changed=threading.Event(); release=threading.Event(); reading=threading.Event()
    read_done=threading.Event(); seen=[]; errors=[]
    real=saved_portfolios.import_portfolios
    def pause(items,replace=False):
        changed.set()
        if not release.wait(5): raise RuntimeError('test reader failed to start')
        if rollback: raise OSError('simulated restore failure')
        return real(items,replace=replace)
    monkeypatch.setattr(saved_portfolios,'import_portfolios',pause)
    def restore():
        try: backup.restore(cfg,{})
        except BaseException as e: errors.append(e)
    def read():
        reading.set()
        try: seen.append(backup.export_config({}))
        except BaseException as e: errors.append(e)
        finally: read_done.set()
    t=threading.Thread(target=restore);u=threading.Thread(target=read)
    t.start()
    try:
        assert changed.wait(5)
        u.start(); assert reading.wait(3)
        assert not read_done.wait(.1), 'reader observed a partial restore'
    finally:
        release.set();t.join(5)
        if u.ident is not None: u.join(5)
    assert not t.is_alive() and not u.is_alive()
    assert len(seen)==1
    names={x['name'] for x in seen[0]['watchlists']}
    if rollback:
        assert len(errors)==1 and isinstance(errors[0],OSError)
        assert names=={'Old'} and set(seen[0]['assets'])=={'AAPL'}
    else:
        assert not errors
        assert names=={'Old','New'} and set(seen[0]['assets'])=={'AAPL','MSFT'}


def test_first_read_recovers_interrupted_restore_without_startup_hook():
    wl.save('Old',['AAPL'])
    with ws.user_lock():
        backup._snapshot()
        wl.save('Half written',['MSFT'])
    # Recovery is part of the read guard, including direct API usage.
    assert wl.names()==['Old']
    assert not (ws.folder()/'.restore').exists()


def test_private_status_read_recovers_interrupted_restore():
    from data import market_update as mu
    before={'status':'ok','finished':'2026-01-01T16:00:00+01:00'}
    path=mu.write_status(before)
    with ws.user_lock():
        backup._snapshot()
        mu.write_status({'status':'failed','finished':'2026-01-02T16:00:00+01:00'})
    assert mu.read_status(path)['finished']==before['finished']


def test_lock_file_is_the_same_before_and_after_the_folder_exists(tmp_path):
    # Windows: Path.resolve() may return the extended-length form of an existing
    # path; the sidecar must not depend on it, or two writers get two locks.
    target=ws.root()/'lockprobe'/'.user'
    before=ws.lock_file(target)
    target.parent.mkdir(parents=True); target.touch()
    assert ws.lock_file(target)==before
    if os.name=='nt':
        assert ws.lock_file(Path('\\\\?\\'+os.path.abspath(target)))==before
    assert before.parent==ws._canonical(ws.root())/'.locks'


def test_user_lock_excludes_concurrent_writers():
    inside=[0]; peak=[0]; guard=threading.Lock()
    def writer():
        with ws.user_lock():
            with guard:
                inside[0]+=1; peak[0]=max(peak[0],inside[0])
            time.sleep(.002)
            with guard:
                inside[0]-=1
    ts=[threading.Thread(target=writer) for _ in range(16)]
    [t.start() for t in ts]; [t.join(30) for t in ts]
    assert peak[0]==1
