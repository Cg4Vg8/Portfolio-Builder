"""Offline mathematical and persistence tests for the optional estimators."""
import numpy as np
import pandas as pd
import pytest
from test_capm import prices, settings

from engine import capm
from engine import capm_settings as cfg
from engine import frontier as fr
from engine.capm import adjusted_beta
from engine.covariance import LEDOIT_WOLF, SAMPLE, ledoit_wolf


@pytest.mark.parametrize('shape', [(250, 5), (20, 50), (100, 1), (100, 10)])
def test_covariance_against_reference(shape):
    reference = pytest.importorskip('sklearn.covariance')
    rng = np.random.default_rng(42)
    x = rng.normal(size=shape) * np.linspace(.001, .03, shape[1])
    x += rng.normal(0, .005, (shape[0], 1))
    r = pd.DataFrame(x, columns=[f'T{i}' for i in range(shape[1])])
    cov, a = ledoit_wolf(r)
    expected, alpha = reference.ledoit_wolf(x)
    np.testing.assert_allclose(cov, expected*252, rtol=1e-10, atol=1e-14)
    assert a == pytest.approx(alpha, abs=1e-12)
    assert cov.index.equals(r.columns) and cov.columns.equals(r.columns)


def test_singular_and_zero_covariance():
    r = pd.DataFrame(np.tile(np.arange(20.)[:, None], (1, 50)))
    cov, a = ledoit_wolf(r)
    assert 0 < a <= 1
    assert np.linalg.eigvalsh(cov).min() > 0
    zero, a = ledoit_wolf(r*0)
    assert a == 0 and not zero.to_numpy().any()


def test_formula_without_optional_reference():
    r = pd.DataFrame([[.01, .04], [.02, -.03], [-.01, .02], [.03, -.01]])
    x = r.to_numpy() - r.to_numpy().mean(axis=0)
    s = x.T @ x / len(x)
    target = np.eye(2)*np.trace(s)/2
    b = sum(np.sum((np.outer(y,y)-s)**2) for y in x)/len(x)**2
    a = min(1., b/np.sum((s-target)**2))
    cov, actual = ledoit_wolf(r)
    assert actual == pytest.approx(a)
    np.testing.assert_allclose(cov, 252*((1-a)*s+a*target))


@pytest.mark.parametrize('x', [[[1., 2.]], [[1., 2.], [np.nan, 3.]], [[1., 2.], [np.inf, 3.]]])
def test_bad_returns(x):
    with pytest.raises(ValueError): ledoit_wolf(pd.DataFrame(x))


@pytest.mark.parametrize('beta,weight,expected', [(1.5, 1/3, 4/3), (-.6, 1/3, -1/15), (1., .8, 1.), (2., 0., 2.), (-2., 1., 1.)])
def test_beta(beta,weight,expected):
    assert adjusted_beta(beta,weight) == pytest.approx(expected)


@pytest.mark.parametrize('weight', [-.01, 1.01, np.nan, np.inf])
def test_invalid_beta_weight(weight):
    with pytest.raises(ValueError): adjusted_beta(1.5, weight)


def test_capm_and_hybrid_adjustment(monkeypatch):
    p = prices()
    monkeypatch.setattr(fr, 'load_adjusted', lambda ts: (p[ts], {t:'USD' for t in ts}, {}))
    hist, original = fr.estimate(p[['A','B']].pct_change().dropna())
    s = {**settings('Hybrid', 50.), 'mk_capm_beta_adjusted': True, 'mk_capm_beta_shrinkage': 100/3}
    mu, rows, _ = capm.estimate_cached(['A','B'], p.index[-1], 'USD', .03, hist, s)
    assert rows['A']['beta'] == pytest.approx(1.5)
    assert rows['A']['beta_used'] == pytest.approx(4/3)
    assert rows['A']['expected_return'] == pytest.approx(.11)
    assert mu['A'] == pytest.approx((hist['A']+.11)/2)
    cov, _ = ledoit_wolf(p[['A','B']].pct_change().dropna())
    front = fr.compute_frontier(mu, cov, rf=.03)
    assert front.sigma.equals(cov)
    assert not original.equals(cov)
    s['mk_capm_beta_adjusted'] = False
    _, rows, _ = capm.estimate_cached(['A','B'], p.index[-1], 'USD', .03, hist, s)
    assert rows['A']['beta_used'] == pytest.approx(1.5)


@pytest.mark.parametrize('key,value', [('mk_cov_estimator','wrong'), ('mk_capm_beta_adjusted',1), ('mk_capm_beta_shrinkage',float('nan')), ('mk_capm_beta_shrinkage',101)])
def test_invalid_settings(key,value):
    with pytest.raises(ValueError): cfg.validate_settings({key:value}, lambda t:True)


def test_persistence():
    import json

    from data import backup, saved_portfolios
    s = {'mk_cov_estimator':LEDOIT_WOLF,'mk_capm_beta_adjusted':True,'mk_capm_beta_shrinkage':25.}
    assert cfg.DEFAULTS['mk_cov_estimator'] == SAMPLE
    assert not cfg.DEFAULTS['mk_capm_beta_adjusted']
    backup._check_settings(s)
    assert backup._settings(s) == s
    state = {backup.PENDING:s.copy()}
    backup.apply_pending(state)
    assert all(state[k] == v for k,v in s.items())
    pf = {'name':'Shrinkage','kind':'frontier','weights':{'A':.5,'B':.5},'settings':s}
    assert saved_portfolios.parse_import(json.dumps(pf).encode())[0]['settings'] == s
    state[backup.PENDING] = {'mk_base':'USD'}
    backup.apply_pending(state)
    assert not any(k in state for k in s)


# --- index model (Sharpe; Benninga & Mofkadi §12.5) ----------------------------------------------
def _factor_panel(T=600, seed=5):
    from engine import covariance as cv  # noqa: F401
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range('2021-01-04', periods=T + 1)
    g = rng.normal(.0003, .01, T)
    loc = .7 * g + rng.normal(0, .007, T)
    beta = {'SAP.DE': .9, 'ALV.DE': 1.1, 'ENI.MI': 1.3}
    R = pd.DataFrame({t: b * (loc if t.endswith('.DE') else g) + rng.normal(0, .009, T)
                      for t, b in beta.items()}, index=idx[1:])
    M = pd.DataFrame({'ACWI': g, 'EXS1.DE': loc}, index=idx[1:])
    prices = 100 * pd.concat([pd.DataFrame(0., index=idx[:1], columns=R.columns), R]).add(1).cumprod()
    iprices = 100 * pd.concat([pd.DataFrame(0., index=idx[:1], columns=M.columns), M]).add(1).cumprod()
    panel = fr.Panel(prices=prices, R=prices.pct_change().dropna(), base='EUR',
                     requested=(idx[0], idx[-1]),
                     fx=pd.DataFrame({'Currency': 'EUR', 'FX rate': ''}, index=R.columns))
    return panel, iprices


def test_global_index_model_is_benninga_sim(monkeypatch):
    from engine import covariance as cv
    panel, iprices = _factor_panel()
    monkeypatch.setattr(fr, 'index_prices', lambda p, b, adj_only=True: iprices[b])
    mapping = {t: 'ACWI' for t in panel.titles}
    est = fr.estimate_panel(panel, 'Daily', cv.INDEX_GLOBAL, mapping)
    R, m = panel.R, iprices['ACWI'].pct_change().dropna()
    b = np.array([np.cov(R[t], m)[0, 1] / m.var() for t in panel.titles])
    exp = np.outer(b, b) * m.var() * 252
    np.fill_diagonal(exp, R.var().to_numpy() * 252)
    np.testing.assert_allclose(est.sigma.to_numpy(), exp, rtol=1e-10)
    assert est.betas == pytest.approx(dict(zip(panel.titles, b)))
    assert est.index_map == mapping and est.method == cv.INDEX_GLOBAL


def test_local_index_model_links_markets_through_their_indices(monkeypatch):
    from engine import covariance as cv
    panel, iprices = _factor_panel()
    monkeypatch.setattr(fr, 'index_prices', lambda p, b, adj_only=True: iprices[b])
    mapping = {'SAP.DE': 'EXS1.DE', 'ALV.DE': 'EXS1.DE', 'ENI.MI': 'ACWI'}
    est = fr.estimate_panel(panel, 'Daily', cv.INDEX_LOCAL, mapping)
    M = iprices.pct_change().dropna()
    bs, be = est.betas['SAP.DE'], est.betas['ENI.MI']
    assert est.sigma.loc['SAP.DE', 'ENI.MI'] == pytest.approx(
        bs * be * M.cov().loc['EXS1.DE', 'ACWI'] * 252, rel=1e-10)
    assert est.betas['ALV.DE'] == pytest.approx(1.1, abs=.1)
    assert np.linalg.eigvalsh(est.sigma.to_numpy()).min() > 0
    np.testing.assert_allclose(np.diag(est.sigma), panel.R.var() * 252, rtol=1e-10)


def test_index_model_needs_index_prices_on_the_title_dates(monkeypatch):
    from engine import covariance as cv
    panel, iprices = _factor_panel()
    sparse = iprices.copy()
    sparse.iloc[::3] = np.nan                                 # a third of the dates missing
    monkeypatch.setattr(fr, 'index_prices', lambda p, b, adj_only=True: sparse[b])
    with pytest.raises(fr.DataError):
        fr.estimate_panel(panel, 'Daily', cv.INDEX_GLOBAL, {t: 'ACWI' for t in panel.titles})
    with pytest.raises(ValueError):
        fr.estimate_panel(panel, 'Daily', cv.INDEX_GLOBAL, {'SAP.DE': 'ACWI'})


def test_index_map_global_and_local_fallback():
    from engine import covariance as cv
    titles = ['SAP.DE', 'XYZ.ZZ']
    g, notes = cv.index_map(titles, cv.INDEX_GLOBAL)
    assert set(g.values()) == {capm.GLOBAL} and not notes
    loc, notes = cv.index_map(titles, cv.INDEX_LOCAL, groups_of=lambda t: ['dax40'] if t == 'SAP.DE' else [],
                              custom={})
    from data import indices
    assert loc == {'SAP.DE': indices.LOCAL_BY_ID['dax40'], 'XYZ.ZZ': capm.GLOBAL}
    assert notes and 'XYZ.ZZ' in notes[0]


def test_legacy_ledoit_wolf_targets_load_as_ledoit_wolf():
    for old in ('Ledoit–Wolf (constant correlation)', 'Ledoit–Wolf (single index)'):
        s = {'mk_cov_estimator': old}
        cfg.validate_settings(s, lambda t: True)
        assert s['mk_cov_estimator'] == LEDOIT_WOLF
