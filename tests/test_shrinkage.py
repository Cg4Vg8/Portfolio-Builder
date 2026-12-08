"""Offline mathematical and persistence tests for the optional estimators."""
import numpy as np
import pandas as pd
import pytest
from test_capm import prices, settings

import capm
import capm_settings as cfg
import frontier as fr
from shrinkage import LEDOIT_WOLF, SAMPLE, adjusted_beta, ledoit_wolf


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

    import analyses
    import backup
    s = {'mk_cov_estimator':LEDOIT_WOLF,'mk_capm_beta_adjusted':True,'mk_capm_beta_shrinkage':25.}
    assert cfg.DEFAULTS['mk_cov_estimator'] == SAMPLE
    assert not cfg.DEFAULTS['mk_capm_beta_adjusted']
    backup._check_settings(s)
    assert backup._settings(s) == s
    state = {backup.PENDING:s.copy()}
    backup.apply_pending(state)
    assert all(state[k] == v for k,v in s.items())
    pf = {'name':'Shrinkage','kind':'frontier','weights':{'A':.5,'B':.5},'settings':s}
    assert analyses.parse_import(json.dumps(pf).encode())[0]['settings'] == s
    state[backup.PENDING] = {'mk_base':'USD'}
    backup.apply_pending(state)
    assert not any(k in state for k in s)
