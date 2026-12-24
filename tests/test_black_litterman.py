import numpy as np
import pytest

from engine import black_litterman as bl

S = np.array([[.04, .01], [.01, .09]])
w = np.array([.6, .4])
rf = .02
mu = bl.prior(S, w, 3, rf)


def test_normalization():
    d = bl.calibrate(S,w,rf,'reference',.09)
    assert w @ bl.prior(S,w,d,rf) == pytest.approx(.09)
    assert bl.calibrate(S,w,rf,'anchor',mu[1],anchor=1) == pytest.approx(3)
    assert bl.calibrate(S,w,rf,'external',.08,benchmark_variance=.02) == pytest.approx(3)


def test_textbook_single_and_multiple():
    a = bl.textbook(S,mu,{0:.12},.5)
    assert a.full[0] == pytest.approx(.12)
    assert a.full[1] == pytest.approx(mu[1]+.01/.04*(.12-mu[0]))
    assert a.adjusted == pytest.approx((a.full+mu)/2)
    assert bl.textbook(S,mu,{0:.12,1:.08},1).full == pytest.approx([.12,.08])
    assert bl.textbook(S,mu,{0:.03,1:.04},1,mode='shock').full == pytest.approx(mu+S @ (np.array([.03,.04])/np.diag(S)))


@pytest.mark.parametrize('c',[0,.2,.5,1])
def test_bayesian_single(c):
    a=bl.bayesian(S,mu,[[1,0]],[.16],[c],rf=rf)
    assert a.adjusted[0] == pytest.approx(mu[0]+c*(.16-mu[0]))
    assert np.linalg.eigvalsh(a.predictive_covariance).min() >= 0


def test_relative_and_tau():
    a=bl.bayesian(S,mu,[[1,-1]],[.06],[1],rf=rf)
    assert a.adjusted[0]-a.adjusted[1]==pytest.approx(.06)
    b=bl.bayesian(S,mu,[[1,-1]],[.06],[.6],tau=.01,rf=rf)
    c=bl.bayesian(S,mu,[[1,-1]],[.06],[.6],tau=.1,rf=rf)
    assert b.adjusted==pytest.approx(c.adjusted)
    assert not np.allclose(b.predictive_covariance,c.predictive_covariance)


def test_no_views():
    a=bl.bayesian(S,mu,[],[],tau=.05,rf=rf)
    assert a.adjusted==pytest.approx(mu)
    assert a.predictive_covariance==pytest.approx(1.05*S)
    assert bl.textbook(S,mu,{},1).adjusted==pytest.approx(mu)


def test_conflicting_and_redundant():
    with pytest.raises(ValueError,match='conflict'):
        bl.bayesian(S,mu,[[1,0],[1,0]],[.1,.2],[1,1])
    a=bl.bayesian(S,mu,[[1,0],[1,0]],[.1,.1],[1,1])
    assert a.rank==1 and a.adjusted[0]==pytest.approx(.1)
    s=np.ones((2,2))*.04
    with pytest.raises(ValueError,match='conflict'):
        bl.textbook(s,mu,{0:.1,1:.2},1)


def test_invalid():
    for s in [np.array([[1,2],[2,1]]),np.array([[1,np.nan],[0,1]])]:
        with pytest.raises(ValueError): bl.prior(s,w,3,rf)
    with pytest.raises(ValueError): bl.calibrate(S,w,rf,'reference',.01)
    with pytest.raises(ValueError): bl.prior(S,[.2,.2],3,rf)
    with pytest.raises(ValueError): bl.bayesian(S,mu,[[0,0]],[.1],[.5])


def test_historical_tangency_reverse():
    h=np.array([.12,.16]); x=np.linalg.solve(S,h-rf); ref=x/x.sum()
    d=bl.calibrate(S,ref,rf,'reference',ref@h)
    assert bl.prior(S,ref,d,rf)==pytest.approx(h)


def test_permutation():
    a=bl.bayesian(S,mu,[[1,-1]],[.03],[.7])
    b=bl.bayesian(S[::-1,::-1],mu[::-1],[[-1,1]],[.03],[.7])
    assert a.adjusted==pytest.approx(b.adjusted[::-1])


def test_bayesian_matches_independent_precision_formula():
    P=np.array([[1.,-1.],[1.,0.]])
    Q=np.array([.03,.15]); O=np.diag([.003,.008]); C=.05*S
    a=bl.bayesian(S,mu,P,Q,tau=.05,rf=rf,omega=O)
    precision=np.linalg.inv(C)+P.T@np.linalg.inv(O)@P
    expected=np.linalg.solve(precision,np.linalg.solve(C,mu-rf)+P.T@np.linalg.solve(O,Q-rf*P.sum(axis=1)))+rf
    assert a.adjusted==pytest.approx(expected)
    assert a.mean_uncertainty==pytest.approx(np.linalg.inv(precision))


def test_reference_recovered_by_existing_solver():
    import pandas as pd

    from engine import frontier as fr
    idx=['A','B']; cov=pd.DataFrame(S,index=idx,columns=idx)
    for post in (bl.textbook(S,mu,{},.5).adjusted,bl.bayesian(S,mu,[],[]).adjusted):
        p=fr.max_sharpe(pd.Series(post,index=idx),cov,rf)
        assert p.ok and p.certified
        assert p.weights.to_numpy()==pytest.approx(w,abs=1e-7)


@pytest.mark.parametrize(("kind", "invalid", "message"), [
    ("Absolute", {"Asset": ""}, "Absolute view 2: choose an asset"),
    ("Relative", {"Versus": "A"}, "Relative view 2: choose a different comparison asset"),
])
def test_view_errors_identify_table_and_row(kind, invalid, message):
    from engine import black_litterman_settings as settings

    absolute = {"Type": "Absolute", "Asset": "A", settings.VIEW_VALUE: 4,
                settings.VIEW_ERROR: 2}
    relative = {**absolute, "Type": "Relative", "Versus": "B"}
    row = absolute if kind == "Absolute" else relative
    with pytest.raises(ValueError, match=message):
        settings.absolute_relative_views(["A", "B"], [absolute, relative, {**row, **invalid}])


def test_the_strength_of_a_view_is_the_share_of_the_way_it_moves_the_return():
    """The worked example of BLACK_LITTERMAN.md, and 0 / 1 at the two ends."""
    S, P = np.array([[.1907 ** 2]]), [[1.]]
    c = bl.view_strength(S, P, [[.03 ** 2]], .05)
    assert c == pytest.approx([.669], abs=5e-4)
    assert bl.view_strength(S, P, [[.01 ** 2]], .05) == pytest.approx([.948], abs=5e-4)
    post = bl.bayesian(S, [.059], P, [.0875], tau=.05, omega=[[.03 ** 2]]).adjusted
    assert post == pytest.approx(.059 + c * (.0875 - .059)) and post == pytest.approx([.0781], abs=5e-5)
    assert bl.view_strength(S, P, [[0.]], .05) == pytest.approx([1.])
    assert bl.view_strength(S, np.empty((0, 1)), np.empty((0, 0)), .05).size == 0
