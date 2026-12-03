"""Estimators of mu and Sigma (synthetic data only)."""
import numpy as np
import pandas as pd
import pytest

import estimators as est


@pytest.fixture
def R():
    rng = np.random.default_rng(5)
    T, n = 400, 4
    A = np.eye(n) + rng.normal(0, 0.4, (n, n))
    X = rng.normal(0.0004, 0.01, (T, n)) @ A
    return pd.DataFrame(X, columns=list("ABCD"), index=pd.bdate_range("2020-01-01", periods=T))


def test_historical_mean_and_sample_cov(R):
    e = est.estimate(R)
    assert np.allclose(e.mu, R.mean() * 252)
    assert np.allclose(e.sigma, R.cov() * 252)


def test_ewma_weights_half_life():
    a = est.ewma_weights(100, 10)
    assert a.sum() == pytest.approx(1.0) and np.all(np.diff(a) > 0)      # newest heaviest
    assert a[-1 - 10] == pytest.approx(a[-1] / 2)                          # half-life


def test_ewma_mean_and_cov(R):
    hl = 30
    a = est.ewma_weights(len(R), hl)
    m = a @ R.to_numpy()
    assert np.allclose(est.ewma_mean(R, hl), m * 252)
    Y = R.to_numpy() - m
    assert np.allclose(est.ewma_cov(R, hl), (Y * a[:, None]).T @ Y * 252)
    # a very long half-life gives (almost) the equally weighted estimates
    assert np.allclose(est.ewma_mean(R, 1e9), R.mean() * 252)
    assert np.allclose(est.ewma_cov(R, 1e9), R.cov() * 252 * (len(R) - 1) / len(R))


def _lw_loops(X):
    """Ledoit & Wolf (2004) written with explicit loops, as in the paper."""
    T, n = X.shape
    X = X - X.mean(axis=0)
    S = X.T @ X / T
    sd = np.sqrt(np.diag(S))
    r = (S / np.outer(sd, sd))
    r_bar = (r.sum() - n) / (n * (n - 1))
    F = r_bar * np.outer(sd, sd)
    np.fill_diagonal(F, np.diag(S))
    pi = sum(np.mean((X[:, i] * X[:, j] - S[i, j]) ** 2) for i in range(n) for j in range(n))
    rho = sum(np.mean((X[:, i] * X[:, i] - S[i, i]) ** 2) for i in range(n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            th_ii = np.mean((X[:, i] ** 2 - S[i, i]) * (X[:, i] * X[:, j] - S[i, j]))
            th_jj = np.mean((X[:, j] ** 2 - S[j, j]) * (X[:, i] * X[:, j] - S[i, j]))
            rho += r_bar / 2 * (np.sqrt(S[j, j] / S[i, i]) * th_ii
                                + np.sqrt(S[i, i] / S[j, j]) * th_jj)
    gamma = ((F - S) ** 2).sum()
    delta = max(0.0, min(1.0, (pi - rho) / gamma / T))
    return delta * F + (1 - delta) * S, delta


def test_ledoit_wolf_matches_the_paper_formula(R):
    shrunk, delta = est.ledoit_wolf_cc(R)
    ref, ref_delta = _lw_loops(R.to_numpy())
    assert delta == pytest.approx(ref_delta, rel=1e-10)
    assert np.allclose(shrunk.to_numpy() / 252, ref)


def test_ledoit_wolf_properties(R):
    shrunk, delta = est.ledoit_wolf_cc(R)
    S = np.cov(R.to_numpy(), rowvar=False, ddof=0) * 252
    assert 0 <= delta <= 1
    assert np.allclose(np.diag(shrunk), np.diag(S))                       # variances kept
    assert np.linalg.eigvalsh(shrunk).min() > 0
    # with few observations relative to n the shrinkage is stronger, and Sigma stays
    # invertible even when T < n
    rng = np.random.default_rng(2)
    small = pd.DataFrame(rng.normal(0, 0.01, (8, 12)))
    s2, d2 = est.ledoit_wolf_cc(small)
    assert d2 > delta and np.linalg.eigvalsh(s2).min() > 0


def test_describe_mentions_methods(R):
    e = est.estimate(R, "ewma", "ledoit_wolf", 63)
    d = e.describe()
    assert "Exponentially weighted" in d and "Ledoit-Wolf" in d and "δ =" in d and "63" in d


# --- shrinkage of mu ---------------------------------------------------------------------------
def test_linear_shrinkage_intensity_zero_and_one(R):
    m0, target, lam = est.linear_shrink_mean(R, 0.0)
    assert lam == 0 and np.allclose(m0, R.mean() * 252)
    m1, target, _ = est.linear_shrink_mean(R, 1.0)
    assert np.allclose(m1, target) and target == pytest.approx((R.mean() * 252).mean())
    with pytest.raises(ValueError):
        est.linear_shrink_mean(R, 1.2)
    e = est.estimate(R, "shrink", shrink=0.25)
    assert e.mean_intensity == 0.25 and e.mean_target_name == "average of the asset means"
    assert np.allclose(e.mu, 0.75 * R.mean() * 252 + 0.25 * target)


def test_bayes_stein_formula_and_bounds(R):
    mu, mu0, w = est.bayes_stein_mean(R)
    X = R.to_numpy()
    T, n = X.shape
    m = X.mean(0)
    S = np.cov(X, rowvar=False) * (T - 1) / (T - n - 2)
    Si = np.linalg.inv(S)
    one = np.ones(n)
    mu0_ref = one @ Si @ m / (one @ Si @ one)
    lam = (n + 2) / ((m - mu0_ref) @ Si @ (m - mu0_ref))
    w_ref = lam / (T + lam)
    assert 0 < w < 1 and w == pytest.approx(w_ref)
    assert mu0 == pytest.approx(mu0_ref * 252)
    assert np.allclose(mu, ((1 - w_ref) * m + w_ref * mu0_ref) * 252)
    # every mean moves towards the target, none overshoots it
    hist = R.mean() * 252
    assert ((mu - mu0).abs() <= (hist - mu0).abs() + 1e-12).all()


def test_shrinkage_with_equal_means_changes_nothing():
    rng = np.random.default_rng(1)
    X = rng.normal(0, 0.01, (300, 3))
    X = X - X.mean(0) + 0.0005                         # identical sample means
    R = pd.DataFrame(X, columns=list("ABC"))
    mu, mu0, w = est.bayes_stein_mean(R)
    assert np.allclose(mu, 0.0005 * 252) and mu0 == pytest.approx(0.0005 * 252)
    assert np.allclose(est.linear_shrink_mean(R, 0.7)[0], 0.0005 * 252)


def test_bayes_stein_needs_a_long_enough_window(R):
    with pytest.raises(ValueError, match="T = 6, n = 4"):
        est.bayes_stein_mean(R.iloc[:6])
    with pytest.raises(ValueError):
        est.estimate(R.iloc[:6], "bayes_stein")
    mu, _, w = est.bayes_stein_mean(R.iloc[:30])          # short window: strong shrinkage
    assert w > est.bayes_stein_mean(R)[2]


def test_weekly_covariance_scale_and_half_life(R):
    W = R.iloc[::5]                                      # any second panel at a lower frequency
    e = est.estimate(R, "historical", "ewma", half_life=100, R_cov=W, cov_freq="weekly")
    assert np.allclose(e.sigma, est.ewma_cov(W, 20.0, 52))           # h/5, x52
    assert np.allclose(e.mu, R.mean() * 252)                         # mu stays daily
    assert e.n_obs_mu == len(R) and e.n_obs_cov == len(W)
    with pytest.raises(ValueError):
        est.estimate(R, cov_freq="monthly")
