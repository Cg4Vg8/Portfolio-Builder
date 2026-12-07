"""VaR and CVaR of the selected portfolio (risk.py)."""
import numpy as np
import pandas as pd
import pytest

import risk


def test_var_report_methods_and_horizons():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0.0003, 0.01, 2000))
    h = risk.var_report(r, 0.95)
    p = risk.var_report(r, 0.95, method="parametric")
    assert h.cvar >= h.var > 0 and p.cvar >= p.var > 0
    assert p.var == pytest.approx(-(r.mean() - 1.6448536 * r.std()), rel=1e-4)
    q = float(r.quantile(0.05))
    assert h.var == pytest.approx(-q) and h.cvar == pytest.approx(-r[r <= q].mean())
    o = risk.var_report(r, 0.95, horizon=10, horizon_method="overlapping")
    assert o.n_obs == len(r) - 9 and o.n_independent == 200
    s = risk.var_report(r, 0.95, horizon=10, horizon_method="sqrt")
    assert s.var == pytest.approx(h.var * np.sqrt(10)) and any("approximation" in n for n in s.notes)
    short = risk.var_report(r.iloc[:300], 0.95, horizon=20)
    assert any("non-overlapping" in n for n in short.notes)
    with pytest.raises(ValueError):
        risk.var_report(pd.Series([0.01]))


def test_parametric_normal_matches_scipy():
    """The standard normal of the standard library gives the same VaR / CVaR as
    scipy.stats.norm (used before): equal to 1e-12."""
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(7)
    r = pd.Series(rng.normal(0.0002, 0.012, 1500))
    for conf in (0.90, 0.95, 0.99):
        a = 1 - conf
        m, sd = r.mean(), r.std()
        z = stats.norm.ppf(a)
        exp_var, exp_cvar = -(m + z * sd), -(m - sd * stats.norm.pdf(z) / a)
        v = risk.var_report(r, conf, method="parametric")
        assert v.var == pytest.approx(exp_var, abs=1e-12)
        assert v.cvar == pytest.approx(exp_cvar, abs=1e-12)


def test_sqrt_time_documented_as_approximation():
    assert risk.scale_to_horizon(0.02, 4) == pytest.approx(0.04)
    doc = risk.scale_to_horizon.__doc__
    assert "APPROXIMATION" in doc and "NORMAL" in doc and "Independence alone" in doc


def test_expected_shortfall_exact_tail_mass():
    losses = pd.Series([-.5] + [0.] * 99)
    rep = risk.var_report(losses, .95)
    assert rep.var == pytest.approx(0.) and rep.cvar == pytest.approx(.10)
    # Worst 1.5 observations, including half the second order statistic.
    assert risk.var_report(pd.Series([-.3, -.1] + [0.] * 8), .85).cvar == pytest.approx(.35 / 1.5)
