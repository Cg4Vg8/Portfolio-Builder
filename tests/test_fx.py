"""Tests for fx.py and the closed-form frontier."""
import numpy as np
import pandas as pd
import pytest

import fx
import optimizer as op


def test_major_currency():
    assert fx.major_currency("GBp") == ("GBP", 0.01)
    assert fx.major_currency("usd") == ("USD", 1.0)
    assert fx.major_currency(None) == (None, 1.0)


def test_convert_prices_returns_compound_with_fx():
    idx = pd.bdate_range("2024-01-01", periods=6)
    prices = pd.DataFrame({"US": [100, 101, 102, 101, 103, 104.0],
                           "EU": [10, 10.1, 10.2, 10.0, 10.3, 10.4],
                           "UK": [500, 505, 510, 505, 515, 520.0]}, index=idx)
    usdeur = pd.Series([0.90, 0.91, 0.90, 0.92, 0.93, 0.92], index=idx)
    gbpeur = pd.Series([1.15, 1.16, 1.15, 1.17, 1.16, 1.18], index=idx)
    rates = {"USDEUR=X": usdeur, "GBPEUR=X": gbpeur}
    out, info = fx.convert_prices(prices, {"US": "USD", "EU": "EUR", "UK": "GBp"}, "EUR",
                                  rates.get)
    r_base = out["US"].pct_change().dropna()
    expected = (1 + prices["US"].pct_change()) * (1 + usdeur.pct_change()) - 1
    assert np.allclose(r_base, expected.dropna())                # (1+r)(1+r_X) - 1
    assert out["EU"].equals(prices["EU"])                          # already in EUR
    assert np.isclose(out["UK"].iloc[0], 500 * 0.01 * 1.15)        # pence -> GBP -> EUR
    assert info.loc["UK", "FX rate"] == "GBPEUR=X"


def test_missing_rate_or_currency_left_unconverted():
    idx = pd.bdate_range("2024-01-01", periods=3)
    prices = pd.DataFrame({"A": [1, 2, 3.0], "B": [4, 5, 6.0]}, index=idx)
    out, info = fx.convert_prices(prices, {"A": "JPY", "B": None}, "EUR", lambda s: None)
    assert out.equals(prices)
    assert "not converted" in info.loc["A", "Status"] and "unknown" in info.loc["B", "Status"]


def test_fx_rate_forward_filled_on_holidays():
    idx = pd.bdate_range("2024-01-01", periods=5)
    prices = pd.DataFrame({"US": [1, 1, 1, 1, 1.0]}, index=idx)
    rate = pd.Series([0.9, 0.91, 0.92], index=idx[[0, 1, 4]])      # 2 missing days
    out, _ = fx.convert_prices(prices, {"US": "USD"}, "EUR", lambda s: rate)
    assert len(out) == 5 and out["US"].iloc[3] == 0.91


def test_unconstrained_frontier_matches_numeric_optimizer():
    rng = np.random.default_rng(3)
    R = pd.DataFrame(rng.normal(0.0004, 0.01, size=(1000, 4)), columns=list("ABCD"))
    mu, sigma = op.sample_estimates(R)
    targets = np.linspace(mu.min(), mu.max(), 5)
    f = op.unconstrained_frontier(mu, sigma, targets)
    cons = op.Constraints(lower={t: -10 for t in mu.index}, upper={t: 10 for t in mu.index})
    mv = op.MeanVariance(mu, sigma, cons=cons)
    for k, v in zip(f["Return"], f["Volatility"]):
        w = mv._solve(lambda w: w @ mv.S @ w,
                      [({"type": "eq", "fun": lambda x, k=k: mv.mu @ mv._w(x) - k},
                        "target return", lambda w, k=k: abs(mv.ret(w) - k))])
        assert abs(mv.vol(w) - v) < 1e-4
    gmv = op.min_variance_closed_form(sigma)
    assert abs(f["Volatility"].min() - np.sqrt(gmv @ sigma @ gmv)) < 0.02


def test_resolve_rate_direct_inverse_and_cross():
    idx = pd.bdate_range("2024-01-01", periods=4)
    eurusd = pd.Series([1.10, 1.12, 1.08, 1.09], index=idx)       # USD per EUR
    chfusd = pd.Series([1.15, 1.16, 1.14, 1.17], index=idx)       # USD per CHF
    have = {"EURUSD=X": eurusd, "CHFUSD=X": chfusd}
    # inverse: USD -> EUR needs EUR per USD = 1 / EURUSD
    s, how = fx.resolve_rate("USD", "EUR", have.get)
    assert how == "1/EURUSD=X" and np.allclose(s, 1 / eurusd)
    # cross via USD: CHF -> EUR = (USD per CHF) x (EUR per USD)
    s, how = fx.resolve_rate("CHF", "EUR", have.get)
    assert how == "CHFUSD=X × 1/EURUSD=X" and np.allclose(s, chfusd / eurusd)
    # nothing available
    s, how = fx.resolve_rate("JPY", "EUR", have.get)
    assert s is None and "no Yahoo rate" in how


def test_convert_prices_uses_inverse_when_direct_missing():
    idx = pd.bdate_range("2024-01-01", periods=3)
    prices = pd.DataFrame({"US": [100, 101, 102.0]}, index=idx)
    eurusd = pd.Series([1.1, 1.1, 1.1], index=idx)
    out, info = fx.convert_prices(prices, {"US": "USD"}, "EUR", {"EURUSD=X": eurusd}.get)
    assert np.allclose(out["US"], prices["US"] / 1.1) and info.loc["US", "FX rate"] == "1/EURUSD=X"
