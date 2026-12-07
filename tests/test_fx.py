"""Tests for fx.py and the closed-form frontier."""
import numpy as np
import pandas as pd
import pytest

import fx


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


def test_inverse_and_cross_overflow_are_not_valid_rates():
    idx = pd.bdate_range('2024-01-01', periods=2)
    tiny = pd.Series([1e-320, 1e-320], index=idx)
    s, _ = fx.resolve_rate('USD', 'EUR', {'EURUSD=X': tiny}.get)
    assert s is None
    huge = pd.Series([1e200, 1e200], index=idx)
    s, _ = fx.resolve_rate('CHF', 'EUR', {'CHFUSD=X': huge, 'USDEUR=X': huge}.get)
    assert s is None


def test_conversion_arithmetic_overflow_is_rejected():
    idx = pd.bdate_range('2024-01-01', periods=2)
    px = pd.DataFrame({'A': [1e200, 1e200]}, index=idx)
    rate = pd.Series([1e200, 1e200], index=idx)
    out, info = fx.convert_prices(px, {'A':'USD'}, 'EUR', {'USDEUR=X':rate}.get)
    assert not np.isinf(out.to_numpy()).any()
    assert not info.loc['A','In base']


def test_cross_checks_each_leg_on_the_valuation_date():
    idx = pd.to_datetime(['2026-01-08', '2026-01-15'])
    price = pd.DataFrame({'A': [100., 100.]}, index=idx)
    rates = {'GBPUSD=X': pd.Series([1.25], index=idx[:1]),
             'USDCHF=X': pd.Series([.8], index=pd.to_datetime(['2026-01-01']))}
    converted, _ = fx.convert_prices(price, {'A': 'GBP'}, 'CHF', rates.get)
    assert converted.A.iloc[0] == 100
    assert pd.isna(converted.A.iloc[1])


def test_cross_rate_dates_in_allocation_prices():
    import allocation
    idx = pd.to_datetime(['2026-01-08', '2026-01-15'])
    rates = {'GBPUSD=X': pd.Series([1.25], index=idx[:1]),
             'USDCHF=X': pd.Series([.8], index=pd.to_datetime(['2026-01-01']))}
    close = pd.DataFrame({'A': [100., np.nan]}, index=idx)          # last Close on the 8th
    got = allocation.end_prices(close, idx[1], {'A': 'GBP'}, 'CHF', rates.get)
    assert got.table.loc['A', 'Price'] == pytest.approx(100.) and not got.missing
    close = pd.DataFrame({'A': [100., 100.]}, index=idx)            # last Close on the 15th
    got = allocation.end_prices(close, idx[1], {'A': 'GBP'}, 'CHF', rates.get)
    assert 'A' in got.missing and got.table.empty                   # USD/CHF 14 days old


def test_cross_rate_dates_in_black_litterman_capitalizations(monkeypatch):
    import datetime as dt

    import frontier as fr
    import tab_black_litterman as tbl
    today = pd.Timestamp(dt.date.today())
    caps = [{'Ticker': t, 'Amount': 1e9, 'Currency': c, 'Issuer': t}
            for t, c in (('A', 'GBP'), ('B', 'CHF'))]

    def weights(usdchf_day):
        rates = {'GBPUSD=X': pd.Series([1.25], index=[today]),
                 'USDCHF=X': pd.Series([.8], index=[usdchf_day])}
        monkeypatch.setattr(fr, 'cache_rate', rates.get)
        return tbl._reference(['A', 'B'], tbl.REFS[0], None, None, .02, caps, None, None,
                              'CHF', dt.date.today())
    assert weights(today - pd.Timedelta(days=7)) == pytest.approx([.5, .5])  # 1e9 GBP = 1e9 CHF
    with pytest.raises(ValueError, match='stale'):
        weights(today - pd.Timedelta(days=14))
