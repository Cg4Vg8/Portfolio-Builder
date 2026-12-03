"""Risk-free rate series, conventions and the choice of r_f (no network)."""
import numpy as np
import pandas as pd
import pytest

import cache_store as cs
import rates


def test_conventions_to_effective():
    # overnight act/360 compounded daily over 365 days
    assert rates.to_effective(3.6, "overnight_act360") == pytest.approx((1 + 0.036 / 360) ** 365 - 1)
    # 91-day bill at a 4% discount: price 1 - 0.04*91/360
    p = 1 - 0.04 * 91 / 360
    assert rates.to_effective(4.0, "discount_91d") == pytest.approx((1 / p) ** (365 / 91) - 1)
    assert rates.to_effective(5.0, "effective") == pytest.approx(0.05)
    with pytest.raises(ValueError):
        rates.to_effective(1.0, "weird")


def test_arithmetic_scale_of_mu():
    r = rates.effective_to_arithmetic(0.03)
    assert ((1 + r / 252) ** 252) == pytest.approx(1.03)
    assert rates.manual(0.03).rate == pytest.approx(r)


def _quotes():
    idx = pd.bdate_range("2023-01-02", "2024-12-31")
    return pd.Series(np.linspace(1.0, 4.0, len(idx)), index=idx)        # % p.a.


def test_latest_value_never_after_the_end_date():
    q = _quotes()
    end = pd.Timestamp("2024-06-14")
    r = rates.from_series("ESTR", q, end=end, rule="latest")
    assert r.asof == end and r.effective == pytest.approx(
        rates.to_effective(q[end], "overnight_act360"))
    later = rates.from_series("ESTR", q, end=pd.Timestamp("2024-06-15"), rule="latest")  # Sat
    assert later.asof == end                                            # Friday's value
    with pytest.raises(ValueError):
        rates.from_series("ESTR", q, end=pd.Timestamp("2022-01-01"))


def test_average_rules():
    q = _quotes()
    end, start = pd.Timestamp("2024-12-31"), pd.Timestamp("2024-01-01")
    eff = pd.Series(rates.to_effective(q.to_numpy(), "overnight_act360"), index=q.index)
    p = rates.from_series("ESTR", q, end=end, start=start, rule="period")
    assert p.effective == pytest.approx(eff[eff.index >= start].mean())
    y = rates.from_series("ESTR", q, end=end, rule="years", years=0.5)
    assert y.effective == pytest.approx(eff[eff.index > end - pd.Timedelta(days=182.625)].mean())


def test_notes_for_stale_value_and_other_currency():
    q = _quotes()
    r = rates.from_series("^IRX", q, end=pd.Timestamp("2025-03-31"), base="EUR")
    assert any("more than 10 days" in n for n in r.notes)
    assert any("USD rate" in n and "EUR" in n for n in r.notes)
    assert rates.auto_key("EUR") == "ESTR" and rates.auto_key("USD") == "^IRX"
    assert rates.auto_key("GBP") is None and rates.auto_key(None) is None


def test_estr_is_a_cached_history_of_type_risk_free(yahoo, monkeypatch):
    s, msg = rates.load_estr()
    assert s is not None and "ECB" in msg
    q = yahoo.estr[yahoo.estr.index <= cs.expected_last_session("ESTR")]
    assert s.to_numpy() == pytest.approx(q.to_numpy())
    assert "ESTR" in cs.cached_tickers()
    info = cs.asset_info("ESTR")
    assert info["type"] == "Risk-free" and info["currency"] == "EUR"
    ov = cs.cache_overview().set_index("Ticker")
    assert ov.loc["ESTR", "Source"] == "ECB" and ov.loc["ESTR", "Type"] == "Risk-free"
    yahoo.data["^IRX"] = yahoo.data["AAPL"].assign(Close=4.0)
    cs.get_data("^IRX")
    assert cs.asset_info("^IRX")["type"] == "Risk-free"          # Yahoo says Index
    import frontier as fr
    assert not fr.is_title("ESTR") and not fr.is_title("^IRX")

    def down(*a, **k):
        raise OSError("offline")
    monkeypatch.setattr(rates, "ecb_download", down)
    s, msg = rates.load_estr(force=True)                                # cached data kept
    assert s is not None
    cs.delete_cached_ticker("ESTR")
    s, msg = rates.load_estr()
    assert s is None and "ECB not reachable" in msg and "offline" in msg


def test_daily_rate_compounds_calendar_days():
    assert rates.daily_rate(0.0365, 1) == pytest.approx(1.0365 ** (1 / 365) - 1)
    assert rates.daily_rate(0.05, 0) == 0


# --- causal use of a series (backtest, historical Sharpe) -------------------------------------
def test_daily_cash_returns_rate_known_the_day_before_and_gap_note():
    q = pd.Series([1.0, 2.0, 3.0], index=pd.to_datetime(["2020-01-06", "2020-01-07",
                                                         "2020-01-08"]))
    idx = pd.to_datetime(["2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08", "2020-01-10"])
    r, note = rates.daily_cash_returns(idx, "ESTR", q, 0.05)
    eff = rates.effective_series("ESTR", q)
    assert r.iloc[0] == 0.0
    assert r["2020-01-06"] == pytest.approx((1.05) ** (3 / 365) - 1)     # no quote on 01-03
    assert r["2020-01-07"] == pytest.approx((1 + eff["2020-01-06"]) ** (1 / 365) - 1)
    assert r["2020-01-10"] == pytest.approx((1 + eff["2020-01-08"]) ** (2 / 365) - 1)
    assert "1 date(s)" in note and "2020-01-06" in note
    r2, note2 = rates.daily_cash_returns(idx, None, None, 0.05)           # manual: no note
    assert note2 is None and r2["2020-01-10"] == pytest.approx(1.05 ** (2 / 365) - 1)


def test_rate_at_never_uses_a_later_quote():
    idx = pd.bdate_range("2021-01-01", "2023-12-29")
    q = pd.Series(np.linspace(0, 4, len(idx)), index=idx)
    d = pd.Timestamp("2022-06-15")
    a, _ = rates.rate_at(d, "ESTR", q, "years", 1.0, None, 0.0)
    b, _ = rates.rate_at(d, "ESTR", q.where(q.index < d, 99.0), "years", 1.0, None, 0.0)
    assert a == pytest.approx(b)
    p1, _ = rates.rate_at(d, "ESTR", q, "period", 1.0, pd.Timestamp("2022-01-03"), 0.0)
    p2, _ = rates.rate_at(d, "ESTR", q, "period", 1.0, pd.Timestamp("2021-06-01"), 0.0)
    assert p1 > p2                                    # the window of each estimate matters
