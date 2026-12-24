"""Risk-free rate series, conventions and the choice of r_f (no network)."""
import numpy as np
import pandas as pd
import pytest

from data import cache_store as cs
from engine import rates


@pytest.mark.parametrize(("observed", "estr", "sonia"), [
    # Easter: both calendars close on Good Friday and Easter Monday.
    ("2024-03-28", "2024-04-02", "2024-04-03"),
    # May 1 is a TARGET holiday. London observes the first Monday of May.
    ("2024-04-30", "2024-05-02", "2024-05-02"),
    ("2024-05-03", "2024-05-06", "2024-05-08"),
    # Christmas and Boxing Day on weekdays, then on Saturday/Sunday and Sunday/Monday.
    ("2024-12-24", "2024-12-27", "2024-12-30"),
    ("2021-12-24", "2021-12-27", "2021-12-30"),
    ("2022-12-23", "2022-12-27", "2022-12-29"),
    # UK Platinum Jubilee, state funeral and coronation bank holidays.
    ("2022-06-01", "2022-06-02", "2022-06-07"),
    ("2022-09-16", "2022-09-19", "2022-09-21"),
    ("2023-05-05", "2023-05-08", "2023-05-10"),
])
def test_publication_dates_across_market_holidays(observed, estr, sonia):
    observations = pd.DatetimeIndex([observed])
    assert rates.publication_dates("ESTR", observations).equals(pd.DatetimeIndex([estr]))
    assert rates.publication_dates("SONIA", observations).equals(pd.DatetimeIndex([sonia]))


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


def test_estr_is_a_cached_history_of_type_risk_free(yahoo, monkeypatch):
    s = cs.get_data("ESTR")[0]["Close"]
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
    from engine import frontier as fr
    assert not fr.is_title("ESTR") and not fr.is_title("^IRX")

    def down(*a, **k):
        raise OSError("offline")
    monkeypatch.setattr(rates, "ecb_download", down)
    s, src = cs.get_data("ESTR", force=True)                            # cached data kept
    assert s is not None and src == "cache"
    cs.delete_cached_ticker("ESTR")
    s, src = cs.get_data("ESTR")
    assert s is None and "ECB not reachable" in cs.fetch_error("ESTR")[1]
    assert "offline" in cs.fetch_error("ESTR")[1]


def test_estr_expected_value_on_weekends():
    from data import cache_store as cs
    # 2026-12-03 is a Thursday; Friday's €STR is published on Monday. Times are
    # UTC; the value of D-1 is expected from 16:00 Frankfurt (15:00 UTC in winter)
    for now, want in [("2026-12-05 10:00", "2026-12-03"), ("2026-12-06 10:00", "2026-12-03"),
                      ("2026-12-04 07:00", "2026-12-02"), ("2026-12-04 14:59", "2026-12-02"),
                      ("2026-12-04 15:00", "2026-12-03"), ("2026-12-07 12:07", "2026-12-03"),
                      ("2026-12-07 15:30", "2026-12-04")]:
        assert cs.expected_last_session("ESTR", now) == pd.Timestamp(want), now


def test_expected_values_follow_the_publication_calendars():
    # no ECB publication on 25 and 26 December: Thursday 24's €STR comes out on
    # Monday 28; London is also closed on the 28th (Boxing Day substitute)
    for key, now, want in [("ESTR", "2026-12-24 15:00", "2026-12-23"),
                           ("ESTR", "2026-12-25 15:30", "2026-12-23"),
                           ("ESTR", "2026-12-28 10:00", "2026-12-23"),
                           ("ESTR", "2026-12-28 15:00", "2026-12-24"),
                           ("ESTR", "2027-01-01 15:30", "2026-12-30"),
                           ("ESTR", "2027-03-29 15:30", "2027-03-24"),     # Easter Monday
                           ("SONIA", "2026-12-28 12:00", "2026-12-22"),
                           ("SONIA", "2026-12-29 12:00", "2026-12-22"),
                           ("SONIA", "2026-12-16 15:59", "2026-12-10"),    # from 16:00 London
                           ("SONIA", "2026-12-16 16:00", "2026-12-11")]:
        got = cs.expected_last_session(key, now)
        assert got == pd.Timestamp(want), (key, now, got)
        # never a value the provider has not published yet: the rule behind r_f
        assert rates.publication_dates(key, pd.DatetimeIndex([got]))[0] <= pd.Timestamp(now)
    from data import market_update as mu
    assert mu.market_closed_today("ESTR", "2026-12-25 12:00")
    assert not mu.market_closed_today("ESTR", "2026-12-28 12:00")
    assert mu.market_closed_today("SONIA", "2026-12-28 12:00")


def test_estr_release_follows_the_target_calendar():
    observed = pd.to_datetime(["2026-04-01", "2026-04-02"])
    released = pd.to_datetime(["2026-04-02", "2026-04-07"])
    assert rates.publication_dates("ESTR", observed).equals(released)
    quotes = pd.Series([1., 8.], index=observed)
    before = rates.from_series("ESTR", quotes, end="2026-04-06", published=True)
    after = rates.from_series("ESTR", quotes, end="2026-04-07", published=True)
    assert before.asof == observed[0] and after.asof == observed[1]


def test_sonia_database_availability_includes_its_extra_business_day():
    observed = pd.to_datetime(["2018-04-20", "2018-04-23", "2022-09-16"])
    released = pd.to_datetime(["2018-04-23", "2018-04-25", "2022-09-21"])
    assert rates.publication_dates("SONIA", observed).equals(released)
    assert rates.publication_dates("^IRX", observed).equals(observed)


def test_capm_risk_free_history_is_indexed_by_availability(monkeypatch):
    from types import SimpleNamespace

    from engine import frontier as fr

    quotes = pd.Series([1., 8.], index=pd.to_datetime(["2026-04-01", "2026-04-02"]))
    monkeypatch.setattr(cs, "load_column", lambda *args: quotes)
    history = fr.rf_history(SimpleNamespace(source="ESTR"), end="2026-04-06")
    assert list(history.index) == [pd.Timestamp("2026-04-02")]
