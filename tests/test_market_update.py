"""
Daily market-data update (market_update.py, tools/update_seed.py, the Cache
tab monitor): schedule in Europe/Rome across CET/CEST, incremental and
idempotent updates, retries with backoff, last valid data kept on failure,
status file.
"""
import datetime as dt
from pathlib import Path

import pandas as pd
from conftest import make_history, open_tab
from streamlit.testing.v1 import AppTest

from data import cache_store as cs
from data import market_update as mu
from data import workspace as ws

ROME = mu.ROME


def test_schedule_follows_cet_and_cest():
    summer = dt.datetime(2026, 7, 1, 16, 15, tzinfo=dt.UTC)     # 18:15 CEST
    winter = dt.datetime(2026, 12, 1, 17, 15, tzinfo=dt.UTC)    # 18:15 CET
    assert mu.is_due(summer, None) and mu.is_due(winter, None)
    # before 18:15, with yesterday's 22:45 slot served: nothing to do
    night = {"started": "2026-06-30T23:00:00+02:00", "status": "ok"}
    assert not mu.is_due(dt.datetime(2026, 7, 1, 16, 14, tzinfo=dt.UTC), night)
    night = {"started": "2026-11-30T23:00:00+01:00", "status": "ok"}
    assert not mu.is_due(dt.datetime(2026, 12, 1, 17, 14, tzinfo=dt.UTC), night)
    sat = dt.datetime(2026, 12, 5, 17, 15, tzinfo=dt.UTC)     # every day, weekends too
    assert mu.is_due(sat, None)
    nxt = mu.next_scheduled(sat)                                       # the evening slot
    assert (nxt.day, nxt.hour, nxt.minute) == (5, 22, 45) and nxt.tzinfo == ROME
    nxt = mu.next_scheduled(nxt)
    assert nxt.weekday() == 6 and nxt.day == 6 and nxt.hour == 18 and nxt.tzinfo == ROME
    assert mu.next_scheduled(dt.datetime(2026, 12, 1, 10, 0, tzinfo=ROME)).hour == 18
    assert mu.next_scheduled(dt.datetime(2026, 12, 1, 18, 30, tzinfo=ROME)).hour == 22
    assert mu.next_scheduled(dt.datetime(2026, 12, 1, 23, 0, tzinfo=ROME)).day == 2


def test_update_is_incremental_idempotent_and_reports(yahoo):
    full = yahoo.data["AAPL"]
    yahoo.data["AAPL"] = full.iloc[:-3]
    cs.get_data("AAPL", now=pd.Timestamp(str(full.index[-4].date()) + " 23:00"))
    yahoo.data["AAPL"] = full
    s = mu.update(["AAPL", "MSFT"], sleep=lambda x: None)
    assert s["status"] == "ok" and set(s["updated"]) == {"AAPL", "MSFT"}
    df = cs.load_cache("AAPL")[0]
    assert df.index.is_unique and df.index.max() == full.index.max()
    yahoo.calls.clear()
    s2 = mu.update(["AAPL", "MSFT"], sleep=lambda x: None)               # again: nothing new
    assert s2["unchanged"] == ["AAPL", "MSFT"] and not s2["updated"]
    assert cs.load_cache("AAPL")[0].equals(df)


def test_failures_retry_with_backoff_and_keep_the_last_valid_data(yahoo, monkeypatch):
    cs.get_data("AAPL")
    before = cs.load_cache("AAPL")[0]
    waits = []

    def boom(*a, **k):
        raise ConnectionError("network down")
    monkeypatch.setattr(cs, "get_data", boom)
    monkeypatch.setattr(cs, "_jitter", lambda: 0.0)          # jitter: tested separately
    s = mu.update(["AAPL"], retries=3, backoff=2.0, pause=0, sleep=waits.append)
    assert waits == [2.0, 4.0]
    assert s["status"] == "failed" and "network down" in s["failed"]["AAPL"]
    assert cs.load_cache("AAPL")[0].equals(before)                       # untouched


def test_status_keeps_the_last_success(tmp_path):
    ok = {"status": "ok", "finished": "2026-12-01T16:05:00+01:00", "updated": [],
          "unchanged": [], "failed": {}}
    mu.write_status(ok, tmp_path)
    bad = {**ok, "status": "failed", "finished": "2026-12-02T16:05:00+01:00",
           "failed": {"X": "down"}}
    path = mu.write_status(bad, tmp_path)
    s = mu.read_status(path)
    assert s["status"] == "failed" and s["last_success"] == ok["finished"]
    assert not list(tmp_path.glob("*.tmp"))


def test_update_script_waits_for_the_run_hour(monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "update_seed", Path(__file__).resolve().parents[1] / "tools" / "update_seed.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mu, "is_due", lambda now=None, status=None: False)
    called = []
    monkeypatch.setattr(mu, "update", lambda *a, **k: called.append(1))
    assert mod.main([]) == 0 and not called


def test_cache_tab_monitor_and_update_button(yahoo, monkeypatch):
    from data import indices
    monkeypatch.setattr(indices, "core_tickers", lambda: ["AAPL", "MSFT"])
    monkeypatch.setattr(mu, "PAUSE_S", 0)
    cs.get_data("AAPL")
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "ohlcv_app.py"),
                           default_timeout=180)
    at.run()
    at.session_state["cache_mon_open"] = True                     # lazy expander: open it
    open_tab(at, "Cache")
    labels = [m.label for m in at.metric]
    assert "Next scheduled update (Rome)" in labels and "Last successful update (Rome)" in labels
    at.button(key="btn_market_update").click().run()
    assert not at.exception
    assert mu.read_status(ws.folder() / mu.STATUS_NAME)["status"] == "ok"
    assert "MSFT" in cs.cached_tickers()


def test_a_persistent_rate_limit_stops_the_run(yahoo, monkeypatch):
    calls = []

    def limited(t, **k):
        calls.append(t)
        cs.LAST_ERRORS[t] = ("rate_limited", "Too Many Requests")
        return None, "rate_limited"
    monkeypatch.setattr(cs, "get_data", limited)
    s = mu.update(["AAPL", "MSFT", "KO"], retries=1, pause=0, sleep=lambda x: None)
    assert calls == ["AAPL"]
    assert s["failed"]["MSFT"].startswith("not attempted") and len(s["failed"]) == 3


def test_download_tab_stops_on_a_persistent_rate_limit(yahoo, monkeypatch):
    monkeypatch.setattr(cs, "_sleep", lambda s: None)
    import logging

    def limited(ticker, *a, **k):
        logging.getLogger("yfinance").error(f"['{ticker}']: YFRateLimitError('Too Many Requests')")
        return pd.DataFrame()
    monkeypatch.setattr(cs.yf, "download", limited)
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "ohlcv_app.py"),
                           default_timeout=180)
    at.run()
    at.text_area(key="multi_text").set_value("AAPL, MSFT, KO")
    at.button(key="btn_single").click().run()
    assert not at.exception
    failed = dict(at.session_state["single_failed"])
    assert "rate limit" in failed["AAPL"].lower() and failed["KO"].startswith("not attempted")


def test_due_after_18_15_rome_once_per_day_despite_delays():
    late = dt.datetime(2026, 12, 1, 19, 40, tzinfo=dt.UTC)      # 20:40 CET, delayed
    assert mu.is_due(late, None)
    done = {"started": "2026-12-01T18:20:00+01:00", "status": "partial"}
    assert not mu.is_due(late, done)                                     # once a day
    assert mu.is_due(late, {**done, "status": "failed"})                 # retried after a failure
    night = {"started": "2026-06-30T23:00:00+02:00", "status": "ok"}
    assert not mu.is_due(dt.datetime(2026, 7, 1, 16, 14, tzinfo=dt.UTC), night)
    assert mu.is_due(dt.datetime(2026, 7, 1, 16, 15, tzinfo=dt.UTC), night)  # CEST


def test_evening_slot_after_the_new_york_close():
    """The 18:15 Rome run cannot have the New York session of the day (closes
    at 22:30 Rome): a second slot at 22:45 runs once more, in CET and CEST."""
    afternoon = {"started": "2026-12-07T18:20:00+01:00", "status": "ok"}
    assert not mu.is_due(dt.datetime(2026, 12, 7, 21, 23, tzinfo=dt.UTC), afternoon)
    for evening in (dt.datetime(2026, 12, 7, 21, 53, tzinfo=dt.UTC),   # 22:53 CET
                    dt.datetime(2026, 7, 7, 20, 53, tzinfo=dt.UTC)):   # 22:53 CEST
        done = {**afternoon, "started": evening.replace(hour=17).isoformat()}
        assert mu.is_due(evening, done)                                  # second slot
        assert not mu.is_due(evening, {"started": evening.isoformat(), "status": "ok"})
    for t in ("EURUSD=X", "^IRX"):                                       # New York close
        assert cs.expected_last_session(t, pd.Timestamp("2026-12-07 21:45", tz="UTC")) ==             pd.Timestamp("2026-12-07")


def test_on_a_european_holiday_closed_markets_are_not_requested(yahoo, monkeypatch):
    """Evening run of 24 December 2026: no session in Milan and Frankfurt (they were
    requested, and stale from the next morning), a short one in London."""
    held = pd.Timestamp("2026-12-23 23:00", tz="UTC")
    for t in ("ENI.MI", "SAP.DE", "AZN.L"):
        yahoo.data[t] = make_history("2020-01-01", "2026-12-23")
        cs.get_data(t, now=held, extras=True)
    yahoo.calls.clear()
    now, real = pd.Timestamp("2026-12-24 21:45", tz="UTC"), cs._utc              # 22:45 in Rome
    monkeypatch.setattr(cs, "_utc", lambda n=None: real(now if n is None else n))
    s = mu.update(["ENI.MI", "SAP.DE", "AZN.L"], sleep=lambda x: None)
    assert s["market_closed"] == ["ENI.MI", "SAP.DE"] and s["awaiting"] == ["AZN.L"]
    assert {t for t, _ in yahoo.calls} == {"AZN.L"} and s["status"] == "ok"
    now = pd.Timestamp("2026-12-28 09:00", tz="UTC")       # Monday: open, not closed yet
    last = pd.Timestamp("2026-12-23")
    assert mu.classify("ENI.MI", last, last) == "up_to_date"


def test_failed_download_with_cached_fallback_is_a_failure(yahoo, monkeypatch):
    cs.get_data("AAPL")
    real = cs.get_data

    def fallback(t, **k):                     # the download fails, old data returned
        df, _ = real(t)
        cs.LAST_ERRORS[t] = ("error", "timeout")
        return df, "cache"
    monkeypatch.setattr(cs, "get_data", fallback)
    s = mu.update(["AAPL"], retries=2, pause=0, sleep=lambda x: None)
    assert s["failed"] == {"AAPL": "timeout"} and not s["unchanged"] and s["status"] == "failed"


def test_bulk_catalog_prices_skip_redundant_info_calls(yahoo, monkeypatch):
    def unexpected(ticker):
        raise AssertionError(f'Unnecessary metadata fetch for {ticker}')

    monkeypatch.setattr(cs, 'fetch_info', unexpected)
    status = mu.update(['AAPL', 'MSFT'], retries=1)
    assert not status['failed']
    for ticker in ('AAPL', 'MSFT'):
        assert cs.asset_info(ticker)['currency'] == 'USD'
        assert cs.load_cache(ticker)[0] is not None
