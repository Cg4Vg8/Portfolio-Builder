"""Regression tests of the integrity audit (2026-12-08): corporate actions and
historical corrections, special dividends, FX coverage, ticker migrations of
my index memberships, workspace ownership in worker threads, the update lock."""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import make_history
from streamlit.testing.v1 import AppTest
from test_workspace_isolation import Users

from data import cache_store as cs


@pytest.fixture
def users(monkeypatch):
    return Users(monkeypatch)


@pytest.fixture
def app(yahoo):
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "ohlcv_app.py"),
                           default_timeout=180)
    at.run()
    assert not at.exception
    return at


def _behind(yahoo, ticker, n=3):
    """Cache `ticker` n sessions behind Yahoo's history."""
    full = yahoo.data[ticker]
    yahoo.data[ticker] = full.iloc[:-n]
    cs.get_data(ticker, extras=True)
    yahoo.data[ticker] = full
    m = cs._read_meta(ticker)
    m.pop("empty_check", None)
    cs._update_meta(ticker, {"empty_check": None})
    return full


# --- corporate actions -------------------------------------------------------------------
def test_a_historical_correction_before_the_last_day_is_detected(yahoo):
    full = _behind(yahoo, "AAPL")
    fixed = full.copy()
    day = full.index[-6]                                   # last cached day unchanged
    fixed.loc[day, ["Close", "Adj Close"]] *= 1.02
    yahoo.data["AAPL"] = fixed
    df, src = cs.get_data("AAPL")
    assert src == "redownloaded"
    assert df.loc[day, "Close"] == pytest.approx(fixed.loc[day, "Close"])


def test_a_failed_replacement_never_mixes_adjustment_bases(yahoo, monkeypatch):
    full = _behind(yahoo, "AAPL")
    before = cs.load_cache("AAPL")[0]
    split = full.copy()
    split[["Open", "High", "Low", "Close", "Adj Close"]] /= 4          # 4:1 split
    yahoo.data["AAPL"] = split
    real = cs.yf.download

    def no_full_history(ticker, start=None, period=None, **kw):
        if start is None:                                  # the full re-download fails
            logging.getLogger("yfinance").error("Timeout")
            return pd.DataFrame()
        return real(ticker, start=start, period=period, **kw)
    monkeypatch.setattr(cs.yf, "download", no_full_history)
    df, src = cs.get_data("AAPL")
    assert src == "adjustment_pending"
    stored = cs.load_cache("AAPL")[0]
    pd.testing.assert_frame_equal(stored, before)          # nothing appended
    assert df["Close"].pct_change().abs().max() < 0.5      # no artificial 75% drop
    assert cs.fetch_error("AAPL")[0] == "adjustment_pending"
    assert cs._read_meta("AAPL").get("adjustment_pending")
    from data import market_update as mu
    st = mu.update(["AAPL"], retries=1, sleep=lambda s: None, pause=0)
    assert "AAPL" in st["failed"] and st["status"] == "failed"
    monkeypatch.setattr(cs.yf, "download", real)           # provider back: reconciled
    _df, src = cs.get_data("AAPL")
    assert src == "redownloaded" and "adjustment_pending" not in cs._read_meta("AAPL")


def test_a_truncated_replacement_is_rejected(yahoo):
    full = _behind(yahoo, "AAPL")
    before = cs.load_cache("AAPL")[0]
    short = full.iloc[-300:].copy()                        # Yahoo answers 300 rows only
    short[["Open", "High", "Low", "Close", "Adj Close"]] /= 2
    yahoo.data["AAPL"] = short
    _df, src = cs.get_data("AAPL")
    assert src == "adjustment_pending"
    pd.testing.assert_frame_equal(cs.load_cache("AAPL")[0], before)


def test_large_special_dividends_are_kept_and_unit_errors_dropped():
    df = make_history("2020-01-01", "2020-12-31", base=50.0,
                      dividends={"2020-04-01": 1.0})
    df = cs._clean_frame(df)
    p = df["Close"].shift(1)
    special = df.index[150]
    df.loc[special, "Dividends"] = 0.6 * p[special]       # 60% special dividend
    df["Adj Close"] = cs.recompute_adj_close(df)
    kept, ignored = cs.sanitize_extras(df)
    assert not ignored and kept.loc[special, "Dividends"] == pytest.approx(0.6 * p[special])
    lire = df.copy()
    lire.loc[df.index[200], "Dividends"] = 1936.27 * p[df.index[200]]   # lire, not euro
    fixed, ignored = cs.sanitize_extras(lire)
    assert [x["date"] for x in ignored] == [str(df.index[200].date())]
    assert (fixed["Adj Close"] > 0).all()
    assert fixed.loc[special, "Dividends"] > 0                         # the real one stays


# --- FX coverage --------------------------------------------------------------------------
def test_fx_direct_series_without_coverage_does_not_hide_the_inverse():
    from engine import fx
    rates = {"USDEUR=X": pd.Series([1.20], index=pd.to_datetime(["2020-01-01"])),
             "EURUSD=X": pd.Series([0.80], index=pd.to_datetime(["2025-01-01"]))}
    s, how = fx.resolve_rate("USD", "EUR", rates.get,
                             dates=pd.DatetimeIndex(["2025-01-01"]))
    assert how == "1/EURUSD=X" and s.iloc[0] == pytest.approx(1.25)


def test_fx_prefers_the_direct_path_when_it_covers_and_never_mixes_paths():
    from engine import fx
    idx = pd.bdate_range("2024-01-01", periods=20)
    calls = []

    def load(sym):
        calls.append(sym)
        return {"USDEUR=X": pd.Series(0.9, index=idx),
                "EURUSD=X": pd.Series(1 / 0.8, index=idx)}.get(sym)
    s, how = fx.resolve_rate("USD", "EUR", load, dates=idx)
    assert how == "USDEUR=X" and np.allclose(s, 0.9)
    assert calls == ["USDEUR=X"]                     # the inverse is not even loaded
    # no backward fill: dates before the rate's first value stay missing
    early = pd.DatetimeIndex(["2023-12-01"]).append(idx[:2])
    s, _ = fx.resolve_rate("USD", "EUR", load, dates=early)
    assert np.isnan(s.iloc[0]) and s.iloc[1:].notna().all()
    assert fx.resolve_rate("EUR", "EUR", load, dates=idx)[1] == "1"


def test_fx_cross_rate_used_when_no_direct_or_inverse_covers():
    from engine import fx
    idx = pd.bdate_range("2025-01-01", periods=5)
    rates = {"CHFEUR=X": pd.Series([1.0], index=pd.to_datetime(["2010-01-01"])),
             "CHFUSD=X": pd.Series(1.1, index=idx), "USDEUR=X": pd.Series(0.9, index=idx)}
    s, how = fx.resolve_rate("CHF", "EUR", rates.get, dates=idx)
    assert how == "CHFUSD=X × USDEUR=X" and np.allclose(s, 0.99)


# --- ticker migrations --------------------------------------------------------------------
def test_core_import_migration_moves_my_index_memberships_too():
    import os

    from data import index_groups as ig
    from data import workspace as ws
    gid = ig.save_group("World ETFs", "EXS1.DE")           # before the legacy file exists
    df = make_history("2020-01-01", "2024-12-31", base=77.0)
    cs.save_imported("LEGACY", df)
    for src, dst in zip(cs._private_paths("LEGACY"), cs._private_paths("EXS1.DE"),
                        strict=True):
        os.replace(src, dst)
    cs._LAYER_MEMO.clear()
    ig.set_members("EXS1.DE", [gid])
    ws.set_labels("EXS1.DE", {"name": "EXS1.DE"})          # a label equal to the symbol
    assert cs.migrate_core_imports() == {"EXS1.DE": "EXS1.DE-CSV"}
    assert ws.load()["members"] == {"EXS1.DE-CSV": [gid]}
    assert ws.labels("EXS1.DE-CSV") == {"name": "EXS1.DE"}  # free text untouched
    assert ig.custom_groups()[gid]["benchmark"] == "EXS1.DE"   # the public core ETF


# --- workspace ownership in worker threads ------------------------------------------------
def test_a_worker_thread_never_falls_back_to_another_workspace(monkeypatch):
    import threading

    from data import workspace as ws
    monkeypatch.delenv("OHLCV_USER_SPACE")
    out = {}

    def unbound():
        try:
            out["unbound"] = ws.space()
        except RuntimeError as e:
            out["unbound"] = str(e)

    def bound():
        with ws.bound("s_" + "a" * 24):
            ws.add_assets(["AAPL"])
            out["bound"] = (ws.space(), set(ws.assets()))
    for fn in (unbound, bound):
        t = threading.Thread(target=fn)
        t.start()
        t.join()
    assert "no workspace bound" in out["unbound"]
    assert out["bound"] == ("s_" + "a" * 24, {"AAPL"})
    assert ws.space() == "local" and "AAPL" not in ws.assets()     # main thread: CLI
    with pytest.raises(ValueError), ws.bound("../x"):
        pass


def test_add_assets_reads_the_workspace_once(monkeypatch):
    from data import workspace as ws
    ws.add_assets(["A", "B", "C"])
    calls = []
    real = ws.assets
    monkeypatch.setattr(ws, "assets", lambda: calls.append(1) or real())
    ws.add_assets([f"T{i}" for i in range(50)] + ["A"])
    ws.add_assets(["A", "B"])                                       # no change: no write
    assert len(calls) == 2


def _update_seed_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "update_seed", Path(__file__).resolve().parents[1] / "tools" / "update_seed.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_an_abandoned_update_lock_never_blocks_later_runs(tmp_path, monkeypatch):
    import threading

    from data import market_update as mu
    from data import workspace as ws
    mod = _update_seed_module()
    monkeypatch.setattr(mod, "SEED", tmp_path)
    ran = []
    monkeypatch.setattr(mu, "tickers_to_update", lambda *a, **k: [])
    monkeypatch.setattr(mu, "update", lambda *a, **k: ran.append(1) or {
        "status": "ok", "failed": {}, "duration_s": 0, **{k: [] for k in mu.OUTCOMES if k != "failed"}})
    monkeypatch.setattr(mu, "write_status", lambda *a, **k: None)
    # Leftovers of a killed run: the old marker file and an unlocked lock file.
    (tmp_path / "_update.lock").write_text("")
    with ws.locked(tmp_path / "_update"):
        pass
    assert mod.main(["--now"]) == 0 and ran == [1]
    # A run that is really in progress (lock held elsewhere) is respected.
    held, done = threading.Event(), threading.Event()

    def holder():
        with ws.locked(tmp_path / "_update"):
            held.set()
            done.wait(10)
    t = threading.Thread(target=holder)
    t.start()
    held.wait(10)
    try:
        assert mod.main(["--now"]) == 0 and ran == [1]
    finally:
        done.set()
        t.join()
    assert mod.main(["--now"]) == 0 and ran == [1, 1]


def test_the_first_slot_follows_the_european_close_and_preflight_is_dependency_free():
    import datetime as dt
    import subprocess
    import sys

    from data import market_update as mu
    from data import update_schedule as rs
    root = Path(__file__).resolve().parents[1]
    # At the first slot today's European session is already expected ...
    for t in ("MIBA.MI", "SXR8.DE", "^FTSE"):
        for day in (dt.datetime(2026, 1, 14), dt.datetime(2026, 7, 15)):   # CET, CEST
            slot = dt.datetime.combine(day.date(), rs.RUN_SLOTS[0], rs.ROME)
            assert cs.expected_last_session(t, slot) == pd.Timestamp(day.date()), (t, day)
    assert mu.is_due is rs.is_due
    # ... and the preflight imports no heavy dependency.
    code = ("import sys, runpy; runpy.run_path(r'%s', run_name='due')['main']([]);"
            "print(sorted(m for m in sys.modules if m.split('.')[0] in "
            "('pandas','numpy','yfinance','streamlit') or m == 'data.cache_store'))" % (root / "tools" / "due.py"))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         timeout=60, check=False)
    assert out.returncode == 0, out.stderr
    lines = out.stdout.split()
    assert lines[0] in ("due=true", "due=false") and out.stdout.strip().endswith("[]")


def test_valid_cached_data_makes_no_request_and_no_metadata_write(yahoo, monkeypatch):
    """Cache-first: data that is already current is served without contacting
    the provider (prices or company info, even with incomplete info) and
    without rewriting its metadata file."""
    monkeypatch.setattr(cs, "fetch_info", lambda t: {})            # incomplete info
    cs.get_data("AAPL")
    js = cs._read_paths("AAPL")[1]
    before = (js.stat().st_mtime_ns, js.read_bytes())
    info_calls = []
    monkeypatch.setattr(cs, "fetch_info", lambda t: info_calls.append(t) or {})
    yahoo.calls.clear()
    for _ in range(3):
        df, src = cs.get_data("AAPL")
        assert src == "cache" and not df.empty
    assert yahoo.calls == [] and info_calls == []
    assert (js.stat().st_mtime_ns, js.read_bytes()) == before
    # A history that needs an update retries the incomplete info with it.
    _behind(yahoo, "AAPL")                       # (a full download asks for info itself)
    info_calls.clear()
    df, src = cs.get_data("AAPL")
    assert src == "updated" and info_calls == ["AAPL"]


# --- download engine ---------------------------------------------------------------------
def _slow(yahoo, monkeypatch, delay=0.3):
    import threading
    import time as _t
    real = yahoo.download
    live = {"now": 0, "max": 0}
    lock = threading.Lock()

    def slow(ticker, **kw):
        with lock:
            live["now"] += 1
            live["max"] = max(live["max"], live["now"])
        try:
            _t.sleep(delay)
            return real(ticker, **kw)
        finally:
            with lock:
                live["now"] -= 1
    monkeypatch.setattr(cs.yf, "download", slow)
    return live


def test_the_engine_downloads_concurrently_in_order_with_one_workspace_write(yahoo, monkeypatch):
    import time as _t

    from data import workspace as ws
    names = [f"T{i}" for i in range(9)]
    for i, t in enumerate(names):
        yahoo.data[t] = yahoo.data["AAPL"].iloc[-300:].copy()
    live = _slow(yahoo, monkeypatch)
    writes = []
    real_add = ws.add_assets
    monkeypatch.setattr(ws, "add_assets", lambda ts: (writes.append(list(ts)), real_add(ts))[1])
    cs.stats_reset()
    t0 = _t.perf_counter()
    results, job = cs.fetch_many(names, workers=4)
    took = _t.perf_counter() - t0
    assert [r.ticker for r in results] == names and all(r.ok for r in results)
    assert 1 < live["max"] <= 4                                   # bounded concurrency
    assert took < 0.3 * len(names) * 0.75                         # faster than serial
    assert writes == [names]                                      # one workspace write
    assert set(names) <= set(ws.assets())
    assert job.stats["yahoo_calls"] >= len(names)                 # per-job counters ...
    assert cs.STATS["yahoo_calls"] == 0                           # ... not the module's


def test_job_errors_stay_in_their_job_and_thread(yahoo, monkeypatch):
    _slow(yahoo, monkeypatch, delay=0.05)
    cs.LAST_ERRORS.clear()
    mixed = ["AAPL", "NOPE1", "MSFT", "NOPE2", "ACWI", "NOPE3"]
    results, job = cs.fetch_many(mixed, workers=4, attempts=1)
    by = {r.ticker: r for r in results}
    for t in ("AAPL", "MSFT", "ACWI"):
        assert by[t].ok and by[t].error is None, by[t]
    for t in ("NOPE1", "NOPE2", "NOPE3"):
        assert not by[t].ok and by[t].error[0] == "not_found"
        assert t in by[t].error[1]                     # its own yfinance message only
    assert set(job.errors) == {"NOPE1", "NOPE2", "NOPE3"}
    assert cs.LAST_ERRORS == {}                        # nothing leaks to the module state


def test_backoff_has_bounded_jitter(yahoo, monkeypatch):
    waits = []
    monkeypatch.setattr(cs, "get_data", lambda *a, **k: (_ for _ in ()).throw(OSError("down")))
    results, _ = cs.fetch_many(["AAPL"], attempts=3, backoff=2.0, sleep=waits.append)
    assert results[0].error[0] == "error" and len(waits) == 2
    assert 2.0 <= waits[0] <= 2.5 and 4.0 <= waits[1] <= 5.0


def test_not_found_is_not_retried(yahoo):
    waits = []
    results, _ = cs.fetch_many(["NOPE"], attempts=3, sleep=waits.append)
    assert results[0].error[0] == "not_found" and waits == []
    assert yahoo.calls.count(("NOPE", "full")) == 1


# --- sessions, exports, tables -----------------------------------------------------------
def test_an_active_reading_session_is_not_pruned(users):
    import datetime as dt
    import os
    import time as _t

    from data import watchlists as wl
    from data import workspace as ws
    users.anon("A")
    wl.save("mine", [])
    old = _t.time() - 10 * 86400                      # nothing written for 10 days ...
    for p in [ws.folder(), *ws.folder().rglob("*")]:
        os.utime(p, (old, old))
    assert ws.touch_activity()                        # ... but the session is in use
    assert not ws.touch_activity()                    # at most once an hour
    assert ws.prune_anonymous() == 0 and wl.names() == ["mine"]
    future = dt.datetime.now().timestamp() + 10 * 86400
    assert ws.prune_anonymous(now=future) == 1        # unused for 10 days: pruned


def test_touching_activity_never_creates_a_private_folder(users):
    from data import workspace as ws
    users.anon("B")
    assert not ws.folder().exists()
    assert ws.touch_activity() is False and not ws.folder().exists()


def test_export_version_changes_when_prices_are_rewritten_with_the_same_dates(yahoo):
    from app import tab_cache
    cs.get_data("AAPL")
    v1 = tab_cache.data_version(["AAPL"])
    df, meta = cs.load_cache("AAPL")
    df.loc[df.index[-5], "Close"] *= 1.01             # a correction, same last date
    cs.save_cache("AAPL", df, meta)
    assert tab_cache.data_version(["AAPL"]) != v1


def test_autofit_measures_a_bounded_sample():
    from app import ui
    df = pd.DataFrame({"T": ["x"] * 50_000 + ["a much longer value"], "N": [None] * 50_001})
    cfg = ui.autofit_columns(df, index=False)
    assert cfg["T"].get("width") == len("a much longer value") * 8 + 32   # in the tail


def test_a_backup_restore_decodes_the_histories_once_and_keeps_the_import_time(users, monkeypatch):
    from data import backup
    users.anon("C")
    hist = make_history("2020-01-02", "2021-06-30", base=10.0)[["Open", "High", "Low", "Close", "Volume"]]
    cs.save_imported("MYCSV", hist, imported_at="2021-07-01 09:00:00")
    raw = backup.export_zip()
    users.anon("D")
    cfg, files = backup.parse(raw, "b.zip")
    calls = []
    real = backup._imported_frames
    monkeypatch.setattr(backup, "_imported_frames", lambda f: calls.append(1) or real(f))
    rep = backup.restore(cfg, files)
    assert rep["imported"] == ["MYCSV"] and calls == []          # not decoded again
    assert cs._read_meta_ro("MYCSV")["last_checked"] == "2021-07-01 09:00:00"
    assert np.allclose(cs.load_cache("MYCSV")[0]["Close"], hist["Close"])


# --- eligibility and registry --------------------------------------------------------------
def test_eligibility_requires_adjusted_close_and_fx_coverage(yahoo):
    from engine import frontier as fr
    cs.get_data("AAPL", extras=True)                       # USD, Adj Close
    cs.get_data("MSFT")                                    # no Adj Close requested
    end = cs.expected_last_session("AAPL")
    start = end - pd.DateOffset(years=3)
    st_ = fr.universe_status(["AAPL", "MSFT"], start, end, "EUR").set_index("Ticker")
    assert "Missing FX conversion" in st_.at["AAPL", "Reason"]      # no USD→EUR rate yet
    cs.get_data("EURUSD=X")
    eur = cs.load_cache("EURUSD=X")[0]
    cs.save_cache("EURUSD=X", eur[eur.index < end - pd.DateOffset(years=2)],
                  cs._read_meta("EURUSD=X"))                # stops two years early
    st_ = fr.universe_status(["AAPL"], start, end, "EUR").set_index("Ticker")
    assert st_.at["AAPL", "Status"] == "Excluded" and "covers only" in st_.at["AAPL", "Reason"]
    st_ = fr.universe_status(["AAPL", "MSFT"], start, end, "USD").set_index("Ticker")
    assert st_.at["AAPL", "Status"] == "Eligible"
    assert st_.at["MSFT", "Status"] == "Excluded" and "Adjusted Close" in st_.at["MSFT", "Reason"]


def test_the_registry_states_only_what_it_knows():
    from data import indices
    for d in indices.REGISTRY.values():
        assert (d.policy == "Accumulating") == ("(acc)" in d.benchmark_name.lower())
    dax = indices.REGISTRY["dax40"]
    text = indices.describe_listing(dax.benchmark, dax.benchmark_name,
                                    dax.benchmark_currency, dax.exposure)
    assert "Xetra" in text and "Germany exposure" in text and "not stated" in text
    assert indices.exchange_of("MIBA.MI") == "Borsa Italiana"


def test_use_adjusted_close_only_is_on_by_default_and_close_is_an_explicit_choice(yahoo):
    from engine import frontier as fr
    cs.get_data("AAPL", extras=True)
    cs.get_data("MSFT")                                    # Close only
    end = cs.expected_last_session("AAPL")
    start = end - pd.DateOffset(years=3)
    with pytest.raises(fr.DataError):
        fr.build_panel(["AAPL", "MSFT"], start, end, "USD")          # default: Adj Close only
    st_ = fr.universe_status(["MSFT"], start, end, "USD", adj_only=False).set_index("Ticker")
    assert st_.at["MSFT", "Status"] == "Eligible" and "dividends not included" in st_.at["MSFT", "Reason"]
    panel = fr.build_panel(["AAPL", "MSFT"], start, end, "USD", adj_only=False)
    assert panel.diagnostics["close_used"] == ["MSFT"]               # AAPL keeps Adj Close
    from app import tab_markowitz as opt
    front = fr.compute_frontier(*fr.estimate(panel.R), rf=.02)
    report = opt.saved_report({"panel": panel, "frontier": front, "rf_txt": "Custom", "inputs": {}},
                              front.gmv, "Minimum variance", 1000., None)
    assert report["price_column"] == "Mixed"
    assert report["price_columns"] == {"AAPL": "Adj Close", "MSFT": "Close"}
    assert any(fr.CLOSE_NOTE in n and "MSFT" in n for n in panel.notes)
    close = cs.load_column("MSFT", "Close")
    assert np.isclose(panel.prices["MSFT"].iloc[-1], close.loc[panel.prices.index[-1]])


def test_the_adjusted_close_toggle_exists_in_markowitz_and_black_litterman(app):
    from conftest import open_tab
    for t in ("AAPL", "MSFT"):                             # titles in my cache
        cs.get_data(t, extras=True)
    for tab, key in (("Markowitz", "mk_adj_only"), ("Black", "bl_adj_only")):
        open_tab(app, tab)
        box = app.checkbox(key=key)
        assert box.value is True and box.label == "Use Adjusted Close only"


def _crash_between_the_two_writes(monkeypatch, ticker, df, meta):
    """save_cache dies after the Parquet rename, before the JSON one."""
    real = cs._atomic_write

    def dying(path, fn):
        if str(path).endswith(".json"):
            raise OSError("simulated crash")
        return real(path, fn)
    monkeypatch.setattr(cs, "_atomic_write", dying)
    with pytest.raises(OSError):
        cs.save_cache(ticker, df, meta)
    monkeypatch.setattr(cs, "_atomic_write", real)


def test_a_crash_between_parquet_and_json_is_detected_with_the_same_row_count(yahoo, monkeypatch):
    cs.get_data("AAPL")
    df, meta = cs.load_cache("AAPL")
    old_digest = meta["digest"]
    df.loc[df.index[-1], "Close"] *= 1.05            # same rows, same dates, new data
    _crash_between_the_two_writes(monkeypatch, "AAPL", df, meta)
    pq, js = cs._paths("AAPL")[:2]
    assert json.loads(js.read_text())["digest"] == old_digest   # the JSON is the old one
    healed = cs._layer_meta(pq, js)
    assert healed["meta_rebuilt"] and healed["digest"] != old_digest
    assert healed["last_close"] == pytest.approx(float(df["Close"].iloc[-1]))
    assert "AAPL" in cs.storage_check(["AAPL"])["mismatch"]


def test_a_complete_write_carries_the_same_generation_in_both_files(yahoo):
    cs.get_data("AAPL")
    pq, js = cs._paths("AAPL")[:2]
    _rows, _cols, gen = cs._pq_summary(pq)
    meta = cs._layer_meta(pq, js)
    assert gen and meta["digest"] == gen and not meta.get("meta_rebuilt")
    assert "AAPL" not in cs.storage_check(["AAPL"])["mismatch"]


def test_exports_read_one_column_and_build_the_zip_one_instrument_at_a_time(yahoo, monkeypatch):
    import io as _io
    import zipfile as _zip

    from app import tab_cache
    for t in ("AAPL", "MSFT"):
        cs.get_data(t)
    expected = {t: cs.load_cache(t)[0] for t in ("AAPL", "MSFT")}
    full_reads = []
    real, real_load = cs.export_frame, cs.load_cache

    def counted(tk, extended=False):
        full_reads.append(tk)
        return real(tk, extended)
    monkeypatch.setattr(cs, "export_frame", counted)
    monkeypatch.setattr(cs, "load_cache", lambda *_a, **_k: pytest.fail("full read"))
    wide = tab_cache.export_payload(["AAPL", "MSFT"], "close", tab_cache.EXPORT_FORMATS[0])
    got = pd.read_csv(_io.BytesIO(wide["data"]), index_col=0, parse_dates=True)
    for t, df in expected.items():
        pd.testing.assert_series_equal(got[t], df["Close"], check_names=False,
                                       check_freq=False, check_index_type=False)
    assert not full_reads
    adj = tab_cache.export_payload(["AAPL"], "adj", tab_cache.EXPORT_FORMATS[0])
    assert adj["missing"] == ["AAPL"] and adj["data"] is None   # never Close for Adj Close
    monkeypatch.setattr(cs, "load_cache", real_load)
    z = tab_cache.export_payload(["AAPL", "MSFT", "NOPE"], "full", tab_cache.EXPORT_FORMATS[1])
    assert z["missing"] == ["NOPE"] and full_reads == ["AAPL", "MSFT"]
    with _zip.ZipFile(_io.BytesIO(z["data"])) as zf:
        assert sorted(zf.namelist()) == ["AAPL_ohlcv_adj_div.csv", "MSFT_ohlcv_adj_div.csv"]


def test_single_ui_downloads_run_as_their_own_job(yahoo):
    cs.stats_reset()
    cs.LAST_ERRORS.clear()
    with cs.own_job() as job:
        df, _ = cs.get_data("AAPL")
        bad, _ = cs.get_data("NOPE1")
    assert df is not None and not df.empty and (bad is None or bad.empty)
    assert job.stats["yahoo_calls"] >= 1 and "NOPE1" in job.errors
    assert cs.STATS["yahoo_calls"] == 0 and cs.LAST_ERRORS == {}   # shared state untouched
    assert cs._JOB.get() is None


def test_the_ui_wraps_its_single_downloads_in_a_job():
    import ast
    for name in ("engine/frontier.py", "app/tab_markowitz.py"):
        tree = ast.parse((Path(cs.__file__).parents[1] / name).read_text(encoding="utf-8"))
        parents = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and getattr(n.func, "attr", "") == "get_data"]
        assert calls, name
        for c in calls:
            node = c
            while node in parents and not isinstance(node, ast.With):
                node = parents[node]
            assert isinstance(node, ast.With) and "own_job" in ast.unparse(node.items[0]), name


def test_the_gmv_active_set_matches_an_independent_slsqp_solve():
    from engine import frontier as fr
    rng = np.random.default_rng(11)
    for n in (5, 40, 120):
        f = rng.normal(0, 0.01, (1000, 3))
        R = pd.DataFrame(f @ rng.normal(0.8, 0.3, (3, n)) + rng.normal(0.0003, 0.012, (1000, n)),
                         columns=[f"T{i}" for i in range(n)])
        mu, S = fr.estimate(R)
        g = fr.min_variance(mu, S)
        assert g.ok and g.certified and g.method == "active set (KKT)"
        x, _ok, _msg = fr._slsqp(S.to_numpy(), mu.to_numpy(), None, np.ones(n, bool), None)
        assert g.vol ** 2 <= float(x @ S.to_numpy() @ x) + 1e-12      # never worse
        assert abs(g.weights.sum() - 1) < 1e-9 and g.weights.min() >= 0


def test_eligibility_resolves_one_exchange_rate_per_currency(yahoo, monkeypatch):
    from engine import frontier as fr
    from engine import fx
    for t in ("AAPL", "MSFT", "ACWI", "EURUSD=X"):
        cs.get_data(t, extras=True)
    calls = []
    real = fx.resolve_rate

    def spy(*a, **k):
        calls.append(a[:2])
        return real(*a, **k)
    monkeypatch.setattr(fx, "resolve_rate", spy)
    st = fr.universe_status(["AAPL", "MSFT", "ACWI"], "2020-01-01", "2024-12-31", "EUR")
    assert calls.count(("USD", "EUR")) == 1, calls
    assert len(st) == 3


def test_adj_close_download_options_are_visible_and_on_by_default(app):
    assert app.checkbox(key="cat_ext").value is True              # Catalog: Add to my cache
    assert app.checkbox(key="single_ext").value is True           # Catalog: Load


def test_extend_and_full_history_follow_the_adj_close_option(yahoo, monkeypatch):
    from data import market_update as mu
    seen = []
    real = cs.fetch_many

    def spy(tickers, **kw):
        seen.append(kw.get("extras"))
        return real(tickers, **kw)
    monkeypatch.setattr(cs, "fetch_many", spy)
    mu.update(["AAPL"])
    mu.update(["MSFT"], extras=False)
    assert seen == [True, False]


# --- CSV import, save and backup restore share one rule -----------------------------------
def test_a_csv_with_infinite_prices_is_refused_before_saving(users):
    import io as _io

    from data import csv_import
    users.anon("E")
    good = make_history("2020-01-02", "2020-06-30", base=10.0)[["Open", "High", "Low", "Close",
                                                                "Volume"]]
    cs.save_imported("MYCSV", good)
    raw = b"Date,Close\n2020-01-02,100\n2020-01-03,inf\n"
    with pytest.raises(ValueError, match="infinite values in .*Close"):
        csv_import.import_history_csv(_io.BytesIO(raw))
    bad = pd.DataFrame({"Close": [100.0, np.inf]},
                       index=pd.to_datetime(["2020-01-02", "2020-01-03"]))
    with pytest.raises(ValueError, match="infinite"):
        cs.save_imported("MYCSV", bad)
    assert np.allclose(cs.load_cache("MYCSV")[0]["Close"], good["Close"])   # kept


def test_a_valid_import_exports_and_restores(users):
    import io as _io
    from pathlib import Path as _P

    from data import backup, csv_import
    users.anon("F")
    sample = _P(cs.__file__).parents[1] / "sample_csv"
    plain = csv_import.import_history_csv(open(sample / "vanguard500_ohlcv.csv", "rb"))
    extra = csv_import.import_history_csv(open(sample / "pimco_income_with_adj_div.csv", "rb"),
                                          has_adj=True, has_div=True)
    cs.save_imported("VAN-CSV", plain)
    cs.save_imported("PIM-CSV", extra)
    one = csv_import.import_history_csv(_io.BytesIO(b"Date,Close\n2020-01-02,100\n"
                                                    b"2020-01-03,\n2020-01-06,101\n"))
    assert list(one["Close"]) == [100.0, 101.0]               # a blank price is dropped
    raw = backup.export_zip()
    users.anon("G")
    cfg, files = backup.parse(raw, "b.zip")
    rep = backup.restore(cfg, files)
    assert sorted(rep["imported"]) == ["PIM-CSV", "VAN-CSV"]
    got = cs.load_cache("PIM-CSV")[0]
    assert {"Adj Close", "Dividends"} <= set(got.columns)
    assert np.allclose(got["Close"], extra["Close"])
