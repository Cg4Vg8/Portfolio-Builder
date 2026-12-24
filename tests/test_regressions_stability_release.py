"""Stability release: one regression test per confirmed bug (each failed on
commit 2a76765), plus the edge cases around it."""
import io as _io
import json
import multiprocessing as _mp
import os as _os
import sys as _sys
import threading
import zipfile as _zf

import numpy as np
import pandas as pd
import pytest

import risk
from data import backup, catalog, saved_portfolios
from data import cache_store as cs
from data import watchlists as wl
from data import workspace as ws
from engine import fx


def _pf(name, w=None):
    return {"name": name, "weights": w or {"AAPL": 0.6, "MSFT": 0.4},
            "objective": "max Sharpe", "expected_return": 0.1, "volatility": 0.2}


# --- P0-1 saved portfolios: a user name never becomes a file name ---------------------------
def test_a_portfolio_named_index_does_not_destroy_the_others():
    saved_portfolios.save_allocation("Alpha", _pf("Alpha"))
    saved_portfolios.save_allocation("index", _pf("index", {"SAP.DE": 1.0}))
    names = sorted(saved_portfolios.summary(s)["name"] for s in saved_portfolios.list_allocations())
    assert names == ["Alpha", "index"]
    for s in saved_portfolios.list_allocations():
        assert saved_portfolios.load_allocation(s)["name"] in ("Alpha", "index")


@pytest.mark.parametrize("name", ["Index", "INDEX.json", "../../etc/passwd", "con", "nul",
                                  "Portafoglio è €uro 🚀", "x" * 120, "a/b\\c", " spaced "])
def test_any_name_is_saved_listed_and_loaded(name):
    stem = saved_portfolios.save_allocation(name, _pf(name))
    assert saved_portfolios.load_allocation(stem)["name"] == name
    assert saved_portfolios.summary(stem)["name"] == name
    d = saved_portfolios.portfolios_dir()
    assert sorted(p.name for p in d.iterdir() if p.suffix == ".json") == sorted(
        [f"{stem}.json", saved_portfolios.INDEX])                                # inside the folder
    saved_portfolios.delete_allocation(stem)
    assert saved_portfolios.list_allocations() == []


def test_same_name_replaces_and_different_case_is_another_portfolio():
    a = saved_portfolios.save_allocation("Tech", _pf("Tech"))
    b = saved_portfolios.save_allocation("Tech", _pf("Tech", {"MSFT": 1.0}))
    assert a == b and saved_portfolios.load_allocation(a)["weights"] == {"MSFT": 1.0}
    c = saved_portfolios.save_allocation("tech", _pf("tech"))
    assert c != a and len(saved_portfolios.list_allocations()) == 2


def test_portfolios_of_earlier_versions_are_kept(private_space):
    d = private_space / "portfolios"
    d.mkdir(parents=True)
    (d / "Old_one.json").write_text(json.dumps(_pf("Old one")))          # slug stem
    # the collision of earlier versions: a portfolio stored as index.json
    (d / "index.json").write_text(json.dumps(_pf("index", {"SAP.DE": 1.0})))
    stems = saved_portfolios.list_allocations()
    names = sorted(saved_portfolios.summary(s)["name"] for s in stems)
    assert names == ["Old one", "index"]                                  # nothing lost
    assert saved_portfolios.load_allocation("Old_one")["name"] == "Old one"
    saved_portfolios.list_allocations()                                           # idempotent
    assert sorted(saved_portfolios.summary(s)["name"] for s in saved_portfolios.list_allocations()) == names


def test_invalid_portfolio_ids_are_refused():
    for bad in ("../x", "index", "a.b", "", "x" * 200):
        with pytest.raises(ValueError):
            saved_portfolios.load_allocation(bad)


# --- P0-2 restore never overwrites with Replace off ---------------------------------------
def _backup(**kw):
    cfg = {"schema": backup.SCHEMA, "version": backup.VERSION, "assets": {}, "labels": {},
           "watchlists": [], "portfolios": [], "settings": {}, "imported": []}
    cfg.update(kw)
    return json.dumps(cfg).encode()


def test_restore_gives_unique_names_and_overwrites_nothing():
    wl.save("Tech", ["AAPL"])
    wl.save("Tech (restored)", ["MSFT"])
    cfg, files = backup.parse(_backup(watchlists=[
        {"name": "Tech", "tickers": ["SAP.DE"]}, {"name": "TECH", "tickers": ["ENI.MI"]},
        {"name": "tech (Restored)", "tickers": ["UNI.MI"]}]))
    rep = backup.restore(cfg, files, replace=False)
    assert wl.load("Tech")["tickers"] == ["AAPL"]
    assert wl.load("Tech (restored)")["tickers"] == ["MSFT"]
    assert rep["watchlists"] == ["Tech (restored 2)", "TECH (restored 3)",
                                 "tech (Restored) (restored)"]
    assert wl.load("Tech (restored 2)")["tickers"] == ["SAP.DE"]
    assert wl.load("TECH (restored 3)")["tickers"] == ["ENI.MI"]
    assert len(wl.names()) == 5


def test_restore_keeps_portfolios_preferences_and_imports():
    saved_portfolios.save_allocation("Mine", _pf("Mine"))
    saved_portfolios.save_allocation("Mine (2)", _pf("Mine (2)", {"MSFT": 1.0}))
    ws.add_assets(["AAPL"], auto_update=False, coverage="20 years")
    cfg, files = backup.parse(_backup(
        portfolios=[_pf("mine", {"SAP.DE": 1.0})],
        assets={"AAPL": {"auto_update": True, "coverage": "1 year"}, "MSFT": {}}))
    rep = backup.restore(cfg, files, replace=False)
    by_name = {saved_portfolios.summary(s)["name"]: s for s in saved_portfolios.list_allocations()}
    assert saved_portfolios.load_allocation(by_name["Mine"])["weights"] == {"AAPL": 0.6, "MSFT": 0.4}
    assert saved_portfolios.load_allocation(by_name["Mine (2)"])["weights"] == {"MSFT": 1.0}
    assert rep["portfolios"] == ["mine (3)"]
    assert ws.assets()["AAPL"]["auto_update"] is False                    # kept
    assert ws.assets()["AAPL"]["coverage"] == "20 years"
    assert "MSFT" in ws.assets()


def test_replace_on_replaces_by_name():
    wl.save("Tech", ["AAPL"])
    cfg, files = backup.parse(_backup(watchlists=[{"name": "tech", "tickers": ["SAP.DE"]}]))
    backup.restore(cfg, files, replace=True)
    assert wl.names() == ["tech"] and wl.load("Tech")["tickers"] == ["SAP.DE"]


# --- P0-3 VaR / CVaR with losses of 100% or more --------------------------------------------
def _returns(vals, n=400, seed=3):
    r = pd.Series(np.random.default_rng(seed).normal(0.0004, 0.01, n),
                  index=pd.bdate_range("2020-01-01", periods=n))
    for i, v in vals.items():
        r.iloc[i] = v
    return r


def test_losses_beyond_100_percent_are_not_dropped_in_multi_day_windows():
    r = _returns({100: -1.4, 250: -0.999})
    v = risk.var_report(r, 0.99, 5, "historical", "overlapping")
    assert v.n_obs == len(r) - 4                                          # no window lost
    assert v.returns.min() <= -1.4 + 1e-12 and v.returns.min() > -1.5     # stops at insolvency
    assert v.cvar > 1.0 and v.var <= v.cvar
    assert any("negative net worth" in n for n in v.notes)


def test_total_loss_is_exactly_minus_100_percent():
    v = risk.var_report(_returns({50: -1.0}), 0.999, 10, "historical", "overlapping")
    w = v.returns
    assert (w >= -1.0 - 1e-12).all() and (w == -1.0).sum() == 10          # every window with it
    assert any("whole capital" in n for n in v.notes)


def test_insolvency_stops_the_compounding():
    # after a -150% day a +100% day must not "recover": the window is insolvent
    r = pd.Series([0.01, -1.5, 1.0, 0.5, 0.02], index=pd.bdate_range("2021-01-01", periods=5))
    x = risk.horizon_returns(r, 3)
    assert x.iloc[0] == pytest.approx(1.01 * -0.5 - 1)                    # stops at day 2
    assert x.iloc[1] == pytest.approx(-1.5)
    assert x.iloc[2] == pytest.approx(2.0 * 1.5 * 1.02 - 1)


def test_ordinary_results_are_unchanged():
    r = _returns({})
    old = np.exp(np.log1p(r).rolling(10).sum()).dropna() - 1.0
    new = risk.horizon_returns(r, 10)
    assert np.allclose(old.to_numpy(), new.to_numpy(), rtol=0, atol=1e-14)


@pytest.mark.parametrize("conf", [0.9, 0.95, 0.99])
@pytest.mark.parametrize("h", [1, 5, 21])
@pytest.mark.parametrize("method", ["historical", "parametric"])
def test_sign_convention_and_cvar_at_least_var(conf, h, method):
    v = risk.var_report(_returns({30: -0.3}), conf, h, method, "overlapping")
    assert v.var > 0 and v.cvar >= v.var - 1e-12
    assert v.threshold == pytest.approx(-v.var)


def test_short_and_leveraged_portfolios():
    # the portfolio is rebalanced daily: -60% a day for 2 days is (0.4 x 0.4) - 1 = -84%
    short = _returns({}, seed=1) * 0 - 0.6
    assert risk.var_report(short, 0.95, 2).var == pytest.approx(0.84)
    # a title gaining 160% in a day: 100% short loses 160%, and the 2-day window stops there
    jump = -1.0 * _returns({20: 1.6}, seed=1)
    v2 = risk.var_report(jump, 0.999, 2)
    assert -1.65 < v2.returns.min() < -1.55 and v2.cvar > 1.0              # (1 + r_prev)(-0.6) - 1
    lev = 3.0 * _returns({7: -0.4})                                       # 3x: -120% that day
    v = risk.var_report(lev, 0.999, 1)
    assert v.cvar == pytest.approx(1.2) and any("negative net worth" in n for n in v.notes)


def test_non_finite_and_short_samples_are_explicit():
    r = _returns({})
    r.iloc[5] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        risk.var_report(r, 0.95, 1)
    r2 = _returns({})
    r2.iloc[[3, 9]] = np.nan                                              # missing: dropped
    assert risk.var_report(r2, 0.95, 1).n_obs == len(r2) - 2
    with pytest.raises(ValueError, match="Not enough"):
        risk.var_report(r2.iloc[:1], 0.95, 1)
    with pytest.raises(ValueError, match="Not enough"):
        risk.var_report(r2.iloc[:8], 0.95, 10)


# --- P1-5 coverage: "In my cache" only if the requested history is there --------------------
def test_my_short_history_needs_more_for_a_longer_request(yahoo):
    cs.get_data("AAPL", start=cs.history_start("1 year"))
    for period, want in (("1 year", "In my cache"), ("20 years", "More history needed"),
                         ("Full history", "More history needed")):
        st = catalog.status_of("AAPL", {"AAPL"}, set(cs.shared_tickers()), set(),
                               cs.history_start(period))
        assert st == want, period
        assert catalog.needs_download("AAPL", st) == (want != "In my cache")


def test_full_history_already_downloaded_is_not_asked_again(yahoo):
    yahoo.data["NEW"] = yahoo.data["AAPL"].loc["2024-03-01":]            # a recent IPO
    cs.get_data("NEW", start=cs.FULL)
    for period in ("20 years", "Full history"):
        st = catalog.status_of("NEW", {"NEW"}, set(cs.shared_tickers()), set(),
                               cs.history_start(period))
        assert st == "In my cache", period                                # all it has
    yahoo.calls.clear()
    cs.get_data("NEW", start=cs.history_start("20 years"))
    assert not [c for c in yahoo.calls if c[1] == "full"]


def test_private_imports_are_their_own_status(yahoo):
    cs.save_imported("MYFUND", yahoo.data["AAPL"].loc["2023-01-01":])
    st = catalog.status_of("MYFUND", {"MYFUND"}, set(), set(), cs.history_start("20 years"))
    assert st == "Imported (private)" and not catalog.needs_download("MYFUND", st)


# --- P1-6 FX rates: numeric, finite, > 0, causal ----------------------------------------------
def test_invalid_rates_are_never_used():
    idx = pd.bdate_range("2024-01-01", periods=6)
    bad = pd.Series([0.9, 0.0, -0.9, np.inf, np.nan, 0.92], index=idx)
    got = fx.as_of(bad, idx)
    assert got.iloc[0] == 0.9 and got.iloc[5] == 0.92
    assert got.iloc[1:5].tolist() == [0.9] * 4                            # last valid, past
    inv, how = fx.resolve_rate("EUR", "USD", {"USDEUR=X": bad}.get)       # 1 / rate
    assert np.isfinite(inv.dropna()).all() and (inv.dropna() > 0).all()
    assert how == "1/USDEUR=X"


def test_no_backfill_and_no_silent_one():
    idx = pd.bdate_range("2024-01-01", periods=10)
    rate = pd.Series(1.1, index=idx[5:])
    px = pd.DataFrame({"US": 100.0}, index=idx)
    conv, info = fx.convert_prices(px, {"US": "USD"}, "EUR", {"USDEUR=X": rate}.get)
    assert conv["US"].iloc[:5].isna().all() and np.allclose(conv["US"].iloc[5:], 110.0)
    assert "5 dates without a rate" in info.loc["US", "Status"]
    _, info2 = fx.convert_prices(px, {"US": "USD"}, "EUR", lambda s: None)
    assert not bool(info2.loc["US", "In base"])


def test_duplicate_timestamps_keep_the_last_value():
    idx = pd.DatetimeIndex(["2024-01-02", "2024-01-02", "2024-01-03"])
    got = fx.as_of(pd.Series([1.0, 2.0, 3.0], index=idx),
                   pd.DatetimeIndex(["2024-01-02", "2024-01-03"]))
    assert got.tolist() == [2.0, 3.0]


# --- P1-7 concurrency: read-modify-write under one lock per user ----------------------------
def _parallel(fn, n=12):
    errs = []

    def run(i):
        try:
            fn(i)
        except Exception as e:                                               # noqa: BLE001
            errs.append(e)
    ts = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errs, errs


def test_concurrent_watchlist_additions_lose_nothing():
    wl.save("Shared", [])
    _parallel(lambda i: wl.add("Shared", [f"T{i:02d}"]))
    assert sorted(wl.load("Shared")["tickers"]) == sorted(f"T{i:02d}" for i in range(12))


def test_concurrent_creation_of_one_name_makes_one_watchlist():
    _parallel(lambda i: wl.add("Same", [f"X{i}"]))
    assert wl.names() == ["Same"] and len(wl.load("Same")["tickers"]) == 12


def test_concurrent_portfolio_saves_lose_nothing():
    _parallel(lambda i: saved_portfolios.save_allocation(f"P{i}", _pf(f"P{i}")))
    assert sorted(saved_portfolios.summary(s)["name"] for s in saved_portfolios.list_allocations()) == \
        sorted(f"P{i}" for i in range(12))


def test_concurrent_preference_updates_lose_nothing():
    _parallel(lambda i: ws.add_assets([f"T{i:02d}"], auto_update=bool(i % 2)))
    assert len(ws.assets()) == 12


# --- P1-4 restore: validate everything first, then one transaction -----------------------


@pytest.mark.parametrize("bad", [
    {"settings": {"mk_rf": float("nan")}}, {"settings": {"mk_base": "XYZ"}},
    {"settings": {"mk_hi": 900.0}}, {"settings": {"mk_short": "yes"}},
    {"settings": {"mk_start": "not a date"}}, {"settings": {"cat_cov": "99 years"}},
    {"settings": {"mk_limits_per": {"AAPL": [50, 10]}}},
    {"settings": {"mk_assets": ["../etc"]}},
    {"assets": {"AAPL": {"auto_update": "no"}}}, {"assets": {"AAPL": {"coverage": "x"}}},
    {"watchlists": [{"name": "", "tickers": []}]},
    {"watchlists": [{"name": "W", "tickers": ["bad ticker!"]}]},
    {"portfolios": [{"name": "P", "weights": {"AAPL": float("inf")}}]},
    {"imported": ["../x"]}, {"version": 99}])
def test_invalid_backups_are_refused_before_anything_is_written(bad):
    wl.save("Mine", ["AAPL"])
    kw = {"watchlists": [{"name": "New", "tickers": ["MSFT"]}]}
    kw.update({k: v for k, v in bad.items() if k != "version"})
    raw = _backup(**kw)
    if "version" in bad:
        raw = raw.replace(b'"version": 1', b'"version": 99')
    with pytest.raises(ValueError):
        backup.restore(*backup.parse(raw))
    assert wl.names() == ["Mine"]


def test_non_finite_json_numbers_are_refused():
    raw = _backup(settings={"mk_rf": 2.0}).replace(b"2.0", b"NaN")
    with pytest.raises(ValueError, match="non-finite"):
        backup.parse(raw)


def _zip(members):
    buf = _io.BytesIO()
    with _zf.ZipFile(buf, "w") as z:
        for name, data, attr in members:
            i = _zf.ZipInfo(name)
            i.external_attr = attr
            z.writestr(i, data)
    return buf.getvalue()


@pytest.mark.parametrize("members", [
    [("workspace.json", _backup(), 0), ("imported/X.parquet", b"x", 0o120777 << 16)],
    [("workspace.json", _backup(), 0), ("/etc/passwd", b"x", 0)],
    [("workspace.json", _backup(), 0), ("imported/../../x.json", b"{}", 0)],
    [("workspace.json", _backup(), 0), ("notes.txt", b"x", 0)],
    [("workspace.json", _backup(), 0), ("imported/X.json", b"[1]", 0)],
    [("workspace.json", _backup(), 0), ("imported/X.parquet", b"not parquet", 0)]])
def test_dangerous_or_corrupt_archives_are_refused(members):
    with pytest.raises(ValueError):
        backup.parse(_zip(members), "w.zip")


def test_duplicate_members_are_refused():
    with pytest.warns(UserWarning):                     # zipfile warns: duplicate name
        raw = _zip([("workspace.json", _backup(), 0), ("workspace.json", _backup(), 0)])
    with pytest.raises(ValueError, match="duplicate"):
        backup.parse(raw, "w.zip")


def test_imported_history_with_bad_values_is_refused():
    df = pd.DataFrame({"Close": [1.0, np.inf]}, index=pd.bdate_range("2024-01-01", periods=2))
    buf = _io.BytesIO()
    df.to_parquet(buf)
    with pytest.raises(ValueError, match="infinite"):
        backup.parse(_zip([("workspace.json", _backup(), 0),
                           ("imported/MYF.parquet", buf.getvalue(), 0)]), "w.zip")
    dup = pd.DataFrame({"Close": [1.0, 2.0]}, index=pd.DatetimeIndex(["2024-01-02"] * 2))
    buf = _io.BytesIO()
    dup.to_parquet(buf)
    with pytest.raises(ValueError, match="duplicate"):
        backup.parse(_zip([("workspace.json", _backup(), 0),
                           ("imported/MYF.parquet", buf.getvalue(), 0)]), "w.zip")


def test_an_error_during_restore_rolls_everything_back(monkeypatch):
    wl.save("Tech", ["AAPL"])
    saved_portfolios.save_allocation("Mine", _pf("Mine"))
    ws.add_assets(["AAPL"], auto_update=False)
    before = sorted((p.relative_to(ws.folder()).as_posix(), p.read_bytes())
                    for p in ws.folder().rglob("*") if p.is_file())

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(saved_portfolios, "import_portfolios", boom)             # after watchlists
    cfg, files = backup.parse(_backup(
        watchlists=[{"name": "New", "tickers": ["MSFT"]}], portfolios=[_pf("Other")],
        assets={"MSFT": {}}))
    with pytest.raises(OSError):
        backup.restore(cfg, files, replace=True)
    after = sorted((p.relative_to(ws.folder()).as_posix(), p.read_bytes())
                   for p in ws.folder().rglob("*") if p.is_file())
    assert after == before                                                # byte for byte
    assert wl.names() == ["Tech"] and "MSFT" not in ws.assets()


def test_a_restore_interrupted_by_a_crash_is_rolled_back_at_the_next_run():
    wl.save("Tech", ["AAPL"])
    with ws.user_lock():
        backup._snapshot()                                                # staged...
        wl.save("Half written", ["MSFT"])                                 # ...then a crash
    assert backup.recover() is True
    assert wl.names() == ["Tech"] and not (ws.folder() / ".restore").exists()
    assert backup.recover() is False                                      # idempotent


def test_an_incomplete_stage_is_discarded_without_touching_the_data():
    wl.save("Tech", ["AAPL"])
    (ws.folder() / ".restore" / "data").mkdir(parents=True)               # no COMPLETE mark
    assert backup.recover() is False
    assert wl.names() == ["Tech"] and not (ws.folder() / ".restore").exists()


def test_duplicates_inside_one_backup_get_unique_names_even_with_replace():
    wl.save("Tech", ["AAPL"])
    cfg, files = backup.parse(_backup(
        watchlists=[{"name": "tech", "tickers": ["MSFT"]}, {"name": "TECH", "tickers": ["KO"]}],
        portfolios=[_pf("P"), _pf("p", {"KO": 1.0})]))
    rep = backup.restore(cfg, files, replace=True)
    assert rep["watchlists"] == ["tech", "TECH (restored)"]
    assert rep["portfolios"] == ["P", "p (2)"]
    assert set(wl.names()) == {"tech", "TECH (restored)"}


def test_old_backups_still_restore():
    old = {"schema": backup.SCHEMA, "version": 1, "assets": {"AAPL": {"auto_update": True}},
           "watchlists": [{"name": "W", "tickers": ["AAPL"]}],
           "portfolios": [{"name": "P", "weights": {"AAPL": 1.0}}],
           "settings": {"mk_assets": ["AAPL"], "mk_base": "USD"}}       # no labels / imported
    rep = backup.restore(*backup.parse(json.dumps(old).encode()))
    assert rep["watchlists"] == ["W"] and rep["portfolios"] == ["P"]


# --- P1-7 the same user in several processes ------------------------------------------------
def _proc_add(users_dir, i, q):
    _os.environ["OHLCV_USERS_DIR"] = users_dir
    _os.environ["OHLCV_USER_SPACE"] = "test"
    try:
        from data import saved_portfolios as an
        from data import watchlists as w
        w.add("Shared", [f"P{i:02d}"])
        an.save_allocation(f"Proc {i}", {"weights": {"AAPL": 1.0}})
        q.put(None)
    except Exception as e:                                                # noqa: BLE001
        q.put(repr(e))


def test_processes_of_one_user_lose_no_update(private_space, monkeypatch):
    # spawn re-runs the parent's __main__ in each child: after an AppTest that is the
    # app script (its housekeeping would import the local install's old files)
    import types
    monkeypatch.setitem(_sys.modules, "__main__", types.ModuleType("__main__"))
    ctx = _mp.get_context("spawn")
    q = ctx.Queue()
    root = str(private_space.parent)
    _sys.path.insert(0, str(__import__("pathlib").Path(__file__).parents[1]))
    ps = [ctx.Process(target=_proc_add, args=(root, i, q)) for i in range(6)]
    for p in ps:
        p.start()
    errs = [q.get(timeout=120) for _ in ps]
    for p in ps:
        p.join(60)
    assert errs == [None] * 6
    assert sorted(wl.load("Shared")["tickers"]) == [f"P{i:02d}" for i in range(6)]
    assert sorted(saved_portfolios.summary(s)["name"] for s in saved_portfolios.list_allocations()) == \
        [f"Proc {i}" for i in range(6)]


def test_lock_is_reentrant_and_released():
    # The sidecar inode stays in place. The OS lock, not the file's existence,
    # represents ownership. Removing a live sidecar would split the lock.
    lock = ws.lock_file(ws.folder() / ".user")
    with ws.user_lock(), ws.user_lock():
        assert lock.exists()
    assert lock.exists()
    with ws.user_lock(timeout=0):
        pass


def test_old_idle_sidecar_can_be_acquired():
    lock = ws.lock_file(ws.folder() / ".user")
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.touch()
    old = __import__("time").time() - 600
    _os.utime(lock, (old, old))
    with ws.user_lock(timeout=1):
        pass


def test_one_download_per_ticker_when_two_sessions_ask_together(yahoo, monkeypatch):
    import time as _t
    real = yahoo.download

    def slow(*a, **k):
        _t.sleep(0.3)
        return real(*a, **k)
    monkeypatch.setattr(cs.yf, "download", slow)
    _parallel(lambda i: cs.get_data("AAPL", add=False), n=4)
    assert [c for c in yahoo.calls if c[0] == "AAPL"] == [("AAPL", "full")]


def test_restore_public_ticker_collision_keeps_existing_membership(monkeypatch):
    ws.add_assets(['AAPL'], auto_update=False, coverage='20 years')
    monkeypatch.setattr(cs,'private_tickers',list)
    monkeypatch.setattr(cs,'shared_tickers',lambda:['AAPL'])
    def must_not_save(*a, **k):
        pytest.fail('A private import must not shadow the existing public ticker')
    monkeypatch.setattr(cs,'save_imported',must_not_save)
    cfg={'assets':{},'labels':{'AAPL':{'name':'Private import'}},'watchlists':[],'imported':['AAPL']}
    # Isolate the merge policy, independent of Parquet serialization.
    result=backup._apply(cfg,{'AAPL':pd.DataFrame({'Close':[1.]})},[],False)
    assert result['skipped'] and not result['imported']
    assert ws.assets()['AAPL']['coverage']=='20 years'
    assert not ws.labels('AAPL')


def test_a_real_zip_import_never_shadows_a_public_asset_of_my_cache(yahoo):
    cs.get_data("AAPL")                                      # public, in my cache
    df = yahoo.data["AAPL"].loc["2024-01-01":, ["Close"]] * 2
    buf = _io.BytesIO()
    df.to_parquet(buf)
    raw = _zip([("workspace.json", _backup(labels={"AAPL": {"name": "Fake"}}), 0),
                ("imported/AAPL.parquet", buf.getvalue(), 0)])
    rep = backup.restore(*backup.parse(raw, "w.zip"))
    assert rep["imported"] == [] and not cs.is_private("AAPL")
    assert any("AAPL" in s for s in rep["skipped"])
    assert cs.asset_info("AAPL")["name"] != "Fake"           # its label not applied either
    rep2 = backup.restore(*backup.parse(raw, "w.zip"), replace=True)
    assert rep2["imported"] == ["AAPL"] and cs.is_private("AAPL")
