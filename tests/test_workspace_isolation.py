"""
Privacy, isolation and robustness of the per-user storage (workspace.py and
everything built on it), backup / restore, coverage choices, the scheduler and
the Streamlit selection bug of the Cache tab.

Users are simulated the way the app resolves them: a Streamlit session state
(anonymous: a random token kept in it) and, for a signed-in viewer, st.user's
e-mail. No network: the fake Yahoo of conftest.py.
"""
import datetime as dt
import io
import json
import threading
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from conftest import make_history, open_tab
from streamlit.testing.v1 import AppTest

from data import backup, saved_portfolios
from data import cache_store as cs
from data import market_update as mu
from data import watchlists as wl
from data import workspace as ws

APP = str(Path(__file__).resolve().parents[1] / "ohlcv_app.py")


class Users:
    """Switch the current user: anonymous sessions or signed-in e-mails."""

    def __init__(self, monkeypatch):
        monkeypatch.delenv("OHLCV_USER_SPACE", raising=False)
        self.state, self.email = None, None
        monkeypatch.setattr(ws, "_session", lambda: self.state)
        monkeypatch.setattr(ws, "_email", lambda: self.email)
        self.sessions = {}

    def anon(self, name):
        self.state = self.sessions.setdefault(name, {})
        self.email = None
        return ws.space()

    def signed_in(self, email):
        self.state = self.sessions.setdefault(email, {})
        self.email = email
        return ws.space()


@pytest.fixture
def users(monkeypatch):
    return Users(monkeypatch)


# --- who is who ------------------------------------------------------------------------
def test_two_anonymous_sessions_get_distinct_private_spaces(users, yahoo):
    a = users.anon("A")
    wl.save("Mine", ["AAPL"])
    cs.get_data("AAPL")
    b = users.anon("B")
    assert a != b and a.startswith("s_") and b.startswith("s_")
    assert wl.names() == [] and "AAPL" not in cs.cached_tickers()      # nothing of A
    assert users.anon("A") == a and wl.names() == ["Mine"]             # stable per session
    assert "AAPL" in cs.cached_tickers()


def test_two_signed_in_users_are_isolated_and_email_is_not_stored(users, yahoo):
    a = users.signed_in("alice@example.com")
    saved_portfolios.save_allocation("Alice pf", {"weights": {"AAPL": 1.0}})
    b = users.signed_in("bob@example.com")
    assert a != b and a.startswith("u_") and len(a) == 18
    assert saved_portfolios.list_allocations() == []
    assert users.signed_in("alice@example.com") == a                   # same user, same space
    assert [saved_portfolios.summary(s)["name"] for s in saved_portfolios.list_allocations()] == ["Alice pf"]
    stored = " ".join(p.name + p.read_text(errors="ignore")
                      for p in ws.root().rglob("*") if p.is_file())
    assert "alice" not in stored and "example.com" not in stored


def test_invalid_fixed_space_is_refused(monkeypatch):
    for bad in ("../x", "a/b", "", "x" * 65, "..", "a b"):
        monkeypatch.setenv("OHLCV_USER_SPACE", bad)
        if bad:
            with pytest.raises(ValueError):
                ws.folder()


def test_reading_never_creates_folders(users):
    users.anon("A")
    wl.names(), saved_portfolios.list_allocations(), ws.assets(), cs.private_tickers()
    # Lock sidecars are synchronization metadata, not private workspace data.
    assert not ws.folder().exists()
    assert not ws.root().exists() or all(p.name == ".locks" for p in ws.root().iterdir())


# --- shared public data: one copy, never deleted while someone uses it ------------------
def test_shared_history_is_stored_once_and_reused_without_download(users, yahoo):
    users.anon("A")
    cs.get_data("AAPL")
    n_calls = len(yahoo.calls)
    users.anon("B")
    df, _ = cs.get_data("AAPL")
    assert df is not None and len(yahoo.calls) == n_calls             # no new request
    assert len(list(cs.CACHE_DIR.glob("AAPL*.parquet"))) == 1          # one physical file
    assert "AAPL" in cs.cached_tickers()                               # now in B's cache too


def test_removing_from_my_cache_keeps_data_other_users_need(users, yahoo):
    users.anon("A")
    cs.get_data("AAPL")
    users.anon("B")
    cs.get_data("AAPL")
    pq = cs.CACHE_DIR / "AAPL.parquet"
    users.anon("A")
    assert cs.delete_cached_ticker("AAPL")
    assert "AAPL" not in cs.cached_tickers() and pq.exists()           # B still uses it
    users.anon("B")
    assert "AAPL" in cs.cached_tickers() and cs.load_cache("AAPL")[0] is not None
    cs.delete_cached_ticker("AAPL")
    assert not pq.exists()                                             # nobody uses it now


def test_imports_are_private(users, yahoo):
    users.anon("A")
    cs.save_imported("MYFUND", make_history("2020-01-01", "2024-01-01"))
    assert "MYFUND" in cs.cached_tickers() and cs.is_private("MYFUND")
    assert not list(cs.CACHE_DIR.glob("MYFUND*"))                       # never in shared
    users.anon("B")
    assert "MYFUND" not in cs.cached_tickers()
    assert cs.load_cache("MYFUND")[0] is None                          # no access by name
    assert "MYFUND" not in mu.tickers_to_update()


def test_labels_and_auto_update_are_per_user(users, yahoo):
    users.anon("A")
    cs.get_data("AAPL")
    cs.set_user_info("AAPL", name="Alice's Apple")
    cs.set_auto_update("AAPL", False)
    users.anon("B")
    cs.get_data("AAPL")
    assert cs.asset_info("AAPL").get("name") != "Alice's Apple"
    assert cs.auto_update_enabled("AAPL")
    assert "AAPL" in ws.auto_update_everyone()                         # B still wants it


def test_unauthorized_access_by_id_or_path(users):
    users.anon("A")
    saved_portfolios.save_allocation("Secret", {"weights": {"AAPL": 1.0}})
    w = wl.save("Private list", ["AAPL"])
    users.anon("B")
    assert wl.load("Private list") is None
    secret = saved_portfolios.list_allocations()[0] if saved_portfolios.list_allocations() else None
    assert secret is None and saved_portfolios.find("Secret") is None          # B does not see it
    for stem in ("../s_x/portfolios/Secret", "..\\Secret", "a/b", "", "x" * 81):
        with pytest.raises(ValueError):
            saved_portfolios.load_allocation(stem)
    saved_portfolios.delete_allocation("../../" + w["id"])                       # ignored
    assert not wl.delete("Private list")
    users.anon("A")
    assert wl.load("Private list") and saved_portfolios.find("Secret") in saved_portfolios.list_allocations()
    with pytest.raises(ValueError):                                     # ids only, no paths
        saved_portfolios.load_allocation("../" + saved_portfolios.find("Secret"))


def test_concurrent_writes_of_one_workspace_lose_nothing(monkeypatch):
    tickers = [f"T{i}" for i in range(40)]
    errors = []

    def worker(chunk):
        try:
            for t in chunk:
                ws.add_assets([t])
        except Exception as e:                                       # noqa: BLE001
            errors.append(e)
    threads = [threading.Thread(target=worker, args=(tickers[i::4],)) for i in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors and set(ws.assets()) == set(tickers)
    assert not list(ws.folder().glob("*.tmp")) and not list(ws.folder().glob("*.lock"))


def test_atomic_write_never_leaves_partial_files(tmp_path):
    p = tmp_path / "x.json"
    for i in range(30):
        ws.atomic_write(p, json.dumps({"i": i, "pad": "x" * 10_000}))
        assert json.loads(p.read_text())["i"] == i
    assert [f.name for f in tmp_path.iterdir()] == ["x.json"]


def test_anonymous_folders_are_pruned_signed_in_kept(users):
    users.anon("A")
    wl.save("tmp", [])
    users.signed_in("carol@example.com")
    wl.save("keep", [])
    future = dt.datetime.now().timestamp() + 10 * 86400
    assert ws.prune_anonymous(now=future) == 1
    assert wl.names() == ["keep"]
    users.anon("A")
    assert wl.names() == []


# --- watchlists ------------------------------------------------------------------------
def test_watchlist_names_cannot_escape_the_folder():
    for name in ("../../evil", "..\\x", "a/b/c", "CON", "nul.json"):
        w = wl.save(name, ["AAPL"])
        files = list(wl.folder().glob("*.json"))
        assert all(f.parent == wl.folder() for f in files)
        assert Path(wl.folder(), w["id"] + ".json").exists()
    assert len(wl.names()) == 5


def test_missing_watchlist_assets_are_listed(yahoo):
    cs.get_data("AAPL")
    assert wl.missing(["AAPL", "MSFT", "ENI.MI"]) == ["MSFT", "ENI.MI"]


# --- backup / restore ------------------------------------------------------------------
def _fill_workspace(yahoo):
    cs.get_data("AAPL")
    cs.set_user_info("AAPL", name="My Apple")
    cs.save_imported("MYFUND", make_history("2020-01-01", "2024-01-01"))
    wl.save("Core", ["AAPL", "MSFT", "MYFUND"])
    saved_portfolios.save_allocation("Mix", {"weights": {"AAPL": 0.6, "MSFT": 0.4},
                                     "expected_return": 0.07, "volatility": 0.15})


def test_backup_round_trip_restores_everything_into_another_user(users, yahoo):
    users.anon("A")
    _fill_workspace(yahoo)
    zipped = backup.export_zip({"mk_start": dt.date(2020, 1, 2), "mk_base": "EUR",
                                "unrelated": 1})
    cfg_only = backup.export_json({})
    assert b"MYFUND" in cfg_only and "AAPL.parquet" not in zipfile.ZipFile(
        io.BytesIO(zipped)).namelist()                         # public prices never included
    users.anon("B")
    cfg, files = backup.parse(zipped, "backup.zip")
    rep = backup.restore(cfg, files)
    assert rep["watchlists"] == ["Core"] and rep["portfolios"] == ["Mix"]
    assert rep["imported"] == ["MYFUND"] and rep["available"] == ["AAPL"]
    assert rep["missing"] == [] and "unrelated" not in rep["settings"]
    assert cs.asset_info("AAPL")["name"] == "My Apple" and cs.is_private("MYFUND")
    assert saved_portfolios.load_allocation(saved_portfolios.find("Mix"))["weights"] == {"AAPL": 0.6, "MSFT": 0.4}
    rep2 = backup.restore(*backup.parse(zipped, "backup.zip"))          # again: no overwrite
    assert rep2["watchlists"] == ["Core (restored)"] and rep2["portfolios"] == ["Mix (2)"]
    assert rep2["skipped"]


def test_restore_reports_missing_data_and_downloads_nothing(users, yahoo):
    users.anon("A")
    cfg = {"schema": backup.SCHEMA, "version": 1, "assets": {"MSFT": {}},
           "imported": ["GONE"]}
    n = len(yahoo.calls)
    rep = backup.restore(*backup.parse(json.dumps(cfg).encode(), "x.json"))
    assert rep["missing"] == ["MSFT"] and rep["missing_imports"] == ["GONE"]
    assert len(yahoo.calls) == n


@pytest.mark.parametrize("cfg, why", [
    ({"schema": "other"}, "not a Portfolio Builder"),
    ({"schema": backup.SCHEMA, "version": 99}, "newer version"),
    ({"schema": backup.SCHEMA, "version": 1, "assets": []}, "wrong type"),
    ({"schema": backup.SCHEMA, "version": 1, "assets": {"../x": {}}}, "invalid asset"),
    ({"schema": backup.SCHEMA, "version": 1, "labels": {"AAPL": {"evil": "x"}}}, "labels"),
    ({"schema": backup.SCHEMA, "version": 1, "watchlists": [{"name": 1}]}, "watchlist"),
])
def test_backup_schema_validation(cfg, why):
    with pytest.raises(ValueError, match=why):
        backup.parse(json.dumps(cfg).encode(), "b.json")


def test_corrupt_backups_are_refused():
    for raw, name in ((b"{not json", "b.json"), (b"PK\x03\x04garbage", "b.zip"),
                      (b"\xff\xfe\x00", "b.json")):
        with pytest.raises(ValueError):
            backup.parse(raw, name)


def _zip(members: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for n, data in members.items():
            z.writestr(n, data)
    return buf.getvalue()


CFG = json.dumps({"schema": backup.SCHEMA, "version": 1}).encode()


@pytest.mark.parametrize("members", [
    {"workspace.json": CFG, "../evil.json": b"{}"},                     # path traversal
    {"workspace.json": CFG, "imported/../../x.parquet": b"x"},
    {"workspace.json": CFG, "/abs/x.json": b"{}"},
    {"workspace.json": CFG, "imported/x.exe": b"MZ"},                   # unexpected type
    {"workspace.json": CFG, "imported/big.json": b"0" * 50_000_000},    # ZIP bomb (ratio)
    {"imported/a.json": b"{}"},                                          # no workspace.json
])
def test_unsafe_archives_are_refused(members):
    with pytest.raises(ValueError):
        backup.parse(_zip(members), "b.zip")


def test_too_many_files_are_refused(monkeypatch):
    monkeypatch.setattr(backup, "MAX_FILES", 3)
    members = {"workspace.json": CFG, **{f"imported/T{i}.json": b"{}" for i in range(5)}}
    with pytest.raises(ValueError, match="too many"):
        backup.parse(_zip(members), "b.zip")


def test_backup_with_a_bad_history_writes_nothing(users):
    users.anon("A")
    raw = _zip({"workspace.json": json.dumps({"schema": backup.SCHEMA, "version": 1,
                                              "watchlists": [{"name": "W",
                                                              "tickers": []}]}).encode(),
                "imported/BAD.parquet": b"not parquet"})
    with pytest.raises(ValueError):
        backup.restore(*backup.parse(raw, "b.zip"))
    assert wl.names() == []                                  # validated before writing


# --- saved portfolios ------------------------------------------------------------------
def test_portfolio_json_round_trip_and_validation(users):
    users.anon("A")
    data = {"weights": {"AAPL": 0.5, "MSFT": 0.5}, "expected_return": 0.08,
            "volatility": 0.2, "sharpe": 0.3, "objective": "Max Sharpe",
            "settings": {"mk_assets": ["AAPL", "MSFT"], "mk_base": "USD"},
            "base_currency": "USD", "effective_period": ["2020-01-02", "2024-01-02"]}
    stem = saved_portfolios.save_allocation("Test pf", data)
    raw = saved_portfolios.export_json([stem])
    users.anon("B")
    assert saved_portfolios.import_portfolios(saved_portfolios.parse_import(raw)) == ["Test pf"]
    back = saved_portfolios.load_allocation(saved_portfolios.list_allocations()[0])
    for k, v in data.items():
        assert back[k] == v
    assert back["schema_version"] == saved_portfolios.VERSION
    for bad in ({"schema": saved_portfolios.SCHEMA, "version": 1, "portfolios": [
                    {"name": "x", "weights": {"AAPL": float("nan")}}]},
                {"schema": saved_portfolios.SCHEMA, "version": 1, "portfolios": [
                    {"name": "x", "weights": {"../a": 1.0}}]},
                {"schema": saved_portfolios.SCHEMA, "version": 9, "portfolios": []},
                [1, 2, 3]):
        with pytest.raises(ValueError):
            saved_portfolios.parse_import(json.dumps(bad).encode())


def test_saved_results_are_never_changed_by_data_updates(yahoo):
    cs.get_data("AAPL")
    stem = saved_portfolios.save_allocation("Frozen", {"weights": {"AAPL": 1.0},
                                               "expected_return": 0.1})
    f = saved_portfolios.portfolios_dir() / f"{stem}.json"
    before = f.read_bytes()
    yahoo.data["AAPL"] = yahoo.data["AAPL"] * 2                      # prices corrected
    cs.get_data("AAPL", force=True)
    assert f.read_bytes() == before


# --- coverage --------------------------------------------------------------------------
def test_full_history_extends_a_10_year_history(yahoo):
    cs.get_data("AAPL", start=cs.history_start("10 years"))
    first = cs.load_cache("AAPL")[0].index.min()
    assert first.year >= pd.Timestamp.now().year - 11
    cs.get_data("AAPL", start=cs.history_start("Full history"))
    assert cs.load_cache("AAPL")[0].index.min() == yahoo.data["AAPL"].index.min()
    assert cs.stored_range("AAPL")[0] is None
    n = len(yahoo.calls)
    cs.get_data("AAPL", start=cs.history_start("5 years"))                 # never truncates
    assert len(yahoo.calls) == n and cs.load_cache("AAPL")[0].index.min().year == 1990


def test_history_start_never_returns_none():
    for p in cs.HISTORY_PERIODS:
        assert cs.history_start(p) is not None
    assert cs.history_start("Full history") == cs.FULL


def test_custom_date_range_is_kept_and_not_updated_after_its_end(yahoo):
    start, end = pd.Timestamp("2015-01-02"), pd.Timestamp("2018-12-31")
    cs.get_data("AAPL", start=start, end=end)
    df = cs.load_cache("AAPL")[0]
    assert df.index.min() >= start and df.index.max() <= end
    assert cs.stored_range("AAPL")[1] == end and cs.covers("AAPL", start, end)
    meta = cs._read_meta_ro("AAPL")
    assert cs.freshness("AAPL", meta) == "Range end"
    n = len(yahoo.calls)
    cs.get_data("AAPL", start=start, end=end)                                # nothing new
    assert len(yahoo.calls) == n
    cs.get_data("AAPL", start=start)                                         # lift the end
    assert cs.stored_range("AAPL")[1] is None
    assert cs.load_cache("AAPL")[0].index.max() > end


# --- updates ---------------------------------------------------------------------------
ROME = mu.ROME


def test_morning_manual_run_does_not_block_the_18_15_run():
    morning = {"started": dt.datetime(2026, 3, 10, 9, 0, tzinfo=ROME).isoformat(),
               "status": "ok"}
    assert not mu.is_due(dt.datetime(2026, 3, 10, 18, 14, tzinfo=ROME), morning)
    assert mu.is_due(dt.datetime(2026, 3, 10, 18, 20, tzinfo=ROME), morning)
    done = {"started": dt.datetime(2026, 3, 10, 18, 20, tzinfo=ROME).isoformat(),
            "status": "ok"}
    assert not mu.is_due(dt.datetime(2026, 3, 10, 20, 30, tzinfo=ROME), done)  # once a slot
    failed = {**done, "status": "failed"}
    assert mu.is_due(dt.datetime(2026, 3, 10, 20, 30, tzinfo=ROME), failed)    # retried
    assert mu.is_due(dt.datetime(2026, 3, 11, 18, 15, tzinfo=ROME), done)      # next day


def test_a_late_scheduled_run_after_midnight_serves_yesterdays_slot():
    """GitHub started the scheduled runs hours late (02:54, 09:15 Rome): they
    must still update, once, for the 22:45 slot of the day before."""
    before = {"started": dt.datetime(2026, 12, 8, 18, 29, tzinfo=ROME).isoformat(),
              "status": "ok"}
    assert mu.is_due(dt.datetime(2026, 12, 9, 2, 54, tzinfo=ROME), before)
    assert mu.is_due(dt.datetime(2026, 12, 12, 9, 15, tzinfo=ROME), before)
    served = {"started": dt.datetime(2026, 12, 9, 2, 55, tzinfo=ROME).isoformat(),
              "status": "ok"}
    assert not mu.is_due(dt.datetime(2026, 12, 9, 9, 15, tzinfo=ROME), served)  # once
    assert mu.is_due(dt.datetime(2026, 12, 9, 18, 15, tzinfo=ROME), served)     # next slot
    assert mu.is_due(dt.datetime(2026, 12, 9, 2, 54, tzinfo=ROME), None)


def test_schedule_follows_cet_and_cest():
    winter = mu.next_scheduled(dt.datetime(2026, 1, 15, 10, tzinfo=ROME))
    summer = mu.next_scheduled(dt.datetime(2026, 7, 15, 10, tzinfo=ROME))
    assert (winter.astimezone(dt.UTC).hour, winter.minute) == (17, 15)
    assert (summer.astimezone(dt.UTC).hour, summer.minute) == (16, 15)
    # the DST change day itself (29 March 2026): still 18:15 local
    assert mu.next_scheduled(dt.datetime(2026, 3, 29, 1, tzinfo=ROME)).hour == 18


def test_update_outcomes_awaiting_and_market_closed(yahoo):
    cs.get_data("AAPL")
    last = cs.load_cache("AAPL")[0].index.max()
    sat = pd.Timestamp("2026-03-14 18:00", tz="UTC")              # Saturday
    assert mu.market_closed_today("AAPL", sat)
    assert mu.classify("AAPL", last, last, now=sat) in ("market_closed", "stale")
    # just after the close of a weekday: the session may not be published yet
    tue = pd.Timestamp("2026-03-10 21:30", tz="UTC")
    exp = cs.expected_last_session("AAPL", tue)
    before = exp - pd.tseries.offsets.BDay(1)
    assert mu.classify("AAPL", before, before, now=tue) == "awaiting"
    late = pd.Timestamp("2026-03-11 13:30", tz="UTC")
    assert mu.classify("AAPL", before, before, now=late) == "stale"
    assert mu.classify("AAPL", before, exp, now=tue) == "updated"


def test_rate_publication_calendars():
    # €STR of day D is published on D+1 (TARGET2 days): on a Saturday the last
    # expected value is Thursday's; SONIA of D is published on D+1 (London).
    sat = pd.Timestamp("2026-03-14 12:00", tz="UTC")
    assert cs.expected_last_session("ESTR", sat) == pd.Timestamp("2026-03-12")
    mon = pd.Timestamp("2026-03-16 16:00", tz="UTC")     # after 16:00 Frankfurt
    assert cs.expected_last_session("ESTR", mon) == pd.Timestamp("2026-03-13")
    noon = pd.Timestamp("2026-03-16 12:00", tz="UTC")    # ECB API may still lag
    assert cs.expected_last_session("ESTR", noon) == pd.Timestamp("2026-03-12")
    assert cs.expected_last_session("SONIA", mon) <= pd.Timestamp("2026-03-13")


def test_a_failed_run_still_writes_a_report(tmp_path):
    st = mu.failed_status("network down")
    path = mu.write_status(st, tmp_path)
    saved = json.loads(path.read_text())
    assert saved["status"] == "failed" and "network down" in saved["failed"]["(run)"]
    assert saved["last_attempt"] and saved["last_success"] is None


def test_failed_update_is_shown_as_update_failed(yahoo):
    df = cs.get_data("AAPL")[0]
    cs.save_cache("AAPL", df.iloc[:-3], cs._read_meta("AAPL"))
    assert cs.freshness("AAPL", cs._read_meta_ro("AAPL")) == "Stale"
    cs.note_failure("AAPL", "HTTP 500")
    assert cs.freshness("AAPL", cs._read_meta_ro("AAPL")) == "Update failed"
    later = pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=10)
    assert cs.freshness("AAPL", cs._read_meta_ro("AAPL"), later) == "Update failed"
    cs.get_data("AAPL", force=True)                                   # a success clears it
    assert "last_failure" not in cs._read_meta_ro("AAPL")


# --- Streamlit interaction ---------------------------------------------------------------
@pytest.fixture
def app(yahoo):
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception
    return at


def _load(at, tickers):
    open_tab(at, "Catalog")
    at.text_area(key="multi_text").set_value(tickers)
    at.button(key="btn_single").click().run()
    assert not at.exception


def test_cache_clear_selection_does_not_raise(app):
    """The reported bug: Select all filtered, then Clear selection, raised
    StreamlitWidgetAlreadyInstantiatedError (state set after the widget)."""
    _load(app, "AAPL, MSFT")
    open_tab(app, "Cache")
    app.button(key="btn_cache_all").click().run()
    assert not app.exception and {"AAPL", "MSFT"} <= app.session_state["cache_sel"]
    app.button(key="btn_cache_clear").click().run()
    assert not app.exception
    assert app.session_state["cache_sel"] == set()
    app.button(key="btn_cache_all").click().run()            # and again, repeatedly
    app.button(key="btn_cache_clear").click().run()
    assert not app.exception and app.session_state["cache_sel"] == set()


def test_every_tab_select_and_clear_without_widget_errors(app):
    _load(app, "AAPL, MSFT")
    for tab, key in (("Catalog", "cat"), ("Cache", "cache"), ("Markowitz", "mk_uni")):
        open_tab(app, tab)
        app.button(key=f"btn_{key}_all").click().run()
        assert not app.exception, (tab, app.exception)
        assert {"AAPL", "MSFT"} <= app.session_state[f"{key}_sel"], tab      # it selects
        app.button(key=f"btn_{key}_clear").click().run()
        assert not app.exception, (tab, app.exception)
    for label in ("Watchlists", "Saved", "README"):
        open_tab(app, label)


def test_catalog_selection_persists_across_filters(app):
    open_tab(app, "Catalog")
    app.text_input(key="cat_text").set_value("MSFT").run()
    app.button(key="btn_cat_all").click().run()
    first = set(app.session_state["cat_sel"])
    assert "MSFT" in first
    app.text_input(key="cat_text").set_value("AAPL").run()
    app.button(key="btn_cat_all").click().run()
    sel = app.session_state["cat_sel"]
    assert first <= sel and "AAPL" in sel                         # kept while filtering
    app.text_input(key="cat_text").set_value("").run()
    assert app.session_state["cat_sel"] == sel
    assert not app.exception


def test_markowitz_starts_with_an_empty_universe(app):
    _load(app, "AAPL, MSFT")
    open_tab(app, "Markowitz")
    assert app.session_state["mk_assets"] == []
    assert app.button(key="btn_frontier").disabled                # never auto-run
    assert "mk_frontier" not in app.session_state


def test_single_user_install_keeps_its_old_cache_watchlists_and_portfolios(yahoo, tmp_path):
    cs.get_data("AAPL", add=False)                        # a history left by an older version
    old = tmp_path / "oldapp"
    (old / "watchlists" / "u_hash").mkdir(parents=True)
    (old / "watchlists" / "u_hash" / "Banks.json").write_text(
        json.dumps({"name": "Banks", "tickers": ["ISP.MI", "UCG.MI"]}))
    (old / "portfolios").mkdir()
    (old / "portfolios" / "try_1.json").write_text(
        json.dumps({"name": "try 1", "weights": {"AAPL": 1.0}, "expected_return": 0.1}))
    assert "AAPL" not in ws.assets()
    assert cs.adopt_legacy_cache(old) == 1
    assert "AAPL" in ws.assets() and wl.load("Banks")["tickers"] == ["ISP.MI", "UCG.MI"]
    assert [saved_portfolios.summary(s)["name"] for s in saved_portfolios.list_allocations()] == ["try 1"]
    assert cs.adopt_legacy_cache(old) == 0                        # once only
    assert len(wl.names()) == 1 and len(saved_portfolios.list_allocations()) == 1


def test_corrupt_workspace_is_kept_aside_not_lost():
    ws.add_assets(["AAPL"])
    p = ws.folder() / ws.WORKSPACE
    p.write_text("{broken")
    assert ws.assets() == {}                                   # shown as empty, not a crash
    ws.add_assets(["MSFT"])                                    # writing works again
    assert set(ws.assets()) == {"MSFT"}
    aside = list(ws.folder().glob("workspace.json.corrupt-*"))
    assert len(aside) == 1 and aside[0].read_text() == "{broken"
