"""Centralized logging (level, one handler, UTC, privacy redaction), the
storage integrity check and its log lines, download diagnostics, and the
repository / workflow hygiene (locks never committed, one runtime manifest)."""
import json
import logging
import re
from pathlib import Path

import pandas as pd
import pytest

import app_logging as al
import cache_store as cs

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def captured():
    """Records of the portfolio_builder tree (its own handler stays installed)."""
    recs = []

    class H(logging.Handler):
        def emit(self, record):
            recs.append(record)
    h = H(logging.DEBUG)
    base = logging.getLogger(al.ROOT)
    old = base.level
    base.addHandler(h)
    base.setLevel(logging.DEBUG)
    yield recs
    base.removeHandler(h)
    base.setLevel(old)


def _lines(recs, prefix):
    return [r.getMessage() for r in recs if r.getMessage().startswith(prefix)]


# --- logging ------------------------------------------------------------------------------
def test_level_from_the_environment(monkeypatch):
    monkeypatch.setenv(al.ENV_LEVEL, "debug")
    assert al.level_from_env() == logging.DEBUG
    monkeypatch.setenv(al.ENV_LEVEL, "nonsense")
    assert al.level_from_env() == logging.INFO
    monkeypatch.delenv(al.ENV_LEVEL)
    assert al.level_from_env() == logging.INFO
    monkeypatch.setenv(al.ENV_LEVEL, "WARNING")
    assert al.configure().level == logging.WARNING
    monkeypatch.setenv(al.ENV_LEVEL, "INFO")
    al.configure()


def test_one_handler_however_often_configured():
    for _ in range(5):
        al.configure()
        al.get("x")
    base = logging.getLogger(al.ROOT)
    assert [h.name for h in base.handlers].count(al._HANDLER_NAME) == 1
    assert base.propagate is False                    # never printed twice by the root


def test_utc_timestamps_and_redaction():
    fmt = al._UTCFormatter("%(asctime)s %(levelname)s %(message)s")
    rec = logging.LogRecord("portfolio_builder.t", logging.INFO, __file__, 1,
                            "user mario.rossi@example.com at C:\\Users\\mario\\cache\\a.json "
                            "space users/abc123 token=s3cr3t", None, None)
    rec.created = 0.0
    out = fmt.format(rec)
    assert out.startswith("1970-01-01T00:00:00Z INFO ")
    for secret in ("mario.rossi@example.com", "mario\\cache", "abc123", "s3cr3t"):
        assert secret not in out
    assert "a.json" in out                              # the file name stays useful


def test_event_line_format(captured):
    log = al.get("t")
    al.event(log, logging.INFO, "thing.done", n=3, ratio=0.5, name="two words", empty="")
    assert _lines(captured, "thing.done") == ['thing.done n=3 ratio=0.5 name="two words" empty=""']


def test_no_print_left_in_the_app_modules():
    for f in ("cache_store", "tab_download", "ohlcv_app", "app_logging"):
        src = (ROOT / f"{f}.py").read_text(encoding="utf-8")
        assert not re.search(r"^\s*print\(", src, re.MULTILINE), f


# --- storage check ------------------------------------------------------------------------
def test_storage_check_reports_problems_of_the_original_metadata(yahoo, captured):
    for t in ("AAPL", "MSFT", "ENI.MI", "UNI.MI"):
        cs.get_data(t)
    # mismatch: the JSON on disk disagrees with the Parquet file
    js = cs.CACHE_DIR / f"{cs.file_stem('AAPL')}.json"
    meta = json.loads(js.read_text(encoding="utf-8"))
    meta["rows"] = meta["rows"] + 5
    js.write_text(json.dumps(meta), encoding="utf-8")
    # rebuilt: the JSON is missing (the app rebuilds it from the Parquet file)
    (cs.CACHE_DIR / f"{cs.file_stem('MSFT')}.json").unlink()
    # corrupt: the Parquet file is not Parquet
    (cs.CACHE_DIR / f"{cs.file_stem('ENI.MI')}.parquet").write_bytes(b"not parquet")
    # orphan: metadata without data
    (cs.CACHE_DIR / "ORPHAN.json").write_text("{}", encoding="utf-8")
    r = cs.storage_check(["AAPL", "MSFT", "ENI.MI", "UNI.MI", "NOPE"])
    assert "AAPL" in r["mismatch"] and "MSFT" in r["mismatch"]
    assert "ENI.MI" in r["corrupt"] and r["missing"] == ["NOPE"]
    assert "cache/ORPHAN.json" in r["orphans"]
    assert "UNI.MI" not in r["mismatch"] + r["corrupt"]
    row = next(x for x in r["series"] if x["ticker"] == "MSFT")
    assert "metadata file missing" in row["problems"]
    cs.log_storage_check(r)
    summary = _lines(captured, "storage.summary")
    assert len(summary) == 1 and "status=ERROR" in summary[0]
    levels = {r_.getMessage().split()[0]: r_.levelno for r_ in captured}
    assert levels["storage.summary"] == logging.INFO
    assert levels["storage.problem"] >= logging.WARNING
    assert levels["storage.orphan"] == logging.WARNING
    assert levels["storage.series"] == logging.DEBUG


def test_storage_check_of_a_healthy_cache_is_ok(yahoo, captured):
    cs.get_data("AAPL")
    r = cs.storage_check(["AAPL"], full=True)
    assert not (r["mismatch"] or r["corrupt"] or r["missing"] or r["stale"])
    cs.log_storage_check(r)
    assert "status=OK" in _lines(captured, "storage.summary")[0]


# --- download diagnostics -----------------------------------------------------------------
def test_download_counters_and_per_ticker_debug_line(yahoo, captured):
    cs.stats_reset()
    cs.get_data("AAPL", extras=True)
    cs.get_data("NOPE")
    assert cs.STATS["yahoo_calls"] >= 2 and cs.STATS["history_s"] >= 0
    assert cs.STATS["write_s"] > 0 and cs.STATS["rate_limits"] == 0
    lines = _lines(captured, "download.ticker")
    assert any("ticker=AAPL source=downloaded" in x for x in lines)
    assert any("ticker=NOPE source=empty" in x and "error=not_found" in x for x in lines)


def test_rate_limit_is_logged_and_shown(yahoo, monkeypatch, captured):
    calls = {"n": 0}

    def limited(ticker, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            logging.getLogger("yfinance").error("Too Many Requests. Rate limited.")
            return pd.DataFrame()
        return yahoo.download(ticker, **kw)
    monkeypatch.setattr(cs.yf, "download", limited)
    monkeypatch.setattr(cs, "_sleep", lambda s: None)
    shown = []
    cs.set_status_hook(shown.append)
    try:
        cs.stats_reset()
        assert not cs.download("AAPL").empty
    finally:
        cs.set_status_hook(None)
    assert cs.STATS["rate_limits"] == 1 and cs.STATS["retries"] == 1
    assert any("download.rate_limit ticker=AAPL attempt=1" in x
               for x in _lines(captured, "download.rate_limit"))
    assert shown and "rate limit" in shown[0].lower()


def test_batch_summary_from_the_download_tab(yahoo, captured):
    from conftest import open_tab
    from streamlit.testing.v1 import AppTest
    from test_app_ui import APP
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    open_tab(at, "Download")
    at.text_area(key="multi_text").set_value("AAPL MSFT NOPE").run()
    at.button(key="btn_single").click().run()
    assert not at.exception
    start = _lines(captured, "download.start")
    summary = _lines(captured, "download.summary")
    assert start and "count=3" in start[-1]
    assert summary and "ok=2" in summary[-1] and "failed=1" in summary[-1]
    assert _lines(captured, "download.timing")


# --- repository hygiene -------------------------------------------------------------------
def test_locks_are_ignored_and_never_committed_by_the_workflow():
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "**/.locks/" in ignore
    wf = (ROOT / ".github" / "workflows" / "update-data.yml").read_text(encoding="utf-8")
    assert "git add -A" not in wf and "git add ." not in wf
    assert ".locks" in wf and "exit 1" in wf


def test_one_runtime_manifest_with_the_pinned_pyarrow():
    assert not (ROOT / "pyproject.toml").exists()
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert re.search(r"^pyarrow==24\.0\.0$", req, re.MULTILINE)
    tests_wf = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    assert "pip check" in tests_wf and "pytest" in tests_wf


def test_full_check_compares_content_not_dtypes(yahoo):
    cs.get_data("AAPL")
    pq = cs.CACHE_DIR / f"{cs.file_stem('AAPL')}.parquet"
    df = pd.read_parquet(pq)
    df.index = df.index.astype("datetime64[ms]")            # same data, other dtype
    df.to_parquet(pq)
    assert not cs.storage_check(["AAPL"], full=True)["mismatch"]
    df.iloc[-1, df.columns.get_loc("Close")] *= 1.5          # content changed on disk
    df.to_parquet(pq)
    r = cs.storage_check(["AAPL"], full=True)
    assert r["mismatch"] == ["AAPL"]
    assert "last close differs from the metadata" in r["series"][0]["problems"]
    assert not cs.storage_check(["AAPL"])["mismatch"]       # routine check: cheap only
