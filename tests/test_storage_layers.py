"""
Storage layers: a dataset is a Parquet file + its JSON metadata in the SAME
layer (private import, shared cache/, read-only seed/), always resolved as a
pair. Regression tests of the SONIA anomaly seen on Streamlit Community Cloud:
seed/SONIA.parquet + seed/SONIA.json (to 2026-12-02) and an orphan
cache/SONIA.json (to 2026-12-01, no Parquet) used to be read together.

Every scenario runs on a risk-free rate, an exchange rate, another rate and
an ordinary stock: the defect was in the resolver, not in SONIA.
"""
import io
import json
import threading
import zipfile

import pandas as pd
import pytest
from conftest import make_history

import backup
import cache_store as cs
import workspace as ws

TICKERS = ["SONIA", "EURUSD=X", "^IRX", "AAPL"]


@pytest.fixture
def layers(tmp_path, monkeypatch):
    """Empty shared cache/ and seed/ folders, the seed layer switched on."""
    shared, seed = tmp_path / "shared", tmp_path / "seed"
    shared.mkdir()
    seed.mkdir()
    monkeypatch.setattr(cs, "CACHE_DIR", shared)
    monkeypatch.setattr(cs, "SEED_DIR", seed)
    monkeypatch.delenv("OHLCV_NO_SEED", raising=False)
    monkeypatch.setattr(cs, "YAHOO_MIN_INTERVAL", 0.0)
    monkeypatch.setattr(cs, "YAHOO_SLOW_INTERVAL", 0.0)
    return shared, seed


def put(folder, ticker, df, **meta):
    """Write a dataset pair (Parquet + JSON) into `folder` as the app does."""
    old = cs.CACHE_DIR
    cs.CACHE_DIR = folder
    try:
        return cs.save_cache(ticker, df, meta)
    finally:
        cs.CACHE_DIR = old


def hist(ticker, start="2015-01-02", end=None, base=50.0):
    end = end or cs.expected_last_session(ticker)
    return make_history(start, end, base=base)


def files(folder, ticker):
    s = cs.file_stem(ticker)
    return folder / f"{s}.parquet", folder / f"{s}.json"


def meta_on_disk(path):
    return json.loads(path.read_text())


# --- 1. the reported defect ----------------------------------------------------------
@pytest.mark.parametrize("t", TICKERS)
def test_orphan_json_is_never_paired_with_the_seed_parquet(layers, t):
    shared, seed = layers
    full = hist(t)
    put(seed, t, full)
    put(shared, t, full.iloc[:-1])                     # an older copy in cache/ ...
    files(shared, t)[0].unlink()                       # ... whose Parquet is gone
    pq, js = cs._read_paths(t)
    assert (pq, js) == files(seed, t)                  # one pair, one layer
    assert cs._read_meta_ro(t)["to"] == str(full.index.max().date())
    assert cs.load_dates(t).max() == full.index.max()
    assert cs.freshness(t, cs._read_meta_ro(t)) == "Up to date"


def test_exact_cloud_scenario_sonia(layers):
    shared, seed = layers
    df = make_history("1997-01-02", "2026-12-02", base=4.0)
    put(seed, "SONIA", df)
    put(shared, "SONIA", df[df.index <= "2026-12-01"])
    files(shared, "SONIA")[0].unlink()                 # cache/SONIA.json alone (12-01)
    assert meta_on_disk(files(shared, "SONIA")[1])["to"] == "2026-12-01"
    assert cs._read_paths("SONIA") == files(seed, "SONIA")
    assert cs._read_meta_ro("SONIA")["to"] == "2026-12-02"
    assert any("orphan" in line for line in cs.storage_report(["SONIA"]))


# --- 2. missing, corrupt, inconsistent metadata ---------------------------------------
@pytest.mark.parametrize("t", TICKERS)
def test_orphan_parquet_and_missing_metadata_are_rebuilt_from_the_data(layers, t):
    shared, seed = layers
    put(seed, t, hist(t).iloc[:-5])
    newer = hist(t)
    put(shared, t, newer)
    files(shared, t)[1].unlink()                       # cache/ Parquet without metadata
    assert cs._read_paths(t) == files(shared, t)       # the newer data win
    m = cs._read_meta_ro(t)
    assert m["to"] == str(newer.index.max().date()) and m["rows"] == len(newer)
    assert m.get("meta_rebuilt")


@pytest.mark.parametrize("bad", ["{broken", "[]", '{"schema": 3}', ""])
def test_corrupt_or_empty_metadata_does_not_break_reading(layers, bad):
    shared, _ = layers
    df = hist("AAPL")
    put(shared, "AAPL", df)
    files(shared, "AAPL")[1].write_text(bad)
    m = cs._read_meta_ro("AAPL")
    assert m["to"] == str(df.index.max().date()) and m["rows"] == len(df)
    assert cs.load_cache("AAPL")[0] is not None


@pytest.mark.parametrize("t", TICKERS)
def test_metadata_of_another_version_is_not_trusted(layers, t):
    """A JSON left by another write of the dataset (row count differs from the
    Parquet file): dates are taken from the Parquet file."""
    shared, _ = layers
    old, new = hist(t).iloc[:-20], hist(t)
    put(shared, t, old)
    stale_json = files(shared, t)[1].read_text()
    put(shared, t, new)
    files(shared, t)[1].write_text(stale_json)
    assert cs._read_meta_ro(t)["to"] == str(new.index.max().date())


# --- 3. which copy wins ------------------------------------------------------------------
@pytest.mark.parametrize("t", TICKERS)
def test_newer_seed_wins_over_a_stale_cache_copy_which_is_kept(layers, t):
    shared, seed = layers
    put(shared, t, hist(t).iloc[:-3])
    put(seed, t, hist(t))
    assert cs._read_paths(t) == files(seed, t)
    assert all(p.exists() for p in files(shared, t))   # nothing deleted


@pytest.mark.parametrize("t", TICKERS)
def test_newer_cache_copy_wins_over_the_seed(layers, t):
    shared, seed = layers
    put(seed, t, hist(t).iloc[:-3])
    put(shared, t, hist(t))
    assert cs._read_paths(t) == files(shared, t)


def test_historical_correction_saved_later_wins(layers):
    shared, seed = layers
    df = hist("^IRX")
    put(shared, "^IRX", df)
    fixed = df.copy()
    fixed.iloc[100, fixed.columns.get_loc("Close")] *= 1.01    # same dates, corrected value
    put(seed, "^IRX", fixed)                                    # saved later
    assert cs._read_paths("^IRX") == files(seed, "^IRX")
    put(shared, "^IRX", df)                                     # the cache copy, later again
    assert cs._read_paths("^IRX") == files(shared, "^IRX")


def test_a_longer_history_is_never_hidden_nor_deleted(layers, yahoo, monkeypatch):
    shared, seed = layers
    monkeypatch.setattr(cs, "CACHE_DIR", shared)
    long = yahoo.data["AAPL"]
    put(seed, "AAPL", long[long.index >= "2016-01-04"])          # 10 years, up to date
    put(shared, "AAPL", long.iloc[:-2])                          # full history, 2 days behind
    assert cs._read_paths("AAPL") == files(shared, "AAPL")      # the longer one is kept
    df, src = cs.get_data("AAPL")                                # incremental update
    assert src == "updated" and df.index.min() == long.index.min()
    assert df.index.max() == long.index.max()
    assert files(seed, "AAPL")[0].exists()


# --- 4. writes: seed read only, state apart, structure only with data ------------------
def _snapshot(d):
    return sorted((f.name, f.stat().st_mtime_ns, f.stat().st_size) for f in d.iterdir())


@pytest.mark.parametrize("t", ["SONIA", "EURUSD=X", "^IRX"])
def test_checking_a_seed_dataset_writes_only_its_state(layers, t):
    shared, seed = layers
    put(seed, t, hist(t))
    before = _snapshot(seed)
    def data_files():                                      # runtime locks are not data
        return [f for f in _snapshot(shared) if f[0] != ".locks"]
    shared_before = data_files()
    df, src = cs.get_data(t)                               # up to date: served from cache
    assert src == "cache"
    assert _snapshot(seed) == before                       # seed/ untouched
    assert data_files() == shared_before                   # cache-first: nothing written
    assert not files(shared, t)[1].exists()                # no orphan JSON created
    cs.note_failure(t, "provider down")                    # an operational field ...
    assert _snapshot(seed) == before                       # ... never goes to seed/
    assert not files(shared, t)[1].exists()
    state = shared / f"{cs.file_stem(t)}{cs.STATE_SUFFIX}"
    assert state.exists() and "last_failure" in meta_on_disk(state)
    assert set(meta_on_disk(state)) & set(cs.STRUCTURAL) == set()
    assert cs._read_meta_ro(t)["last_failure"]["why"] == "provider down"   # overlaid


def test_a_newer_seed_is_used_even_after_an_old_state_was_written(layers):
    shared, seed = layers
    df = make_history("1997-01-02", "2026-12-01", base=4.0)
    put(seed, "SONIA", df)
    cs.note_failure("SONIA", "HTTP 503")
    cs._update_meta("SONIA", {"last_checked": "2026-12-05 10:00:00"})
    put(seed, "SONIA", make_history("1997-01-02", "2026-12-02", base=4.0))   # the daily job
    m = cs._read_meta_ro("SONIA")
    assert m["to"] == "2026-12-02" and m["last_checked"] == "2026-12-05 10:00:00"


def test_failure_state_and_its_clearing(layers):
    shared, seed = layers
    t = "^IRX"
    put(seed, t, hist(t).iloc[:-30])                       # stale
    cs.note_failure(t, "network down")
    assert cs.freshness(t, cs._read_meta_ro(t)) == "Update failed"
    assert "last_failure" not in meta_on_disk(files(seed, t)[1])
    put(shared, t, hist(t))                                # a successful update
    assert cs.freshness(t, cs._read_meta_ro(t)) == "Up to date"
    assert not (shared / f"{cs.file_stem(t)}{cs.STATE_SUFFIX}").exists()


def test_metadata_update_never_rewinds_the_dataset(layers):
    shared, _ = layers
    put(shared, "AAPL", hist("AAPL").iloc[:-10])
    stale = cs._read_meta("AAPL")                          # read before an update...
    new = hist("AAPL")
    put(shared, "AAPL", new)                               # ...new data saved meanwhile
    cs._update_meta("AAPL", {**stale, "last_checked": "x"})   # structural fields ignored
    m = meta_on_disk(files(shared, "AAPL")[1])
    assert m["to"] == str(new.index.max().date()) and m["rows"] == len(new)
    assert m["last_checked"] == "x"


def test_concurrent_writers_leave_a_coherent_pair(layers):
    shared, _ = layers
    frames = [hist("AAPL").iloc[: -k or None] for k in range(8)]
    errors = []

    def save(df):
        try:
            put(shared, "AAPL", df)
            cs._update_meta("AAPL", {"last_checked": "now"})
        except Exception as e:                                       # noqa: BLE001
            errors.append(e)
    threads = [threading.Thread(target=save, args=(f,)) for f in frames]
    [th.start() for th in threads]
    [th.join() for th in threads]
    assert not errors
    data = pd.read_parquet(files(shared, "AAPL")[0])
    m = meta_on_disk(files(shared, "AAPL")[1])
    assert m["rows"] == len(data) and m["to"] == str(data.index.max().date())
    assert not list(shared.glob("*.tmp")) and not list(shared.glob("*.lock"))


# --- 5. core series are never replaced by a private file -------------------------------
@pytest.mark.parametrize("t", ["SONIA", "ESTR", "^IRX", "EURUSD=X", "GBPJPY=X"])
def test_csv_import_with_a_core_symbol_is_refused(layers, t):
    with pytest.raises(ValueError, match="core series"):
        cs.save_imported(t, hist("AAPL"))
    assert not ws.folder("imported").exists() or not list(ws.folder("imported").iterdir())


def test_a_private_file_with_a_core_symbol_is_ignored(layers):
    """E.g. left by an older version (migrated imports): never read instead
    of the official series."""
    shared, seed = layers
    official = make_history("1997-01-02", "2026-12-02", base=4.0)
    put(seed, "SONIA", official)
    put(ws.folder("imported", create=True), "SONIA", hist("AAPL"), imported=True)
    assert cs._read_paths("SONIA") == files(seed, "SONIA")
    assert cs._read_meta_ro("SONIA")["to"] == "2026-12-02"


def test_restoring_a_backup_never_replaces_a_core_series(layers):
    shared, seed = layers
    put(seed, "SONIA", make_history("1997-01-02", "2026-12-02", base=4.0))
    buf = io.BytesIO()
    hist("AAPL").drop(columns="Stock Splits").to_parquet(fake := io.BytesIO())
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("workspace.json", json.dumps({"schema": backup.SCHEMA, "version": 1,
                                                 "imported": ["SONIA"]}))
        z.writestr("imported/SONIA.parquet", fake.getvalue())
    rep = backup.restore(*backup.parse(buf.getvalue(), "b.zip"))
    # the user's file is kept under another name, the core series is untouched
    assert rep["imported"] == ["SONIA-CSV"] and any("core series" in x for x in rep["renamed"])
    assert cs._read_paths("SONIA") == files(seed, "SONIA")
    assert cs.private_tickers() == ["SONIA-CSV"]


# --- 6. diagnostics -------------------------------------------------------------------------
def test_storage_report_is_useful_and_private(layers, monkeypatch):
    shared, seed = layers
    monkeypatch.setenv("OHLCV_USER_SPACE", "u_secret")
    for t in TICKERS[:3]:
        put(seed, t, hist(t))
    lines = cs.storage_report(TICKERS[:3])
    text = "\n".join(lines)
    assert lines[0].startswith("commit ") and "seed/ on" in lines[0]
    assert "SONIA: seed (seed/SONIA.parquet + seed/SONIA.json)" in text
    assert "MISMATCH" not in text
    assert str(shared.parent) not in text and "u_secret" not in text and "users" not in text
