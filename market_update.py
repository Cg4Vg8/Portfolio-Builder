"""
Daily market-data update: the shipped histories (indices, exchange rates,
risk-free rates) brought up to the last COMPLETED session.

Used by
  - tools/update_seed.py, run by GitHub Actions every day at 16:00
    Europe/Rome (.github/workflows/update-data.yml): updates seed/ and commits
    it with the status file;
  - the "Update market data now" button of the Cache tab: updates cache/.
Nothing runs at app startup and there is no scheduler inside the app.

Weekends and holidays: a history that already ends at the last completed
session of its market (cache_store.expected_last_session) is not requested at
all, so on closed days no request is made and no observation is created.

Per ticker: incremental download (cache_store.get_data: only the missing
sessions, duplicates removed, today's incomplete bar never stored, atomic
writes), up to RETRIES attempts with exponential backoff, a pause between
tickers (rate limit). On failure the last valid data is kept. The outcome is
written to a status JSON shown in the Cache tab.
"""
from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import cache_store as cs

ROME = ZoneInfo("Europe/Rome")
RUN_HOUR = 16                      # local time in Rome, every day
RETRIES = 3
BACKOFF_S = 2.0                    # 2 s, 4 s, ...
PAUSE_S = 0.3                      # between tickers
STATUS_NAME = "_update_status.json"


def next_scheduled(now: dt.datetime | None = None) -> dt.datetime:
    """Next 16:00 Europe/Rome, every day (CET or CEST, whichever applies)."""
    now = (now or dt.datetime.now(ROME)).astimezone(ROME)
    day = now.date()
    while True:
        slot = dt.datetime.combine(day, dt.time(RUN_HOUR), ROME)
        if slot > now:
            return slot
        day += dt.timedelta(days=1)


def is_due(now: dt.datetime | None = None, status: dict | None = None) -> bool:
    """16:00 or later in Rome (any day) and no completed run today: the job is
    triggered several times in the afternoon (UTC cron, CET/CEST, scheduler
    delays) and only the first trigger after 16:00 Rome does the update."""
    now = (now or dt.datetime.now(ROME)).astimezone(ROME)
    if now.hour < RUN_HOUR:
        return False
    last = (status or {}).get("started", "")
    return not (last[:10] == now.date().isoformat() and status.get("status") != "failed")


EXTRA_NAME = "extra_tickers.txt"


def tickers_to_update(extra_file: Path | None = None) -> list:
    """Core data (always), the histories kept in the store with automatic
    updates enabled (downloaded instruments: on by default; CSV imports never),
    and the symbols of `extra_file` (one per line, # comments). Instruments
    only in the catalog are never downloaded. Only public symbols: no
    portfolio or personal data is involved."""
    import indices
    out = list(indices.core_tickers())
    for t in cs.cached_tickers():
        if t not in out and cs.auto_update_enabled(t):
            out.append(t)
    if extra_file is not None and Path(extra_file).exists():
        for line in Path(extra_file).read_text().splitlines():
            t = line.split("#", 1)[0].strip()
            if t and t not in out:
                out.append(t)
    return out


def _last_date(ticker: str):
    d = cs.load_dates(ticker)
    return None if d is None or len(d) == 0 else d.max()


def update(tickers: list, retries: int = RETRIES, backoff: float = BACKOFF_S,
           pause: float = PAUSE_S, sleep=time.sleep, progress=None, start=None) -> dict:
    """Update (or download) `tickers` in the current cache_store.CACHE_DIR: the
    single download path of the app (scheduled job, Cache and Watchlists
    buttons). `start`: first date wanted (see cache_store.get_data: new
    histories from there, earlier starts extend). Returns the status."""
    t0 = time.perf_counter()
    started = dt.datetime.now(ROME)
    updated, unchanged, stale, failed = [], [], [], {}
    for i, tk in enumerate(tickers, 1):
        before = _last_date(tk)
        err = None
        cs.LAST_ERRORS.pop(tk, None)
        for attempt in range(retries):
            try:
                df, src = cs.get_data(tk, extras=True, start=start)
                if df is not None and not df.empty and tk not in cs.LAST_ERRORS:
                    if not (df.index.is_monotonic_increasing and df.index.is_unique):
                        raise ValueError("dates not increasing or duplicated")
                    err = None
                    break
                if tk in cs.LAST_ERRORS:       # download failed, old data returned: a failure
                    kind, detail = cs.fetch_error(tk)
                    err = detail or kind
                    if attempt < retries - 1:
                        sleep(backoff * 2 ** attempt)
                    continue
                kind, detail = cs.fetch_error(tk)
                err = detail or kind or "no data"
            except Exception as e:                                   # noqa: BLE001
                err = str(e)
            if attempt < retries - 1:
                sleep(backoff * 2 ** attempt)
        after = _last_date(tk)
        if err is not None:
            failed[tk] = err
            if cs.fetch_error(tk)[0] == "rate_limited":      # blocked: try the rest next run
                for t in tickers[i:]:
                    failed[t] = "not attempted: Yahoo rate limit"
                break
        elif after is None or after < cs.expected_last_session(tk):
            stale.append(tk)                   # no error, but the last session is missing
        elif before is None or after > before:
            updated.append(tk)
        else:
            unchanged.append(tk)               # already up to date
        if progress:
            progress(i / len(tickers), tk)
        if pause and i < len(tickers):
            sleep(pause)
    status = {
        "started": started.isoformat(timespec="seconds"),
        "finished": dt.datetime.now(ROME).isoformat(timespec="seconds"),
        "duration_s": round(time.perf_counter() - t0, 1),
        "status": ("ok" if not (failed or stale) else
                   "failed" if not (updated or unchanged or stale) else "partial"),
        "updated": updated, "unchanged": unchanged, "stale": stale, "failed": failed,
        "next_scheduled": next_scheduled().isoformat(timespec="minutes"),
    }
    return status


def write_status(status: dict, folder: Path | None = None) -> Path:
    """Status JSON in `folder` (default: the cache); the last successful run is
    kept from the previous status when this one failed completely."""
    folder = Path(folder or cs.CACHE_DIR)
    path = folder / STATUS_NAME
    prev = read_status(path) or {}
    status = dict(status)
    status["last_success"] = (status["finished"] if status["status"] == "ok"
                              else prev.get("last_success"))
    status["last_attempt"] = status["finished"]
    cs._atomic_write(path, lambda p: p.write_text(json.dumps(status, indent=2)))
    return path


def read_status(path: Path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:                                                # noqa: BLE001
        return None


def latest_status():
    """The most recent status among cache/ (button) and seed/ (scheduled run)."""
    found = []
    for folder, origin in ((cs.CACHE_DIR, "Update button"), (cs._seed_dir(), "Scheduled")):
        if folder is None:
            continue
        s = read_status(Path(folder) / STATUS_NAME)
        if s:
            found.append({**s, "origin": origin})
    return max(found, key=lambda s: s.get("finished", "")) if found else None
