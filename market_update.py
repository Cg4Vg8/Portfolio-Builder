"""
Daily market-data update: the shipped histories (indices, exchange rates,
risk-free rates) brought up to the last COMPLETED session.

Used by
  - tools/update_seed.py, run by GitHub Actions every day at 16:00 and 22:45
    Europe/Rome (.github/workflows/update-data.yml): updates seed/ and commits
    it with the status file;
  - the "Update market data now" button of the Cache tab: updates cache/.
Nothing runs at app startup and there is no scheduler inside the app.

Weekends and holidays: a history that already ends at the last completed
session of its market (cache_store.expected_last_session) is not requested at
all, so on closed days no request is made and no observation is created.

Per ticker: incremental download (cache_store.get_data: only the missing
sessions, duplicates removed, today's incomplete bar never stored, atomic
writes), up to RETRIES attempts with exponential backoff and provider-side pacing. On failure the last valid data is kept. The outcome is
written to a status JSON shown in the Cache tab.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import json
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import cache_store as cs
import workspace as ws

ROME = ZoneInfo("Europe/Rome")
# local times in Rome, every day: after the European close, and after the New
# York close (16:30 ET = 22:30 Rome) for US-quoted series, exchange rates and ^IRX
RUN_SLOTS = (dt.time(16, 0), dt.time(22, 45))
RETRIES = 3
BACKOFF_S = 2.0                    # 2 s, 4 s, ...
PAUSE_S = 0.0                      # provider requests already use the shared Yahoo gate
STATUS_NAME = "_update_status.json"


def next_scheduled(now: dt.datetime | None = None) -> dt.datetime:
    """Next run slot in Europe/Rome (16:00 or 22:45, CET or CEST)."""
    now = (now or dt.datetime.now(ROME)).astimezone(ROME)
    day = now.date()
    while True:
        for t in RUN_SLOTS:
            slot = dt.datetime.combine(day, t, ROME)
            if slot > now:
                return slot
        day += dt.timedelta(days=1)


def is_due(now: dt.datetime | None = None, status: dict | None = None) -> bool:
    """A run slot of today has passed in Rome (16:00 for the European close,
    22:45 for the New York close) and no completed run since that slot: the
    job is triggered several times (UTC cron, CET/CEST, scheduler delays) and
    only the first trigger after each slot does the update. A run started
    before the slot (e.g. by hand) does not count, and a failed run is retried
    at the next trigger."""
    now = (now or dt.datetime.now(ROME)).astimezone(ROME)
    passed = [dt.datetime.combine(now.date(), t, ROME) for t in RUN_SLOTS]
    passed = [s for s in passed if s <= now]
    if not passed:
        return False
    slot = passed[-1]
    try:
        last = dt.datetime.fromisoformat((status or {}).get("started", "")).astimezone(ROME)
    except ValueError:
        return True
    return not (last >= slot and status.get("status") != "failed")


EXTRA_NAME = "extra_tickers.txt"


def tickers_to_update(extra_file: Path | None = None, personal: bool = True) -> list:
    """Core data (always), with `personal` the histories of the current user's
    cache with automatic updates enabled (downloads: on by default; CSV imports
    never), and the symbols of `extra_file` (one per line, # comments).
    Instruments only in the catalog are never downloaded. Only public symbols:
    no portfolio, watchlist or other personal data is involved."""
    import indices
    out = list(indices.core_tickers())
    for t in (cs.cached_tickers() if personal else []):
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


AWAIT_HOURS = 12        # a session missing less than this after its expected publication


def published_since(ticker: str, now=None) -> dt.timedelta:
    """How long the last expected session of `ticker` has been due (its market
    closed, or the central bank published it): the time since
    cache_store.expected_last_session last moved forward (30-minute steps)."""
    now = cs._utc(now)
    exp = cs.expected_last_session(ticker, now)
    t = now
    for _ in range(4 * 24 * 2):                    # at most 4 days back
        t = t - dt.timedelta(minutes=30)
        if cs.expected_last_session(ticker, t) < exp:
            return now - t
    return dt.timedelta(days=4)


def market_closed_today(ticker: str, now=None) -> bool:
    """No session of the ticker's market today (weekend or exchange holiday;
    central-bank series: no publication today)."""
    now = cs._utc(now)
    if ticker in cs.CB_SERIES:
        tz = "Europe/London" if ticker == "SONIA" else "Europe/Berlin"
    else:
        tz = cs._exchange(ticker)[1][0]
    day = now.tz_convert(tz).date()
    market = cs._exchange(ticker)[0]
    return day.weekday() >= 5 or (market == "US" and ticker not in cs.CB_SERIES
                                  and day in cs._NYSE_HOLIDAYS)


def classify(ticker: str, before, after, now=None) -> str:
    """Outcome of one history after an update without errors:
    updated · up_to_date · market_closed (nothing new, the market had no
    session today) · awaiting (the last session is due since less than
    AWAIT_HOURS: provider publication delay) · stale."""
    exp = cs.expected_last_session(ticker, now)
    end = cs.stored_range(ticker)[1]
    if end is not None:                              # custom range: not updated after it
        exp = min(exp, end)
    if after is not None and after >= exp:
        if before is None or after > before:
            return "updated"
        return "market_closed" if market_closed_today(ticker, now) else "up_to_date"
    if after is not None and published_since(ticker, now) < dt.timedelta(hours=AWAIT_HOURS):
        return "awaiting"
    return "stale"


OUTCOMES = {"updated": "Updated", "up_to_date": "Up to date", "market_closed": "Market closed",
            "awaiting": "Awaiting publication", "stale": "Stale", "failed": "Failed"}


def update(tickers: list, retries: int = RETRIES, backoff: float = BACKOFF_S,
           pause: float = PAUSE_S, sleep=time.sleep, progress=None, start=None,
           end=None, add: bool = True, now=None) -> dict:
    """Update (or download) `tickers`: the single download path of the app
    (scheduled job, Catalog, Cache and Watchlists buttons). `start` / `end`:
    coverage wanted (see cache_store.get_data). `add`: put them in the current
    user's cache. Returns the status: every ticker in exactly one outcome list
    (see classify; "failed": {ticker: reason})."""
    t0 = time.perf_counter()
    started = dt.datetime.now(ROME)
    out = {k: [] for k in OUTCOMES if k != "failed"}
    failed = {}
    from catalog import bulk_download_info
    hints = bulk_download_info(tickers)
    for i, tk in enumerate(tickers, 1):
        before = _last_date(tk)
        err = None
        cs.LAST_ERRORS.pop(tk, None)
        for attempt in range(retries):
            try:
                df, src = cs.get_data(tk, extras=True, start=start, end=end, add=add,
                                      info_hint=hints.get(tk))
                if df is not None and not df.empty and tk not in cs.LAST_ERRORS:
                    if not (df.index.is_monotonic_increasing and df.index.is_unique):
                        raise ValueError("dates not increasing or duplicated")
                    err = None
                    break
                kind, detail = cs.fetch_error(tk)
                err = detail or kind or "no data"
            except Exception as e:                                   # noqa: BLE001
                err = str(e)
            if attempt < retries - 1:
                sleep(backoff * 2 ** attempt)
        after = _last_date(tk)
        if err is not None:
            failed[tk] = err
            cs.note_failure(tk, err)
            if cs.fetch_error(tk)[0] == "rate_limited":      # blocked: try the rest next run
                for t in tickers[i:]:
                    failed[t] = "not attempted: Yahoo rate limit"
                break
        else:
            cs.note_failure(tk, None)
            out[classify(tk, before, after, now)].append(tk)
        if progress:
            progress(i / len(tickers), tk)
        if pause and i < len(tickers):
            sleep(pause)
    ok = out["updated"] + out["up_to_date"] + out["market_closed"] + out["awaiting"]
    status = {
        "started": started.isoformat(timespec="seconds"),
        "finished": dt.datetime.now(ROME).isoformat(timespec="seconds"),
        "duration_s": round(time.perf_counter() - t0, 1),
        "status": ("ok" if not (failed or out["stale"]) else
                   "failed" if not (ok or out["stale"]) else "partial"),
        **out, "failed": failed,
        "unchanged": out["up_to_date"] + out["market_closed"],      # older readers
        "next_scheduled": next_scheduled().isoformat(timespec="minutes"),
    }
    return status


def write_status(status: dict, folder: Path | None = None) -> Path:
    """Status JSON in `folder` (default: the current user's private folder: an
    Update run there lists the user's own instruments); the last successful
    run is kept from the previous status when this one is not ok."""
    folder = Path(folder or ws.folder())
    path = folder / STATUS_NAME
    # The seed/scheduled report is public and independent of private restore.
    guard = ws.user_lock(timeout=30) if path.resolve().is_relative_to(ws.folder().resolve()) else contextlib.nullcontext()
    with guard:
        folder.mkdir(parents=True, exist_ok=True)
        prev = read_status(path) or {}
        status = dict(status)
        status["last_success"] = (status["finished"] if status["status"] == "ok"
                                  else prev.get("last_success"))
        status["last_attempt"] = status["finished"]
        cs._atomic_write(path, lambda p: p.write_text(json.dumps(status, indent=2)))
    return path


def read_status(path: Path):
    path = Path(path)
    guard = ws.user_lock(timeout=30) if path.resolve().is_relative_to(ws.folder().resolve()) else contextlib.nullcontext()
    with guard:
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            return None


def failed_status(error: str, started: dt.datetime | None = None) -> dict:
    """The status of a run that stopped on an unexpected error (still written,
    so every run leaves a report)."""
    now = dt.datetime.now(ROME)
    return {"started": (started or now).isoformat(timespec="seconds"),
            "finished": now.isoformat(timespec="seconds"), "duration_s": 0.0,
            "status": "failed", **{k: [] for k in OUTCOMES if k != "failed"},
            "unchanged": [], "failed": {"(run)": str(error)[:500]},
            "next_scheduled": next_scheduled().isoformat(timespec="minutes")}


@ws.consistent_read
def latest_status():
    """The most recent status among mine (Update button) and seed/ (scheduled run)."""
    import workspace as ws
    found = []
    for folder, origin in ((ws.folder(), "Update button"), (cs._seed_dir(), "Scheduled")):
        if folder is None:
            continue
        s = read_status(Path(folder) / STATUS_NAME)
        if s:
            found.append({**s, "origin": origin})
    return max(found, key=lambda s: s.get("finished", "")) if found else None
