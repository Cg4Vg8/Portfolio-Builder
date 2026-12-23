"""
Run slots of the scheduled market-data update (standard library only, so the
GitHub workflow can decide whether a trigger has work to do before installing
any dependency: tools/due.py).

Slots, local time in Rome, every day (CET or CEST):
  18:15  after the European closes: cache_store expects a European session
         (Milan, Xetra, Paris, Amsterdam ...) at 18:00 Rome and a London one at
         17:00 London = 18:00 Rome, so an earlier slot could never contain the
         session of the day;
  22:45  after the New York close (16:30 ET = 22:30 Rome): US-quoted series,
         exchange rates, ^IRX.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from zoneinfo import ZoneInfo

ROME = ZoneInfo("Europe/Rome")
RUN_SLOTS = (dt.time(18, 15), dt.time(22, 45))
STATUS_NAME = "_update_status.json"
RETRY_AFTER = dt.timedelta(minutes=60)          # a failed run is repeated after this


def next_scheduled(now: dt.datetime | None = None) -> dt.datetime:
    """Next run slot in Europe/Rome (CET or CEST)."""
    now = (now or dt.datetime.now(ROME)).astimezone(ROME)
    day = now.date()
    while True:
        for t in RUN_SLOTS:
            slot = dt.datetime.combine(day, t, ROME)
            if slot > now:
                return slot
        day += dt.timedelta(days=1)


def is_due(now: dt.datetime | None = None, status: dict | None = None) -> bool:
    """No completed run since the last run slot that has passed in Rome: the
    job is triggered several times (UTC cron, CET/CEST, scheduler delays) and
    only the first trigger after each slot does the update. The last slot may
    be of the previous day: GitHub can start a scheduled run hours late, after
    midnight, and that run must still serve yesterday's 22:45 slot (otherwise
    no update happens while the delays last). A run started before the slot
    (e.g. by hand) does not count, and a failed run is retried at the first
    trigger RETRY_AFTER after it (every run commits its report)."""
    now = (now or dt.datetime.now(ROME)).astimezone(ROME)
    passed = [dt.datetime.combine(now.date() - dt.timedelta(days=back), t, ROME)
              for back in (1, 0) for t in RUN_SLOTS]
    slot = max(s for s in passed if s <= now)
    try:
        last = dt.datetime.fromisoformat((status or {}).get("started", "")).astimezone(ROME)
    except ValueError:
        return True
    return last < slot or (status.get("status") == "failed" and now - last >= RETRY_AFTER)


def read_status_file(path: Path) -> dict | None:
    """The status JSON of a shared folder (seed/), without any lock: written
    atomically (replace), so a reader sees the old or the new file."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
