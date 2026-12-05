"""
Update the histories in cache/ that have automatic updates enabled (the
instruments you downloaded; CSV imports never), with the same rules as the
daily job: incremental, retries, rate-limit pauses, no incomplete session. For
a computer where cache/ persists; schedule it with the system scheduler (e.g.
Windows Task Scheduler or cron) at 16:00 Europe/Rome:

    python tools/update_cache.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import indices  # noqa: E402
import market_update as mu  # noqa: E402


def main():
    core = set(indices.core_tickers())             # in seed/, updated by GitHub Actions
    tickers = [t for t in mu.tickers_to_update() if t not in core]
    status = mu.update(tickers, progress=lambda f, t: print(f"[{f:5.0%}] {t}", flush=True))
    mu.write_status(status)
    print(f"{status['status']}: {len(status['updated'])} updated, "
          f"{len(status['unchanged'])} up to date, {len(status['stale'])} stale, "
          f"{len(status['failed'])} failed in {status['duration_s']} s")
    return 1 if status["status"] == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
