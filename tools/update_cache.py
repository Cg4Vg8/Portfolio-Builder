"""
Update the shared histories of cache/ that at least one user keeps in their
cache with automatic updates enabled (users/*/workspace.json; CSV imports
never, core data are updated by GitHub Actions), with the same rules as the
daily job: incremental, retries, rate-limit pauses, no incomplete session.
For a computer or server where cache/ and users/ persist; schedule it with the
system scheduler (e.g. Windows Task Scheduler or cron) at 18:15 and 22:45 Europe/Rome:

    python tools/update_cache.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data import cache_store as cs  # noqa: E402
from data import indices  # noqa: E402
from data import market_update as mu  # noqa: E402
from data import workspace as ws  # noqa: E402


def main():
    core = set(indices.core_tickers()) | cs.seed_tickers()     # GitHub Actions updates them
    shared = set(cs.shared_tickers())
    tickers = [t for t in ws.auto_update_everyone() if t in shared and t not in core]
    status = mu.update(tickers, add=False,
                       progress=lambda f, t: print(f"[{f:5.0%}] {t}", flush=True))
    mu.write_status(status, cs.CACHE_DIR)
    print(f"{status['status']}: {len(status['updated'])} updated, "
          f"{len(status['unchanged'])} up to date, {len(status['stale'])} stale, "
          f"{len(status['failed'])} failed in {status['duration_s']} s")
    return 1 if status["status"] == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
