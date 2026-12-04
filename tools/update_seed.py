"""
Bring the shipped histories in seed/ up to the last completed session
(market_update.update with seed/ as the store). Run by GitHub Actions on
weekdays at 16:00 Europe/Rome; can also be run by hand:

    python tools/update_seed.py            # only at 16:00 Rome on weekdays
    python tools/update_seed.py --now      # at any time

Exit code 0 also when some tickers failed (their last valid data is kept);
1 when every ticker failed. A lock file prevents two runs at once.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["OHLCV_NO_SEED"] = "1"            # seed/ itself is the store here

import cache_store as cs  # noqa: E402
import indices  # noqa: E402
import market_update as mu  # noqa: E402

SEED = ROOT / "seed"


def main(argv):
    if "--now" not in argv and not mu.is_run_hour():
        print("Not 16:00 in Rome on a weekday: nothing to do.")
        return 0
    lock = SEED / "_update.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        print("Another update is running (seed/_update.lock): nothing to do.")
        return 0
    try:
        os.close(fd)
        cs.CACHE_DIR = SEED
        status = mu.update(indices.seed_tickers(),
                           progress=lambda f, t: print(f"[{f:5.0%}] {t}", flush=True))
        mu.write_status(status, SEED)
        print(f"{status['status']}: {len(status['updated'])} updated, "
              f"{len(status['unchanged'])} unchanged, {len(status['failed'])} failed "
              f"in {status['duration_s']} s")
        for t, why in status["failed"].items():
            print(f"  failed {t}: {why}")
        return 1 if status["status"] == "failed" else 0
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
