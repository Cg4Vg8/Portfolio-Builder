"""
Bring the shipped histories in seed/ up to the last completed session
(market_update.update with seed/ as the store). Run by GitHub Actions on
every day at 18:15 and 22:45 Europe/Rome; can also be run by hand:

    python tools/update_seed.py            # once per slot (18:15, 22:45 Rome)
    python tools/update_seed.py --now      # at any time

Exit code 0 also when some tickers failed (their last valid data is kept);
1 when every ticker failed. An OS file lock (released by the OS if the
process dies) prevents two runs at once; a crash never blocks later runs.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["OHLCV_NO_SEED"] = "1"            # seed/ itself is the store here

from data import cache_store as cs
from data import market_update as mu
from data import workspace as ws

SEED = ROOT / "seed"


def main(argv):
    if "--now" not in argv and not mu.is_due(status=mu.read_status(SEED / mu.STATUS_NAME)):
        print("Not due (no new 18:15 / 22:45 Rome slot since the last run): nothing to do.")
        return 0
    lock = ws.locked(SEED / "_update", timeout=0)
    try:
        lock.__enter__()                     # only acquisition may say "busy"
    except TimeoutError:
        print("Another update is running (seed/.locks): nothing to do.")
        return 0
    try:
        return _run()
    finally:
        lock.__exit__(None, None, None)


def _run():
    """The run itself, under the OS lock. The OS releases the lock when the
    process dies, so a crash or kill never leaves a stale marker behind."""
    started = mu.dt.datetime.now(mu.ROME)
    cs.CACHE_DIR = SEED                      # a command-line process: no user sessions
    tickers = mu.tickers_to_update(SEED / mu.EXTRA_NAME, personal=False)
    try:
        status = mu.update(tickers, add=False,
                           progress=lambda f, t: print(f"[{f:5.0%}] {t}", flush=True))
    except Exception as e:                   # noqa: BLE001 - every run leaves a report
        status = mu.failed_status(f"{type(e).__name__}: {e}", started)
    mu.write_status(status, SEED)
    print(f"{status['status']}: " + ", ".join(
        f"{len(status[k])} {v.lower()}" for k, v in mu.OUTCOMES.items())
        + f" in {status['duration_s']} s")
    for t, why in status["failed"].items():
        print(f"  failed {t}: {why}")
    return 1 if status["status"] == "failed" else 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
