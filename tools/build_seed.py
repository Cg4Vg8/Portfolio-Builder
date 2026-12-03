"""
Rebuild seed/: download (or update) the index constituents, the exchange rates
and the rate series into the local cache, then copy them to seed/.

    python tools/build_seed.py
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cache_store as cs  # noqa: E402
import indices  # noqa: E402
import rates  # noqa: E402

SEED = ROOT / "seed"


def main():
    failed = []
    tickers = indices.seed_tickers() + ["^IRX"]
    for i, tk in enumerate(tickers, 1):
        try:
            df, src = cs.get_data(tk, extras=True)
            ok = df is not None and not df.empty
        except Exception as e:                       # noqa: BLE001
            ok, src = False, repr(e)
        print(f"[{i}/{len(tickers)}] {tk}: {src if ok else 'FAILED ' + str(src)}", flush=True)
        if not ok:
            failed.append(tk)
    rates.load_estr()
    if SEED.exists():
        shutil.rmtree(SEED)
    (SEED / "rates").mkdir(parents=True)
    for tk in tickers:
        if tk in failed:
            continue
        for path in cs._paths(tk)[:2]:
            shutil.copy2(path, SEED / path.name)
    for f in (cs.CACHE_DIR / "rates").glob("ESTR.*"):
        shutil.copy2(f, SEED / "rates" / f.name)
    size = sum(f.stat().st_size for f in SEED.rglob("*") if f.is_file())
    print(f"seed/: {size / 1e6:.1f} MB; failed: {failed or 'none'}")


if __name__ == "__main__":
    main()
