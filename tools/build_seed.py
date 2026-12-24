"""
Rebuild seed/ with the core data only (indices.core_tickers(): the 13
exchange rates, risk-free rates and five benchmark ETFs): download (or update) them into the local
cache/ (incremental: the current seed/ is the starting point), then write them
to seed/ (ZSTD Parquet). Single stocks are not shipped: they are in the catalog
(tools/build_catalog.py) and downloaded on demand.

    python tools/build_seed.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data import cache_store as cs  # noqa: E402
from data import indices  # noqa: E402

SEED = ROOT / "seed"


def main():
    failed = []
    tickers = indices.core_tickers()
    for i, tk in enumerate(tickers, 1):
        try:
            df, src = cs.get_data(tk, extras=True)
            ok = df is not None and not df.empty
        except Exception as e:                       # noqa: BLE001
            ok, src = False, repr(e)
        print(f"[{i}/{len(tickers)}] {tk}: {src if ok else 'FAILED ' + str(src)}", flush=True)
        if not ok:
            failed.append(tk)
    SEED.mkdir(exist_ok=True)
    staged = {}                                  # read before seed/ is emptied
    for tk in tickers:
        if tk not in failed:
            for path in cs._read_paths(tk):
                staged[path.name] = path.read_bytes()
    if failed:
        raise SystemExit(f"Seed rebuild incomplete: {failed}; existing seed retained")
    for f in list(SEED.glob("*.parquet")) + list(SEED.glob("*.json")):   # old histories out
        if not f.name.startswith("_"):           # keep the update status and the lists
            f.unlink()
    for name, data in staged.items():
        (SEED / name).write_bytes(data)
    size = sum(f.stat().st_size for f in SEED.rglob("*") if f.is_file())
    print(f"seed/: {size / 1e6:.1f} MB; failed: {failed or 'none'}")


if __name__ == "__main__":
    main()
