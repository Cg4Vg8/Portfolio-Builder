"""
Build catalog/shares.json: shares outstanding (as reported) and stock splits
of every catalog stock, from Yahoo (shares.fetch), so that Black-Litterman
market capitalizations need no request. Run weekly by GitHub Actions
(.github/workflows/update-data.yml); by hand:

    python tools/build_shares.py              # only if the file is a week old
    python tools/build_shares.py --now        # at any time

A stock Yahoo fails for keeps its previous record. Exit code 1 only when
every stock failed (nothing written).
"""
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import catalog
import shares

MAX_AGE_DAYS = 7


def main(argv) -> int:
    old = {}
    if shares.SHIPPED.exists():
        doc = json.loads(shares.SHIPPED.read_text(encoding="utf-8"))
        old = doc.get("stocks", {})
        built = dt.date.fromisoformat(doc.get("built", "1900-01-01"))
        if "--now" not in argv and (dt.date.today() - built).days < MAX_AGE_DAYS:
            print(f"Built on {built}: not due.")
            return 0
    rows = catalog.load()
    stocks = sorted(rows[rows.Type == "Stock"].Ticker)
    out, failed = {}, []
    for i, t in enumerate(stocks, 1):
        got = shares.fetch(t)
        if got and got["history"]:
            out[t] = got
        else:
            failed.append(t)
            if t in old:
                out[t] = old[t]
        print(f"{i}/{len(stocks)} {t}: {len(got['history']) if got else 'failed'}", flush=True)
    if len(failed) == len(stocks):
        print("Every stock failed: nothing written.")
        return 1
    # one stock per line: a weekly update changes few lines (small git deltas)
    lines = ",\n".join(f"{json.dumps(t)}:{json.dumps(out[t], separators=(',', ':'))}"
                        for t in sorted(out))
    head = json.dumps({"built": dt.date.today().isoformat(), "source": shares.SOURCE})[:-1]
    tmp = shares.SHIPPED.with_suffix(".tmp")
    tmp.write_text(f'{head},"stocks":{{\n{lines}\n}}}}\n', encoding="utf-8")
    tmp.replace(shares.SHIPPED)
    print(f"{len(out)} stocks written, {len(failed)} failed: {' '.join(failed)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
