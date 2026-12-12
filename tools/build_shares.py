"""
Build catalog/shares.json, so that market capitalizations of catalog
instruments need no request:
  - "stocks": shares outstanding (as reported) and stock splits (shares.fetch);
  - "funds": fund size of the ETFs and funds (Yahoo total assets,
    shares.fetch_fund; MANUAL where Yahoo has none).
Run weekly by GitHub Actions (.github/workflows/update-data.yml); by hand:

    python tools/build_shares.py              # only if the file is a week old
    python tools/build_shares.py --now        # at any time

An instrument Yahoo fails for keeps its previous record. Exit code 1 only
when every stock failed (nothing written).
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
# Yahoo has no total assets for these share classes (nor for their other
# listings): fund size of the whole fund from justETF (as-of date not shown;
# retrieved on the date given). Used only while Yahoo has none.
MANUAL = {
    "IUSQ.DE": {"assets": 32_041e6, "currency": "EUR", "date": "2026-12-12",
                "source": "justETF fund size, IE00B6R52259"},
    "SXR8.DE": {"assets": 138_455e6, "currency": "EUR", "date": "2026-12-12",
                "source": "justETF fund size, IE00B5BMR087"},
}


def _section(name, recs) -> str:
    # one instrument per line: a weekly update changes few lines (small git deltas)
    lines = ",\n".join(f"{json.dumps(t)}:{json.dumps(recs[t], separators=(',', ':'))}"
                       for t in sorted(recs))
    return f'"{name}":{{\n{lines}\n}}'


def main(argv) -> int:
    old = {}
    if shares.SHIPPED.exists():
        old = json.loads(shares.SHIPPED.read_text(encoding="utf-8"))
        built = dt.date.fromisoformat(old.get("built", "1900-01-01"))
        if "--now" not in argv and (dt.date.today() - built).days < MAX_AGE_DAYS:
            print(f"Built on {built}: not due.")
            return 0
    rows = catalog.load()
    stocks = sorted(rows[rows.Type == "Stock"].Ticker)
    funds = sorted(rows[rows.Type.isin(shares.FUNDS)].Ticker)
    out, failed = {}, []
    for i, t in enumerate(stocks, 1):
        got = shares.fetch(t)
        if got and got["history"]:
            out[t] = got
        else:
            failed.append(t)
            if t in old.get("stocks", {}):
                out[t] = old["stocks"][t]
        print(f"{i}/{len(stocks)} {t}: {len(got['history']) if got else 'failed'}", flush=True)
    if len(failed) == len(stocks):
        print("Every stock failed: nothing written.")
        return 1
    fund_out = {}
    for t in funds:
        got = shares.fetch_fund(t) or old.get("funds", {}).get(t) or MANUAL.get(t)
        if got and got.get("source", "").startswith("justETF") and t in MANUAL:
            got = MANUAL[t]                          # the manual value, not an older copy
        if got:
            fund_out[t] = got
        print(f"fund {t}: {got and got['assets']:,.0f} {got and got['currency']}"
              if got else f"fund {t}: none", flush=True)
    head = json.dumps({"built": dt.date.today().isoformat(), "source": shares.SOURCE})[:-1]
    tmp = shares.SHIPPED.with_suffix(".tmp")
    tmp.write_text(f'{head},{_section("stocks", out)},\n{_section("funds", fund_out)}}}\n',
                   encoding="utf-8")
    tmp.replace(shares.SHIPPED)
    print(f"{len(out)} stocks and {len(fund_out)} funds written, {len(failed)} stocks failed: "
          f"{' '.join(failed)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
