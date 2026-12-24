"""
Preflight of the scheduled data workflow: is a run slot due? Standard library
only (no pandas/yfinance), so a trigger with nothing to do skips the
dependency installation. Prints "due=true" or "due=false" and appends it to
$GITHUB_OUTPUT when set. The full check is repeated by tools/update_seed.py.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data import update_schedule as rs


def main(argv) -> int:
    due = "--now" in argv or rs.is_due(status=rs.read_status_file(ROOT / "seed" / rs.STATUS_NAME))
    line = f"due={'true' if due else 'false'}"
    print(line)
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
