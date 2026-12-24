"""
Saved portfolios (results of the Markowitz tab), one JSON file each in the
current user's private folder (workspace.folder("portfolios")). Files from
older versions (weights + a few metrics) are read as well.

Files are named by a random id ("pf_" + 12 hex digits), never by the
portfolio's name: any name (Unicode, "index", "con", "../x", 120 characters,
two names differing only in case) is stored safely, and no name can collide
with the index or another file. Files of older versions, named by a slug of
the name, keep their stem as id. A small index (_index.json: name, saved_at,
objective per id) lets the Saved portfolios tab list them without reading
every file; a portfolio is read when it is opened. Earlier versions kept the
index in index.json, where a portfolio named "index" overwrote it (or was
overwritten): such a file, if it holds a portfolio, is moved to an id of its
own the first time the folder is listed (idempotent, nothing deleted).
Every write runs under the user's lock (workspace.user_lock).

Exchange format (export / import): {"schema": SCHEMA, "version": VERSION,
"portfolios": [portfolio, ...]}; a single portfolio exported by an older
version (a bare dict with "weights") is accepted too. Imports are validated
before anything is written (size, structure, finite numbers, valid tickers).
"""
from __future__ import annotations

import json
import math
import os
import re
import secrets

import pandas as pd

from data import workspace as ws

SCHEMA = "portfolio-builder/portfolios"
VERSION = 2
MAX_IMPORT_BYTES = 5_000_000
MAX_PORTFOLIOS = 500
INDEX = "_index.json"
LEGACY_INDEX = "index"            # stem of the index of earlier versions (any case)
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}")
_NUMERIC = ("expected_return", "volatility", "sharpe", "risk_free_rate", "cash_share",
            "alpha")


def portfolios_dir(create: bool = False):
    return ws.folder("portfolios", create=create)


def _valid_id(stem: str) -> bool:
    return bool(isinstance(stem, str) and _ID_RE.fullmatch(stem)
                and stem.casefold() != LEGACY_INDEX)


def _new_id(d) -> str:
    while True:
        stem = "pf_" + secrets.token_hex(6)
        if not (d / f"{stem}.json").exists():
            return stem


def _is_portfolio(data) -> bool:
    return isinstance(data, dict) and isinstance(data.get("weights"), dict) and all(
        _finite(v) for v in data["weights"].values())


def _migrate_legacy_index(d):
    """A portfolio stored as index.json by an earlier version (the name
    "index" collided with the index): moved to an id of its own. An old index
    is left where it is (ignored)."""
    for f in d.glob("*.json"):
        if f.stem.casefold() != LEGACY_INDEX:
            continue
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if _is_portfolio(data):
            with ws.user_lock():
                if f.exists():
                    os.replace(f, d / f"{_new_id(d)}.json")


@ws.consistent_read
def _index(fresh: bool = False) -> dict:
    d = portfolios_dir()
    if not d.is_dir():
        return {}
    _migrate_legacy_index(d)
    idx = ws._read_json(d / INDEX, fresh)
    files = {p.stem for p in d.glob("*.json") if _valid_id(p.stem)}
    if set(idx) != files:                       # missing or out of date: rebuilt
        with ws.user_lock():
            idx = {}
            for stem in files:
                try:
                    data = json.loads((d / f"{stem}.json").read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if isinstance(data, dict):
                    idx[stem] = _entry(data, stem)
            ws.atomic_write(d / INDEX, json.dumps(idx, indent=1))
    return idx


def _entry(data: dict, stem: str) -> dict:
    return {"name": str(data.get("name") or stem), "saved_at": data.get("saved_at", ""),
            "objective": data.get("objective", "")}


def _set_index(stem: str, data: dict | None):
    with ws.user_lock():
        d = portfolios_dir(create=True)
        idx = dict(_index(fresh=True))
        if data is None:
            idx.pop(stem, None)
        else:
            idx[stem] = _entry(data, stem)
        ws.atomic_write(d / INDEX, json.dumps(idx, indent=1))


def save_allocation(name: str, data: dict, keep_date: bool = False,
                    _stem: str | None = None) -> str:
    """Persist a portfolio; returns its id. A portfolio with exactly the same
    name is replaced; any other name (another case included) is a new file."""
    payload = dict(data)
    payload["name"] = name
    payload["schema_version"] = VERSION
    if not (keep_date and payload.get("saved_at")):
        payload["saved_at"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    with ws.user_lock():                         # the name lookup and the write: one step
        d = portfolios_dir(create=True)
        idx = _index(fresh=True)
        stem = _stem if _stem in idx else next(
            (s for s, e in idx.items() if e["name"] == name), None) or _new_id(d)
        ws.atomic_write(d / f"{stem}.json", json.dumps(payload, indent=2, default=str))
        _set_index(stem, payload)
    return stem


def save_new(name: str, data: dict) -> str:
    """save_allocation for a name typed by the user: ValueError when a saved
    portfolio already has it (ignoring case), which is kept as it is."""
    name = name.strip()
    with ws.user_lock():                         # the check and the write: one step
        taken = next((e["name"] for e in _index(fresh=True).values()
                      if e["name"].casefold() == name.casefold()), None)
        if taken is not None:
            raise ValueError(f"A portfolio named '{taken}' already exists and is kept as it is: "
                             "choose another name, or delete it first in the Saved portfolios "
                             "tab.")
        return save_allocation(name, data)


def list_allocations() -> list:
    """Ids of the saved portfolios, the latest saved first (from the index: no
    file is read)."""
    idx = _index()
    by_name = sorted(idx, key=lambda s: str(idx[s].get("name") or "").casefold())
    return sorted(by_name, key=lambda s: str(idx[s].get("saved_at") or ""), reverse=True)


def summary(stem: str) -> dict:
    """{name, saved_at, objective} from the index."""
    return _index().get(stem) or {"name": stem, "saved_at": "", "objective": ""}


def find(name: str) -> str | None:
    """Id of the saved portfolio with exactly this name (None if there is none)."""
    return next((s for s, e in _index().items() if e["name"] == name), None)


@ws.consistent_read
def load_allocation(stem: str) -> dict:
    if not _valid_id(stem):
        raise ValueError("invalid portfolio id")
    return json.loads((portfolios_dir() / f"{stem}.json").read_text(encoding="utf-8"))


def delete_allocation(stem: str):
    if not _valid_id(stem):
        return
    with ws.user_lock():
        d = portfolios_dir()
        if not d.is_dir():
            return
        (d / f"{stem}.json").unlink(missing_ok=True)
        (d / f"{stem}.snapshot.parquet").unlink(missing_ok=True)
        _set_index(stem, None)


# --- exchange format -------------------------------------------------------------------
@ws.consistent_read
def export_json(stems) -> bytes:
    """One or more saved portfolios in the versioned exchange format."""
    return json.dumps({"schema": SCHEMA, "version": VERSION,
                       "portfolios": [load_allocation(s) for s in stems]},
                      indent=1, default=str).encode("utf-8")


def _finite(v) -> bool:
    try:
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    except OverflowError:
        return False


def validate(p) -> dict:
    """A portfolio checked field by field (ValueError with the reason)."""
    from data import cache_store as cs
    if not isinstance(p, dict):
        raise ValueError("a portfolio must be an object")
    name = str(p.get("name") or "").strip()
    if not name or len(name) > 120:
        raise ValueError("missing or too long name")
    w = p.get("weights")
    if not isinstance(w, dict) or not w:
        raise ValueError(f"'{name}': no weights")
    for t, v in w.items():
        if not (isinstance(t, str) and (cs.is_valid_ticker(t) or t.startswith("Cash"))):
            raise ValueError(f"'{name}': invalid ticker {t!r}")
        if not _finite(v):
            raise ValueError(f"'{name}': weight of {t} is not a number")
    for k in _NUMERIC:
        if p.get(k) is not None and not _finite(p[k]):
            raise ValueError(f"'{name}': {k} is not a finite number")
    s = p.get("settings")
    if s is not None:
        if not isinstance(s, dict):
            raise ValueError(f"'{name}': settings must be an object")
        from engine import capm_settings
        capm_settings.validate_settings(s, cs.is_valid_ticker)
        assets = s.get("mk_assets", [])
        if not (isinstance(assets, list) and all(isinstance(t, str) and cs.is_valid_ticker(t)
                                                 for t in assets)):
            raise ValueError(f"'{name}': invalid list of selected assets")
    if p.get("optimization_model") == "Black-Litterman" or p.get("kind") == "black_litterman":
        from engine import black_litterman_settings
        black_litterman_settings.validate_settings(s, cs.is_valid_ticker)
        params = s.get("bl_objective_parameters")
        if params is not None and p.get("objective") != params["objective"]:
            raise ValueError("Black-Litterman: inconsistent saved objective.")
    return p


def _reject_constant(v):
    raise ValueError(f"non-finite JSON value: {v}")


def parse_import(raw: bytes) -> list:
    """The portfolios of an exported file, validated (ValueError otherwise)."""
    if len(raw) > MAX_IMPORT_BYTES:
        raise ValueError("file too large (max 5 MB)")
    try:
        d = json.loads(raw.decode("utf-8-sig"), parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"not a JSON file ({e})") from None
    if isinstance(d, dict) and d.get("schema") == SCHEMA:
        if not isinstance(d.get("version"), int) or d["version"] > VERSION:
            raise ValueError("made by a newer version of the app")
        items = d.get("portfolios")
    elif isinstance(d, dict) and "weights" in d:          # one portfolio, older export
        items = [d]
    else:
        raise ValueError("not a portfolio file")
    if not isinstance(items, list) or not items or len(items) > MAX_PORTFOLIOS:
        raise ValueError("no portfolios, or too many")
    return [validate(p) for p in items]


def unique_name(name: str, taken, fmt: str = "{} ({})", first: int = 2) -> str:
    """`name`, or fmt.format(name, n) with the first n not in use; names are
    compared ignoring case (`taken`: a set of casefolded names, updated)."""
    out, n = name, first
    while out.casefold() in taken:
        out, n = fmt.format(name, n), n + 1
    taken.add(out.casefold())
    return out


def import_portfolios(items: list, replace: bool = False) -> list:
    """Save validated portfolios; an existing name (ignoring case) is kept and
    the import renamed "name (2)", "name (3)"... unless `replace`, which
    replaces the portfolio of that name. Returns the names saved."""
    out = []
    with ws.user_lock():
        idx = _index(fresh=True)
        taken = {v["name"].casefold() for v in idx.values()}
        by_name = {v["name"].casefold(): s for s, v in idx.items()}
        done = set()                             # names saved by this import
        for p in items:
            name = p["name"].strip()
            if replace and name.casefold() not in done:
                stem = by_name.get(name.casefold())
                taken.add(name.casefold())
            else:
                stem, name = None, unique_name(name, taken)
            done.add(name.casefold())
            by_name[name.casefold()] = save_allocation(name, p, keep_date=True, _stem=stem)
            out.append(name)
    return out
