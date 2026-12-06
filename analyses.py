"""
Saved portfolios (results of the Markowitz tab), one JSON file each in the
current user's private folder (workspace.folder("portfolios")). Files from
older versions (weights + a few metrics) are read as well.

A small index (index.json: name, saved_at, objective per file) lets the Saved
portfolios tab list them without reading every file; a portfolio is read when
it is opened.

Exchange format (export / import): {"schema": SCHEMA, "version": VERSION,
"portfolios": [portfolio, ...]}; a single portfolio exported by an older
version (a bare dict with "weights") is accepted too. Imports are validated
before anything is written (size, structure, finite numbers, valid tickers).
"""
from __future__ import annotations

import json
import math
import re

import pandas as pd

import workspace as ws

SCHEMA = "portfolio-builder/portfolios"
VERSION = 2
MAX_IMPORT_BYTES = 5_000_000
MAX_PORTFOLIOS = 500
INDEX = "index.json"
_NUMERIC = ("expected_return", "volatility", "sharpe", "risk_free_rate", "cash_share",
            "alpha")


def portfolios_dir(create: bool = False):
    return ws.folder("portfolios", create=create)


def _slug(name: str) -> str:
    """A safe file stem from a name (letters, digits, - and _ only)."""
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")[:60]
    return s or "portfolio"


def _index() -> dict:
    d = portfolios_dir()
    idx = ws._read_json(d / INDEX)
    files = {p.stem for p in d.glob("*.json") if p.name != INDEX} if d.is_dir() else set()
    if set(idx) != files:                       # missing or out of date: rebuilt once
        idx = {}
        for stem in files:
            try:
                data = json.loads((d / f"{stem}.json").read_text())
            except Exception:                                        # noqa: BLE001
                continue
            idx[stem] = _entry(data, stem)
        if files:
            ws.atomic_write(d / INDEX, json.dumps(idx, indent=1))
    return idx


def _entry(data: dict, stem: str) -> dict:
    return {"name": str(data.get("name") or stem), "saved_at": data.get("saved_at", ""),
            "objective": data.get("objective", "")}


def _set_index(stem: str, data: dict | None):
    d = portfolios_dir(create=True)
    with ws.locked(d / INDEX):
        idx = dict(ws._read_json(d / INDEX, fresh=True))     # listing checks it against the files
        if data is None:
            idx.pop(stem, None)
        else:
            idx[stem] = _entry(data, stem)
        ws.atomic_write(d / INDEX, json.dumps(idx, indent=1))


def save_allocation(name: str, data: dict, keep_date: bool = False) -> str:
    """Persist a portfolio; returns the file stem. A different portfolio with
    the same file stem is not overwritten: the stem gets a suffix."""
    payload = dict(data)
    payload["name"] = name
    payload["schema_version"] = VERSION
    if not (keep_date and payload.get("saved_at")):
        payload["saved_at"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    d = portfolios_dir(create=True)
    stem, n = _slug(name), 2
    idx = _index()
    while stem in idx and idx[stem]["name"] != name:
        stem, n = f"{_slug(name)}_{n}", n + 1
    ws.atomic_write(d / f"{stem}.json", json.dumps(payload, indent=2, default=str))
    _set_index(stem, payload)
    return stem


def list_allocations() -> list:
    """File stems of the saved portfolios (from the index: no file is read)."""
    return sorted(_index())


def summary(stem: str) -> dict:
    """{name, saved_at, objective} from the index."""
    return _index().get(stem) or {"name": stem, "saved_at": "", "objective": ""}


def load_allocation(stem: str) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", stem):
        raise ValueError("invalid portfolio id")
    return json.loads((portfolios_dir() / f"{stem}.json").read_text())


def delete_allocation(stem: str):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", stem):
        return
    d = portfolios_dir()
    (d / f"{stem}.json").unlink(missing_ok=True)
    (d / f"{stem}.snapshot.parquet").unlink(missing_ok=True)
    if d.is_dir():
        _set_index(stem, None)


# --- exchange format -------------------------------------------------------------------
def export_json(stems) -> bytes:
    """One or more saved portfolios in the versioned exchange format."""
    return json.dumps({"schema": SCHEMA, "version": VERSION,
                       "portfolios": [load_allocation(s) for s in stems]},
                      indent=1, default=str).encode("utf-8")


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def validate(p) -> dict:
    """A portfolio checked field by field (ValueError with the reason)."""
    import cache_store as cs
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
        assets = s.get("mk_assets", [])
        if not (isinstance(assets, list) and all(isinstance(t, str) and cs.is_valid_ticker(t)
                                                 for t in assets)):
            raise ValueError(f"'{name}': invalid list of selected assets")
    return p


def parse_import(raw: bytes) -> list:
    """The portfolios of an exported file, validated (ValueError otherwise)."""
    if len(raw) > MAX_IMPORT_BYTES:
        raise ValueError("file too large (max 5 MB)")
    try:
        d = json.loads(raw.decode("utf-8-sig"))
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


def import_portfolios(items: list, replace: bool = False) -> list:
    """Save validated portfolios; an existing name is kept and the import
    renamed "name (2)" unless `replace`. Returns the names saved."""
    have = {v["name"] for v in _index().values()}
    out = []
    for p in items:
        name, n = p["name"].strip(), 2
        if not replace:
            base = name
            while name in have:
                name, n = f"{base} ({n})", n + 1
        save_allocation(name, p, keep_date=True)
        have.add(name)
        out.append(name)
    return out
