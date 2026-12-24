"""
Watchlists: named groups of instruments. A watchlist holds references only —
{id, name, tickers, created, modified} — never prices, metadata copies or
optimisation parameters, so it may list instruments that are not in the cache
yet.

Watchlist = a universe to optimise; saved portfolio = a result (saved_portfolios.py).
One JSON file per watchlist, named by its id (never by its name: no file-name
collisions, no path built from user text), in the current user's private
folder (workspace.folder("watchlists")). On Streamlit Community Cloud the
folder does not survive a restart: export the watchlists (JSON / CSV, or the
whole workspace from the Cache tab) and import them again.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import secrets
from pathlib import Path

from data import cache_store as cs
from data import workspace as ws

MAX_NAME = 80
MAX_TICKERS = 2000
MAX_IMPORT_BYTES = 1_000_000
_ID_RE = re.compile(r"^[a-f0-9]{12}$")


def folder(create: bool = False) -> Path:
    return ws.folder("watchlists", create=create)


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def _clean_name(name) -> str:
    name = re.sub(r"[\x00-\x1f\x7f]", "", str(name or "")).strip()
    if not name:
        raise ValueError("A watchlist needs a name.")
    if len(name) > MAX_NAME:
        raise ValueError(f"Names are at most {MAX_NAME} characters.")
    return name


@ws.consistent_read
def _all(fresh: bool = False) -> list:
    """Every watchlist of the current user (dicts, read only; `fresh` reads
    the disk, for a read-modify-write under the user lock)."""
    out = []
    d = folder()
    if not d.is_dir():
        return out
    for p in sorted(d.glob("*.json")):
        try:
            data = ws._read_json(p, fresh)
        except OSError:
            continue
        if isinstance(data.get("name"), str) and isinstance(data.get("tickers"), list):
            out.append({**data, "id": data.get("id") or p.stem, "_file": p.name})
    return out


def _find(name: str, fresh: bool = False):
    key = str(name or "").strip().casefold()
    return next((w for w in _all(fresh) if w["name"].casefold() == key), None)


def names() -> list:
    return sorted((w["name"] for w in _all()), key=str.lower)


def load(name: str) -> dict | None:
    w = _find(name)
    return None if w is None else {k: v for k, v in w.items() if k != "_file"}


def _write(data: dict, file: str | None = None):
    d = folder(create=True)
    target = d / (file or f"{data['id']}.json")
    ws.atomic_write(target, json.dumps(data, indent=1))


def save(name: str, tickers, overwrite: bool = True) -> dict:
    """Create, or replace the assets of, a watchlist (tickers normalised,
    duplicates removed, order kept). ValueError: empty / too long name, a
    name in use when overwrite is False, too many tickers."""
    name = _clean_name(name)
    tks, _ = cs.normalize_tickers(" ".join(map(str, tickers)))
    if len(tks) > MAX_TICKERS:
        raise ValueError(f"At most {MAX_TICKERS} instruments per watchlist.")
    with ws.user_lock():                         # the check and the write: one step
        old = _find(name, fresh=True)
        if old is not None and not overwrite:
            raise ValueError(f"A watchlist named '{name}' already exists.")
        data = {"id": old["id"] if old else secrets.token_hex(6), "name": name,
                "tickers": tks, "created": (old or {}).get("created") or _now(),
                "modified": _now()}
        _write(data, old["_file"] if old else None)
    return data


def add(name: str, tickers) -> dict:
    """Add instruments to a watchlist (created if it does not exist)."""
    with ws.user_lock():
        old = _find(name, fresh=True)
        return save(old["name"] if old else name,
                    (old or {}).get("tickers", []) + list(tickers))


def rename(old: str, new: str) -> dict:
    new = _clean_name(new)
    with ws.user_lock():
        w = _find(old, fresh=True)
        if w is None:
            raise ValueError(f"No watchlist named '{old}'.")
        other = _find(new, fresh=True)
        if other is not None and other["id"] != w["id"]:
            raise ValueError(f"A watchlist named '{new}' already exists.")
        data = {k: v for k, v in w.items() if k != "_file"}
        data.update(name=new, modified=_now())
        _write(data, w["_file"])
    return data


def delete(name: str):
    with ws.user_lock():
        w = _find(name, fresh=True)
        if w is not None:
            (folder() / w["_file"]).unlink(missing_ok=True)


def export_json(name: str) -> bytes:
    return json.dumps(load(name) or {}, indent=1).encode("utf-8")


def export_csv(name: str) -> bytes:
    return ("Ticker\n" + "\n".join((load(name) or {}).get("tickers", [])) + "\n").encode()


def save_imported(name: str, tickers) -> dict:
    """Save an imported watchlist. A name already in use (ignoring case) is
    kept, and the import becomes "name (imported)", "name (imported 2)"..."""
    name = _clean_name(name)
    with ws.user_lock():
        taken = {w["name"].casefold() for w in _all(fresh=True)}
        new, n = name, 0
        while new.casefold() in taken:
            n += 1
            tail = " (imported)" if n == 1 else f" (imported {n})"
            new = name[:MAX_NAME - len(tail)].rstrip() + tail
        return save(new, tickers, overwrite=False)


def parse_import(raw: bytes, filename: str = "") -> tuple:
    """(name or "", tickers) of read_import."""
    return read_import(raw, filename)[:2]


def read_import(raw: bytes, filename: str = "") -> tuple:
    """(name or "", tickers, values that are not tickers) from an exported JSON
    watchlist or a CSV / text list (csv_import.parse_ticker_list). ValueError
    for files too large, not readable or without tickers."""
    if len(raw) > MAX_IMPORT_BYTES:
        raise ValueError("File too large for a watchlist (max 1 MB).")
    text = raw.decode("utf-8-sig", errors="replace")
    stem = re.sub(r"[^\w .-]", "", Path(str(filename)).stem)[:MAX_NAME]
    if filename.lower().endswith(".json") or text.lstrip().startswith("{"):
        try:
            d = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"not valid JSON ({e.msg})") from None
        if not isinstance(d, dict) or not isinstance(d.get("tickers", []), list):
            raise ValueError("not a watchlist file")
        tks, bad = cs.normalize_tickers(" ".join(map(str, d.get("tickers") or [])))
        return str(d.get("name") or stem)[:MAX_NAME], tks, bad
    from data.csv_import import parse_ticker_list
    tks, bad = parse_ticker_list(raw)
    if not tks:
        raise ValueError("no tickers found in the file" + (
            f" (not valid: {', '.join(bad[:5])})" if bad else ""))
    return stem, tks, bad


def using(tickers) -> dict:
    """{ticker: [watchlists that list it]} for the given tickers."""
    want, out = set(tickers), {}
    for w in _all():
        for t in set(w["tickers"]) & want:
            out.setdefault(t, []).append(w["name"])
    return out


def missing(tickers) -> list:
    """The instruments not in the current user's cache (order kept)."""
    have = set(cs.cached_tickers())
    return [t for t in tickers if t not in have]
