"""
Watchlists: named, reusable investment universes. A watchlist holds only
references to instruments (tickers), never prices, so it may list instruments
that are not in the cache yet ("Download missing data" fetches them).

Watchlist = the universe to optimise; saved portfolio = a result (weights and
parameters, analyses.py). Stored as one JSON file each in watchlists/ (or
OHLCV_WATCHLISTS_DIR): {name, tickers, created, modified}. The folder is
local and ignored by git: on Streamlit Community Cloud it does not survive a
restart, so export the watchlists you want to keep (JSON or CSV) and import
them again.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
from pathlib import Path

import pandas as pd

import cache_store as cs


def _user_space() -> str:
    """A sub-folder per signed-in viewer (a hash of the e-mail Streamlit
    provides for private apps, never the e-mail itself), so viewers sharing a
    server never see each other's watchlists; "" when nobody is signed in
    (local use)."""
    try:
        import streamlit as st
        email = st.user.get("email") if getattr(st.user, "is_logged_in", True) else None
    except Exception:                                                # noqa: BLE001
        email = None
    if not email:
        return ""
    import hashlib
    return "u_" + hashlib.sha256(str(email).lower().encode()).hexdigest()[:16]


def folder() -> Path:
    d = Path(os.environ.get("OHLCV_WATCHLISTS_DIR") or Path(__file__).parent / "watchlists")
    space = _user_space()
    d = d / space if space else d
    d.mkdir(parents=True, exist_ok=True)
    return d


def _path(name: str) -> Path:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip()).strip("._") or "watchlist"
    return folder() / f"{stem}.json"


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def names() -> list:
    out = []
    for p in sorted(folder().glob("*.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8"))["name"])
        except Exception:                                            # noqa: BLE001
            continue
    return sorted(out, key=str.lower)


def load(name: str) -> dict | None:
    try:
        return json.loads(_path(name).read_text(encoding="utf-8"))
    except Exception:                                                # noqa: BLE001
        return None


def save(name: str, tickers, overwrite: bool = True) -> dict:
    """Create or replace a watchlist (tickers normalised, duplicates removed,
    order kept). Raises ValueError for an empty name or an existing one when
    overwrite is False."""
    name = (name or "").strip()
    if not name:
        raise ValueError("A watchlist needs a name.")
    old = load(name)
    if old is not None and not overwrite:
        raise ValueError(f"A watchlist named '{name}' already exists.")
    tks, _ = cs.normalize_tickers(" ".join(tickers))
    data = {"name": name, "tickers": tks,
            "created": (old or {}).get("created") or _now(), "modified": _now()}
    cs._atomic_write(_path(name), lambda p: p.write_text(json.dumps(data, indent=1),
                                                          encoding="utf-8"))
    return data


def rename(old: str, new: str) -> dict:
    data = load(old)
    if data is None:
        raise ValueError(f"No watchlist named '{old}'.")
    if new.strip() != old and load(new) is not None:
        raise ValueError(f"A watchlist named '{new}' already exists.")
    _path(old).unlink(missing_ok=True)
    out = save(new, data["tickers"])
    out["created"] = data.get("created") or out["created"]
    cs._atomic_write(_path(new), lambda p: p.write_text(json.dumps(out, indent=1),
                                                         encoding="utf-8"))
    return out


def duplicate(name: str, new: str) -> dict:
    data = load(name)
    if data is None:
        raise ValueError(f"No watchlist named '{name}'.")
    return save(new, data["tickers"], overwrite=False)


def delete(name: str):
    _path(name).unlink(missing_ok=True)


def export_json(name: str) -> bytes:
    return json.dumps(load(name) or {}, indent=1).encode("utf-8")


def export_csv(name: str) -> bytes:
    return ("Ticker\n" + "\n".join((load(name) or {}).get("tickers", [])) + "\n").encode()


def parse_import(raw: bytes, filename: str = "") -> tuple:
    """(name or "", tickers) from an exported JSON watchlist or a CSV / text
    list (first column, a 'Ticker' / 'Symbol' header skipped)."""
    text = raw.decode("utf-8-sig", errors="replace")
    stem = Path(filename).stem
    if filename.lower().endswith(".json") or text.lstrip().startswith("{"):
        d = json.loads(text)
        return str(d.get("name") or stem), list(d.get("tickers") or [])
    first = [line.split(",")[0].split(";")[0].strip() for line in text.splitlines()]
    first = [t for t in first if t and t.lower() not in ("ticker", "symbol", "tickers")]
    return stem, cs.normalize_tickers(" ".join(first))[0]


def using(tickers) -> dict:
    """{ticker: [watchlists that list it]} for the given tickers."""
    want, out = set(tickers), {}
    for n in names():
        for t in set((load(n) or {}).get("tickers", [])) & want:
            out.setdefault(t, []).append(n)
    return out


def status(tickers) -> pd.DataFrame:
    """One row per ticker: name, currency, sector (catalog or cache metadata),
    Cache status (Cached / Missing) and Stale. Metadata only."""
    import catalog
    cat = catalog.load().set_index("Ticker")
    cached = set(cs.cached_tickers())
    rows = []
    for t in tickers:
        c = cat.loc[t] if t in cat.index else None
        if t in cached:
            ai, meta = cs.asset_info(t), cs._read_meta_ro(t)
            to = pd.to_datetime(meta.get("to"), errors="coerce")
            stale = (not meta.get("imported") and pd.notna(to)
                     and to < cs.expected_last_session(t))
            rows.append({"Ticker": t, "Name": ai["name"] or "", "Currency": ai["currency"] or "",
                         "Sector": ai["sector"] or "", "Cache": "Cached", "Stale": bool(stale)})
        else:
            rows.append({"Ticker": t, "Name": c["Name"] if c is not None else "",
                         "Currency": c["Currency"] if c is not None else "",
                         "Sector": c["Sector"] if c is not None else "",
                         "Cache": "Missing", "Stale": False})
    return pd.DataFrame(rows, columns=["Ticker", "Name", "Currency", "Sector", "Cache",
                                       "Stale"])
