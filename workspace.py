"""
Who the current user is and where their private data live: the single place
that resolves storage per user.

Shared, public (one physical copy for every user):
  catalog/   asset catalog (metadata)
  seed/      core data shipped with the app (read only)
  cache/     histories downloaded from public providers (Yahoo Finance, ECB,
             Bank of England): if two users download AAPL there is one file
Private, one folder per user (users/<space>/, ignored by git):
  workspace.json   personal cache membership (which shared histories are in
                   *my* cache), automatic-update and coverage preferences,
                   my labels of instruments (name, type, currency, sector)
  imported/        CSV-imported histories: visible to this user only
  watchlists/      watchlists
  portfolios/      saved portfolios
  status.json      outcome of my last "Update" run

The space is resolved at every call from the running Streamlit session, never
kept in a module global, so concurrent sessions of one server never read or
write each other's folders:
  * OHLCV_USER_SPACE (a fixed name): single-user local install, tests, tools;
  * a signed-in viewer (st.user e-mail): "u_" + SHA-256 of the e-mail (the
    e-mail itself is never stored);
  * an anonymous session: "s_" + a random token kept in that session only;
    its folder is deleted ANON_TTL_DAYS after its last change;
  * no Streamlit session (command-line tools): "local".
Space names are checked against SPACE_RE, so no path can be built from them.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import json
import os
import re
import secrets
import shutil
import threading
import time
from pathlib import Path

APP_DIR = Path(__file__).parent
SPACE_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
ANON_TTL_DAYS = 3
WORKSPACE = "workspace.json"
_SESSION_KEY = "_ws_anon"
_MEMO: dict = {}


# --- who -------------------------------------------------------------------------------
def _session():
    """The Streamlit session state when running inside a session, else None."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        if get_script_run_ctx(suppress_warning=True) is None:
            return None
        import streamlit as st
        return st.session_state
    except Exception:                                                # noqa: BLE001
        return None


def _email():
    try:
        import streamlit as st
        e = st.user.get("email")
    except Exception:                                                # noqa: BLE001
        return None
    return str(e).strip().lower() if e else None


def space() -> str:
    """The current user's space name (see the module doc)."""
    fixed = os.environ.get("OHLCV_USER_SPACE")
    if fixed:
        if not SPACE_RE.match(fixed):
            raise ValueError("OHLCV_USER_SPACE: letters, digits, _ and - only")
        return fixed
    ss = _session()
    if ss is None:
        return "local"
    email = _email()
    if email:
        return "u_" + hashlib.sha256(email.encode()).hexdigest()[:16]
    if _SESSION_KEY not in ss:
        ss[_SESSION_KEY] = "s_" + secrets.token_hex(12)
    return ss[_SESSION_KEY]


def is_anonymous() -> bool:
    return space().startswith("s_")


def root() -> Path:
    return Path(os.environ.get("OHLCV_USERS_DIR") or APP_DIR / "users")


def folder(*parts: str, create: bool = False) -> Path:
    """users/<space>/<parts>; created only when `create` (reading never creates
    folders, so an anonymous visit leaves nothing on disk)."""
    s = space()
    if not SPACE_RE.match(s):
        raise ValueError("invalid user space")
    d = root().joinpath(s, *parts)
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


# --- files ------------------------------------------------------------------------------
def atomic_write(path: Path, data: bytes | str):
    """Temporary file + rename: readers never see a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        if isinstance(data, bytes):
            tmp.write_bytes(data)
        else:
            tmp.write_text(data, encoding="utf-8")
        for attempt in range(20):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:          # Windows: the target is open in a reader
                if attempt == 19:
                    raise
                time.sleep(0.01 * (attempt + 1))
    finally:
        tmp.unlink(missing_ok=True)


_HELD = threading.local()          # lock files this thread holds: {path: depth}
LOCK_STALE_S = 120.0


@contextlib.contextmanager
def locked(path: Path, timeout: float = 5.0):
    """An exclusive lock file next to `path`, for a whole read-modify-write.
    Works across threads and processes (O_CREAT | O_EXCL); re-entrant in the
    thread that holds it, so an operation made of smaller locked steps (a
    restore saving watchlists) holds it once. A lock not refreshed for
    LOCK_STALE_S (its holder died) is taken over. TimeoutError when busy."""
    lock = path.with_name(path.name + ".lock")
    held = getattr(_HELD, "d", None)
    if held is None:
        held = _HELD.d = {}
    key = str(lock)
    if held.get(key):
        held[key] += 1
        try:
            yield
        finally:
            held[key] -= 1
        return
    lock.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            break
        except PermissionError:          # Windows: the lock is being deleted -> busy
            pass
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > LOCK_STALE_S:
                    lock.unlink(missing_ok=True)
                    continue
            except OSError:
                continue
        if time.monotonic() - t0 > timeout:
            raise TimeoutError(f"{path.name} is busy, try again") from None
        time.sleep(0.01)
    held[key] = 1
    try:
        yield
    finally:
        held.pop(key, None)
        lock.unlink(missing_ok=True)


def touch_lock(path: Path):
    """Keep a long operation's lock from being taken as stale."""
    with contextlib.suppress(OSError):
        os.utime(path.with_name(path.name + ".lock"))


def user_lock(timeout: float = 10.0):
    """The lock of the current user's private data (workspace.json,
    watchlists, portfolios, imports): every read-modify-write of them, and a
    restore as a whole, runs under it. Lock order: user lock first, then the
    lock of one dataset (cache_store), never the reverse."""
    return locked(folder(create=True) / ".user", timeout)


def _read_json(path: Path, fresh: bool = False) -> dict:
    """The JSON object in `path` ({} if missing), memoised on (inode, mtime,
    size). `fresh` reads the disk: read-modify-write under a lock, where a file
    that exists but cannot be read (Windows: briefly held by an antivirus or
    the indexer right after a replace) is retried and then raises — it is never
    taken as empty, which would overwrite the data with nothing. A corrupt file
    (invalid JSON) is renamed *.corrupt-<time> and the write starts afresh."""
    try:
        st_ = path.stat()
    except OSError:
        return {}
    key, stamp = str(path), (st_.st_ino, st_.st_mtime_ns, st_.st_size)
    hit = _MEMO.get(key)
    if fresh or hit is None or hit[0] != stamp:
        for attempt in range(25 if fresh else 1):
            try:
                hit = (stamp, json.loads(path.read_text(encoding="utf-8")))
                break
            except FileNotFoundError:
                return {}
            except ValueError:                # corrupt (never a partial write): kept aside
                if not fresh:
                    return {}
                with contextlib.suppress(OSError):
                    os.replace(path, path.with_name(f"{path.name}.corrupt-{int(time.time())}"))
                return {}
            except OSError:
                if not fresh:                 # display only: the last good value, or {}
                    return hit[1] if hit and isinstance(hit[1], dict) else {}
                if attempt == 24:
                    raise OSError(f"{path.name} cannot be read") from None
                time.sleep(0.02 * (attempt + 1))
        _MEMO[key] = hit
        if len(_MEMO) > 512:
            _MEMO.pop(next(iter(_MEMO)))
    return hit[1] if isinstance(hit[1], dict) else {}


# --- the personal workspace file ----------------------------------------------------------
def _path() -> Path:
    return folder() / WORKSPACE


def load(fresh: bool = False) -> dict:
    """{"assets": {ticker: prefs}, "labels": {ticker: {field: value}}} (read only)."""
    d = _read_json(_path(), fresh)
    return {"assets": d.get("assets") or {}, "labels": d.get("labels") or {}}


def _update(fn):
    p = _path()
    with user_lock():
        d = load(fresh=True)
        d = {"assets": dict(d["assets"]), "labels": dict(d["labels"])}
        fn(d)
        d["version"] = 1
        d["modified"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
        atomic_write(p, json.dumps(d, indent=1, sort_keys=True))


def assets() -> dict:
    """{ticker: prefs} of the personal cache (shared histories I use)."""
    return load()["assets"]


def add_assets(tickers, **prefs):
    """Add to the personal cache (prefs: auto_update, coverage). Existing
    preferences are kept unless given."""
    tickers = [t for t in tickers if t]
    if not tickers:
        return

    def fn(d):
        now = dt.date.today().isoformat()
        for t in tickers:
            cur = dict(d["assets"].get(t) or {"added": now, "auto_update": True})
            cur.update({k: v for k, v in prefs.items() if v is not None})
            d["assets"][t] = cur
    if all(t in assets() and all(assets()[t].get(k) == v for k, v in prefs.items()
                                 if v is not None) for t in tickers):
        return                                   # nothing to change: no write
    _update(fn)


def remove_assets(tickers):
    gone = set(tickers) & set(assets())
    if gone:
        _update(lambda d: [d["assets"].pop(t, None) for t in gone])


def set_pref(tickers, key: str, value):
    tickers = [t for t in tickers if t in assets()]
    if tickers:
        _update(lambda d: [d["assets"][t].__setitem__(key, value) for t in tickers])


def labels(ticker: str) -> dict:
    """My labels of an instrument (name, type, currency, sector, industry)."""
    return load()["labels"].get(ticker) or {}


def set_labels(ticker: str, values: dict):
    def fn(d):
        if values:
            d["labels"][ticker] = dict(values)
        else:
            d["labels"].pop(ticker, None)
    _update(fn)


# --- every user (shared-data housekeeping; never shown to a user) --------------------------
def _all_workspaces():
    try:
        dirs = [e for e in os.scandir(root()) if e.is_dir() and SPACE_RE.match(e.name)]
    except OSError:
        return
    for e in dirs:
        yield e.name, _read_json(Path(e.path) / WORKSPACE)


def used_by_anyone(ticker: str) -> bool:
    """True if any user's personal cache lists the shared history."""
    return any(ticker in (d.get("assets") or {}) for _, d in _all_workspaces())


def auto_update_everyone() -> list:
    """Shared histories that at least one user wants updated automatically
    (tools/update_cache.py, where users/ persists)."""
    out = set()
    for _, d in _all_workspaces():
        out |= {t for t, p in (d.get("assets") or {}).items() if p.get("auto_update", True)}
    return sorted(out)


def prune_anonymous(ttl_days: float = ANON_TTL_DAYS, now: float | None = None) -> int:
    """Delete the folders of anonymous sessions unchanged for `ttl_days`."""
    now = now or time.time()
    n = 0
    try:
        entries = list(os.scandir(root()))
    except OSError:
        return 0
    for e in entries:
        if e.is_dir() and e.name.startswith("s_") and SPACE_RE.match(e.name):
            try:
                newest = max([e.stat().st_mtime] + [p.stat().st_mtime
                                                    for p in Path(e.path).rglob("*")])
            except OSError:
                continue
            if now - newest > ttl_days * 86400:
                shutil.rmtree(e.path, ignore_errors=True)
                n += 1
    return n


def usage_bytes() -> int:
    """Bytes in the current user's private folder."""
    d = folder()
    try:
        return sum(p.stat().st_size for p in d.rglob("*") if p.is_file())
    except OSError:
        return 0
