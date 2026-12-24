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
import contextvars
import datetime as dt
import errno
import functools
import hashlib
import itertools
import json
import os
import re
import secrets
import shutil
import threading
import time
from pathlib import Path

APP_DIR = Path(__file__).parents[1]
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


_BOUND: contextvars.ContextVar = contextvars.ContextVar("workspace_space", default=None)


@contextlib.contextmanager
def bound(name: str):
    """Run private-data operations of a worker thread as the workspace `name`
    (captured with space() in the session thread that started the work)."""
    if not SPACE_RE.match(str(name)):
        raise ValueError("invalid user space")
    token = _BOUND.set(name)
    try:
        yield name
    finally:
        _BOUND.reset(token)


def space() -> str:
    """The current user's space name (see the module doc). A worker thread
    without a Streamlit session must be bound explicitly (bound()); it never
    falls back to another workspace. Only the main thread of a command-line
    tool, with no session at all, uses "local"."""
    fixed = os.environ.get("OHLCV_USER_SPACE")
    if fixed:
        if not SPACE_RE.match(fixed):
            raise ValueError("OHLCV_USER_SPACE: letters, digits, _ and - only")
        return fixed
    b = _BOUND.get()
    if b is not None:
        return b
    ss = _session()
    if ss is None:
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("no workspace bound in this worker thread "
                               "(use workspace.bound(space()) from the session)")
        return "local"
    email = _email()
    if email:
        return "u_" + hashlib.sha256(email.encode()).hexdigest()[:16]
    if _SESSION_KEY not in ss:
        ss[_SESSION_KEY] = "s_" + secrets.token_hex(12)
    return ss[_SESSION_KEY]


def root() -> Path:
    return Path(os.environ.get("OHLCV_USERS_DIR") or APP_DIR / "users")


def folder(*parts: str, create: bool = False) -> Path:
    """users/<space>/<parts>; created only when `create` (reading never creates
    private data folders; synchronization sidecars may exist in users/.locks)."""
    s = space()
    if not SPACE_RE.match(s):
        raise ValueError("invalid user space")
    d = root().joinpath(s, *parts)
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


# --- files ------------------------------------------------------------------------------
_WRITES = itertools.count(1)
_write_count = 0


def note_write():
    """Count a write to stored data (see write_count)."""
    global _write_count
    _write_count = next(_WRITES)


def write_count() -> int:
    """Writes to stored data made by this process so far: part of the key of
    remembered tables (cache_store.cached_table)."""
    return _write_count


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
        note_write()                     # after the replace: no reader keeps the old copy


_HELD = threading.local()  # canonical lock path -> recursion depth in this thread
_OPEN_LOCK_FDS = set()


def _after_fork():
    # A forked child must not inherit the parent's reentrancy or keep its
    # advisory locks alive. Closing the child's descriptor does not unlock
    # the parent's open file description.
    global _HELD
    for fd in tuple(_OPEN_LOCK_FDS):
        with contextlib.suppress(OSError):
            os.close(fd)
    _OPEN_LOCK_FDS.clear()
    _HELD = threading.local()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


_LOCK_DIRS: set = set()        # lock folders known to exist (created once per process)


def lock_file(path: Path) -> Path:
    """Stable lock inode, outside any private folder that restore may replace.
    Never unlink a sidecar, even when idle: a waiter may already have it open.
    All participants must run the same locking protocol (restart on upgrade).
    """
    path, users = _canonical(path), _canonical(root())
    directory = users / ".locks" if path.is_relative_to(users) else path.parent / ".locks"
    key = hashlib.sha256(str(path).encode()).hexdigest()
    return directory / key


def _canonical(p) -> Path:
    """Absolute, case-normalised path WITHOUT touching the disk. Path.resolve()
    must not be used here: on Windows it can return the extended-length
    (\\\\?\\) form of a path while a folder on it is being created, which would
    give two threads two different lock files for the same path (no mutual
    exclusion)."""
    s = os.path.normcase(os.path.abspath(str(p)))
    s = s.removeprefix("\\\\?\\")
    return Path(s)


def _try_lock(fd):
    if os.name == "nt":
        import msvcrt
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock(fd):
    if os.name == "nt":
        import msvcrt
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_UN)


@contextlib.contextmanager
def locked(path: Path, timeout: float = 5.0):
    """Reentrant exclusive OS lock for threads/processes on one local filesystem.
    Ownership lasts until release/descriptor close, not a timestamp or lease.
    The OS releases a dead process's lock. Windows uses a one-byte range lock.
    """
    lock = lock_file(path)
    key = str(lock)
    held = getattr(_HELD, "d", None)
    if held is None:
        held = _HELD.d = {}
    if held.get(key):
        held[key] += 1
        try:
            yield
        finally:
            held[key] -= 1
        return
    if lock.parent not in _LOCK_DIRS:
        lock.parent.mkdir(parents=True, exist_ok=True)
        _LOCK_DIRS.add(lock.parent)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_RDWR, 0o600)
    except FileNotFoundError:                     # the folder was removed meanwhile
        lock.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(lock, os.O_CREAT | os.O_RDWR, 0o600)
    _OPEN_LOCK_FDS.add(fd)
    acquired = False
    try:
        # Windows range locking can lock beyond EOF; no mutable heartbeat or
        # file contents are needed on either platform.
        t0 = time.monotonic()
        while True:
            try:
                _try_lock(fd)
                acquired = True
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                if time.monotonic() - t0 >= timeout:
                    raise TimeoutError(f"{path.name} is busy, try again") from None
                time.sleep(0.01)
        held[key] = 1
        yield
    finally:
        held.pop(key, None)
        try:
            if acquired:
                _unlock(fd)
        finally:
            _OPEN_LOCK_FDS.discard(fd)
            os.close(fd)


@contextlib.contextmanager
def user_lock(timeout: float = 10.0, *, recover: bool = True):
    """One private workspace lock. Reads do not create a user data folder.
    Lock order: user lock first, then dataset write lock, never the reverse.
    On the outermost acquisition only, finish recovery of a dead restore
    before reading/writing private files. Nested steps of a live restore must
    never try to recover their own transaction.
    """
    active = getattr(_HELD, "users", None)
    if active is None:
        active = _HELD.users = set()
    # nested calls (every guarded read inside a composite one) only need the key:
    # the users folder and the space, without building paths
    key = (str(root()), space())
    if key in active:
        yield
        return
    home = folder()
    with locked(home / ".user", timeout):
        active.add(key)
        try:
            if recover and (home / ".restore").exists():
                from data import backup
                backup._recover_locked()
            yield
        finally:
            active.remove(key)


def consistent_read(fn):
    """Guard a private read (or local read-modify-write) against live restore.
    Composite readers should hold this across their complete snapshot.
    Never hold it around external downloads or UI rendering.
    """
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        with user_lock(timeout=30):
            return fn(*args, **kwargs)
    return wrapped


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
_KEYS = ("assets", "labels", "groups", "members")


def _path() -> Path:
    return folder() / WORKSPACE


@consistent_read
def load(fresh: bool = False) -> dict:
    """{"assets": {ticker: prefs}, "labels": {ticker: {field: value}},
    "groups": {group id: {"name", "benchmark"}}, "members": {ticker: [group ids]}}
    (read only). groups: my own index groups; members: my index memberships
    (to my groups or to shipped indices), private to this workspace."""
    d = _read_json(_path(), fresh)
    return {k: d.get(k) or {} for k in _KEYS}


def _update(fn):
    p = _path()
    with user_lock():
        d = load(fresh=True)
        d = {k: dict(d[k]) for k in _KEYS}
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
    have = assets()                              # one snapshot, not one per ticker
    want = {k: v for k, v in prefs.items() if v is not None}
    if all(t in have and all(have[t].get(k) == v for k, v in want.items())
           for t in tickers):
        return                                   # nothing to change: no write
    _update(fn)


def remove_assets(tickers):
    gone = set(tickers) & set(assets())
    if gone:
        _update(lambda d: [d["assets"].pop(t, None) for t in gone])


def set_pref(tickers, key: str, value):
    have = assets()
    tickers = [t for t in tickers if t in have]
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
        home = Path(e.path)
        # Cross-workspace scans must not wait for another user's lock while
        # holding our own. A busy/unfinished workspace is reported as unknown,
        # never interpreted as an empty membership when deleting shared data.
        try:
            with locked(home / ".user", timeout=0):
                data = None if (home / ".restore" / "COMPLETE").exists() else _read_json(home / WORKSPACE)
        except (OSError, TimeoutError):
            data = None
        yield e.name, data


def used_by_anyone(ticker: str) -> bool:
    """A busy workspace might reference the ticker: keep the shared file."""
    return any(d is None or ticker in (d.get("assets") or {}) for _, d in _all_workspaces())


def auto_update_everyone() -> list:
    """Shared histories that at least one user wants updated automatically
    (tools/update_cache.py, where users/ persists)."""
    out = set()
    for _, d in _all_workspaces():
        if d is None:  # skip an actively modified or unrecovered workspace
            continue
        out |= {t for t, p in (d.get("assets") or {}).items() if p.get("auto_update", True)}
    return sorted(out)


ACTIVITY = ".active"           # touched while a session uses its private folder
ACTIVITY_EVERY_S = 3600


def touch_activity(now: float | None = None) -> bool:
    """Mark the current user's private folder as in use (at most once an
    hour; never creates the folder: a session that has saved nothing has
    nothing to keep). A session that only reads its data for days is not
    pruned as inactive. Returns True when the marker was written."""
    d = folder()
    if not d.is_dir():
        return False
    marker = d / ACTIVITY
    now = now or time.time()
    try:
        if now - marker.stat().st_mtime < ACTIVITY_EVERY_S:
            return False
    except OSError:
        pass
    try:
        marker.touch()
        os.utime(marker, (now, now))
        return True
    except OSError:
        return False


def prune_anonymous(ttl_days: float = ANON_TTL_DAYS, now: float | None = None) -> int:
    """Delete the folders of anonymous sessions unused for `ttl_days`: no file
    changed and no activity mark (touch_activity) in that time."""
    now = now or time.time()
    n = 0
    try:
        entries = list(os.scandir(root()))
    except OSError:
        return 0
    for e in entries:
        if e.is_dir() and e.name.startswith("s_") and SPACE_RE.match(e.name):
            try:
                with locked(Path(e.path) / ".user", timeout=0):
                    newest = max([Path(e.path).stat().st_mtime] + [p.stat().st_mtime
                                 for p in Path(e.path).rglob("*")])
                    if now - newest > ttl_days * 86400:
                        shutil.rmtree(e.path)
                        n += 1
            except (OSError, TimeoutError):
                continue
    return n


@consistent_read
def usage_bytes() -> int:
    """Bytes in the current user's private folder."""
    d = folder()
    try:
        return sum(p.stat().st_size for p in d.rglob("*") if p.is_file())
    except OSError:
        return 0
