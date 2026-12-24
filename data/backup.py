"""
Workspace Backup & Restore (Cache tab): everything private of the current user
in one file, to keep it across restarts of a server without persistent storage
(Streamlit Community Cloud) or to move it to another computer.

Configuration (JSON, schema SCHEMA / version VERSION):
  assets      my cache: instruments and their preferences (auto update, coverage)
  labels      my names / types / currencies / sectors of instruments
  watchlists  my watchlists           portfolios  my saved portfolios
  settings    Markowitz inputs (currency, risk-free choice, dates, weight limits,
              short selling, selected assets) and download preferences
  imported    the names of my CSV imports
With data (ZIP): workspace.json + imported/<ticker>.parquet|json — my CSV
imports only: public prices are not included (they are downloaded again on
request, never automatically).

Restore = validate -> stage -> commit:
  validate  everything, before anything is written: archive (size, member
            names from a fixed pattern — no path traversal or absolute paths —,
            no symbolic links, no duplicate or encrypted members, compression
            ratio against ZIP bombs), JSON structure and types, tickers, names,
            preferences, Markowitz settings (currencies, dates, finite numbers
            in the ranges of the inputs), weight limits, watchlists, portfolios,
            imported histories (readable Parquet, finite prices, dated index
            without duplicates). One invalid item refuses the whole backup.
  stage     a copy of the user's private folder (.restore/), marked complete;
  commit    the writes, under the user's lock. Any error puts the copy back
            (rollback); a restore interrupted by a crash is rolled back the next
            time the app runs (recover()).
With "Replace" off nothing existing is overwritten or deleted: items whose
name is in use (ignoring case) are restored as "name (restored)",
"name (restored 2)"..., portfolios as "name (2)"..., an existing CSV import
or cache preference is kept. With "Replace" on, an item of the same name
(ignoring case) is replaced.
"""
from __future__ import annotations

import datetime as dt
import io
import json
import math
import re
import shutil
import stat
import zipfile

import pandas as pd

from data import cache_store as cs
from data import workspace as ws

SCHEMA = "portfolio-builder/workspace"
VERSION = 1
MAX_JSON = 20_000_000
MAX_ZIP = 100_000_000                 # compressed
MAX_UNZIPPED = 300_000_000
MAX_RATIO = 100                       # uncompressed / compressed, per member
MAX_FILES = 4000
_MEMBER_RE = re.compile(r"^(workspace\.json|imported/[A-Za-z0-9_^=&.-]{1,40}\.(parquet|json))$")
from engine.capm_settings import KEYS as CAPM_KEYS

SETTINGS_KEYS = ("mk_start", "mk_end", "mk_base", "mk_rf_sel", "mk_rf", "mk_cons_on",
                 "mk_short", "mk_lo", "mk_lo_s", "mk_hi", "mk_gross", "mk_borrow",
                 "mk_limits_per", "mk_assets", "cat_cov", "cat_cov_start", "cat_cov_end",
                 "single_ext", "cat_ext", "mk_adj_only") + CAPM_KEYS
_DATE_KEYS = ("mk_start", "mk_end", "cat_cov_start", "cat_cov_end")
PENDING = "_ws_restore_settings"


# --- export ------------------------------------------------------------------------------
def _settings(state) -> dict:
    out = {}
    for k in SETTINGS_KEYS:
        if k not in state:
            continue
        v = state[k]
        if isinstance(v, (dt.date, pd.Timestamp)):
            v = str(pd.Timestamp(v).date())
        elif k == "mk_limits_per":
            v = {t: list(x) for t, x in (v or {}).items()}
        elif isinstance(v, (set, tuple)):
            v = list(v)
        if isinstance(v, (str, int, float, bool, list, dict)) or v is None:
            out[k] = v
    return out


@ws.consistent_read
def export_config(state=None) -> dict:
    from data import saved_portfolios
    from data import watchlists as wl
    w = ws.load()
    pf = []
    for s in saved_portfolios.list_allocations():
        try:
            pf.append(saved_portfolios.load_allocation(s))
        except Exception:                                            # noqa: BLE001
            continue
    return {"schema": SCHEMA, "version": VERSION,
            "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "assets": w["assets"], "labels": w["labels"],
            "groups": w.get("groups", {}), "members": w.get("members", {}),
            "watchlists": [{k: v for k, v in wl.load(n).items()} for n in wl.names()],
            "portfolios": pf, "settings": _settings(state or {}),
            "imported": cs.private_tickers()}


def export_json(state=None) -> bytes:
    return json.dumps(export_config(state), indent=1, default=str).encode("utf-8")


@ws.consistent_read
def export_zip(state=None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("workspace.json", export_json(state))
        d = ws.folder("imported")
        for t in cs.private_tickers():
            for p in (d / f"{cs.file_stem(t)}.parquet", d / f"{cs.file_stem(t)}.json"):
                if p.exists():
                    z.write(p, f"imported/{p.name}")
    return buf.getvalue()


# --- import: validation -------------------------------------------------------------------
MAX_ITEMS = 5000
_RANGES = {"mk_rf": (-99.0, 1000.0), "mk_lo": (0.0, 100.0), "mk_lo_s": (-100.0, 100.0),
           "mk_hi": (-100.0, 200.0), "mk_gross": (100.0, 500.0), "mk_borrow": (0.0, 50.0)}
_BOOLS = ("mk_cons_on", "mk_short", "single_ext", "cat_ext", "mk_adj_only")
_ASSET_PREFS = ("added", "auto_update", "coverage")


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _check_settings(s: dict):
    from engine import capm_settings, fx
    capm_settings.validate_settings(s, cs.is_valid_ticker)
    for k, v in s.items():
        if k not in SETTINGS_KEYS or v is None:
            continue                                # unknown keys are not restored
        bad = f"setting {k}: invalid value {str(v)[:40]!r}"
        if k in _DATE_KEYS:
            try:
                d = pd.Timestamp(v)
            except (TypeError, ValueError):
                raise ValueError(bad) from None
            if not isinstance(v, str) or pd.isna(d) or not (1900 <= d.year <= 2200):
                raise ValueError(bad)
        elif k in _RANGES:
            lo, hi = _RANGES[k]
            if not (_num(v) and lo <= v <= hi):
                raise ValueError(bad)
        elif k in _BOOLS:
            if not isinstance(v, bool):
                raise ValueError(bad)
        elif k == "mk_base":
            if v not in fx.BASE_CURRENCIES:
                raise ValueError(bad)
        elif k == "mk_rf_sel":
            if not (isinstance(v, str) and 0 < len(v) <= 60):
                raise ValueError(bad)
        elif k == "cat_cov":
            if v not in cs.COVERAGE_CHOICES:
                raise ValueError(bad)
        elif k == "mk_assets":
            if not (isinstance(v, list) and len(v) <= MAX_ITEMS and all(
                    isinstance(t, str) and cs.is_valid_ticker(t) for t in v)):
                raise ValueError(bad)
        elif k == "mk_limits_per":
            if not isinstance(v, dict) or len(v) > MAX_ITEMS:
                raise ValueError(bad)
            for t, x in v.items():
                if not (cs.is_valid_ticker(t) and isinstance(x, list) and len(x) == 2
                        and all(b is None or (_num(b) and -100 <= b <= 200) for b in x)):
                    raise ValueError(f"setting mk_limits_per: invalid limits for {t!r}")
                if None not in x and x[0] > x[1]:
                    raise ValueError(f"setting mk_limits_per: min above max for {t!r}")


def _check_config(c) -> dict:
    from data import saved_portfolios
    from data import watchlists as wl
    if not isinstance(c, dict) or c.get("schema") != SCHEMA:
        raise ValueError("not a Portfolio Builder workspace backup")
    if not isinstance(c.get("version"), int) or isinstance(c["version"], bool) \
            or c["version"] > VERSION:
        raise ValueError("made by a newer version of the app")
    for k, typ in (("assets", dict), ("labels", dict), ("groups", dict), ("members", dict),
                   ("watchlists", list),
                   ("portfolios", list), ("settings", dict), ("imported", list)):
        if not isinstance(c.get(k, typ()), typ):
            raise ValueError(f"'{k}' has the wrong type")
        if len(c.get(k, ())) > MAX_ITEMS:
            raise ValueError(f"'{k}': too many items")
    for t, p in c.get("assets", {}).items():
        if not cs.is_valid_ticker(t) or not isinstance(p, dict):
            raise ValueError(f"invalid asset {t!r}")
        if "auto_update" in p and not isinstance(p["auto_update"], bool):
            raise ValueError(f"asset {t}: auto_update must be true or false")
        if p.get("coverage") is not None and p["coverage"] not in cs.COVERAGE_CHOICES:
            raise ValueError(f"asset {t}: unknown coverage {str(p['coverage'])[:40]!r}")
        if "added" in p and not isinstance(p["added"], str):
            raise ValueError(f"asset {t}: invalid date added")
    for t, lab in c.get("labels", {}).items():
        if not cs.is_valid_ticker(t) or not isinstance(lab, dict) or \
                any(f not in cs.INFO_FIELDS or not isinstance(v, str) or len(v) > 200
                    for f, v in lab.items()):
            raise ValueError(f"invalid labels for {t!r}")
    from data import index_groups
    index_groups.check_backup(c.get("groups", {}), c.get("members", {}), cs.is_valid_ticker)
    for w in c.get("watchlists", []):
        if not (isinstance(w, dict) and isinstance(w.get("name"), str)
                and isinstance(w.get("tickers"), list)):
            raise ValueError("invalid watchlist")
        wl._clean_name(w["name"])                   # ValueError: empty / too long
        if len(w["tickers"]) > wl.MAX_TICKERS or not all(
                isinstance(t, str) and cs.is_valid_ticker(t) for t in w["tickers"]):
            raise ValueError(f"watchlist '{w['name'][:40]}': invalid tickers")
    for p in c.get("portfolios", []):
        saved_portfolios.validate(p)
    if not all(isinstance(t, str) and cs.is_valid_ticker(t) for t in c.get("imported", [])):
        raise ValueError("invalid list of imported histories")
    _check_settings(c.get("settings") or {})
    return c


def _no_constant(x):
    raise ValueError(f"non-finite number {x}")       # NaN, Infinity: not JSON


def _is_link(i: zipfile.ZipInfo) -> bool:
    return stat.S_ISLNK(i.external_attr >> 16)


def parse(raw: bytes, filename: str = "") -> tuple:
    """(config, {member name: bytes}) of a backup (.json or .zip); ValueError
    with the reason if it is not valid. Nothing is written."""
    if raw[:4] == b"PK\x03\x04" or filename.lower().endswith(".zip"):
        if len(raw) > MAX_ZIP:
            raise ValueError("archive too large")
        try:
            z = zipfile.ZipFile(io.BytesIO(raw))
        except zipfile.BadZipFile:
            raise ValueError("not a valid ZIP archive") from None
        infos = z.infolist()
        if len(infos) > MAX_FILES:
            raise ValueError("too many files in the archive")
        names = [i.filename for i in infos]
        if len(set(names)) != len(names) or \
                len({n.casefold() for n in names}) != len(names):
            raise ValueError("duplicate files in the archive")
        total, files = 0, {}
        for i in infos:
            if i.is_dir():
                continue
            if not _MEMBER_RE.match(i.filename) or ".." in i.filename:
                raise ValueError(f"unexpected file in the archive: {i.filename!r}")
            if _is_link(i):
                raise ValueError(f"symbolic link in the archive: {i.filename!r}")
            if i.flag_bits & 0x1:
                raise ValueError("encrypted archive")
            total += i.file_size
            if total > MAX_UNZIPPED or (i.compress_size and
                                        i.file_size / max(i.compress_size, 1) > MAX_RATIO
                                        and i.file_size > 1_000_000):
                raise ValueError("archive expands too much (refused)")
            try:
                with z.open(i) as f:
                    data = f.read(i.file_size + 1)
            except (zipfile.BadZipFile, OSError, RuntimeError, ValueError):
                raise ValueError("corrupt archive") from None
            if len(data) != i.file_size:
                raise ValueError("corrupt archive")
            files[i.filename] = data
        if "workspace.json" not in files:
            raise ValueError("workspace.json missing from the archive")
        raw_cfg = files.pop("workspace.json")
    else:
        files, raw_cfg = {}, raw
    if len(raw_cfg) > MAX_JSON:
        raise ValueError("configuration too large")
    try:
        cfg = json.loads(raw_cfg.decode("utf-8-sig"), parse_constant=_no_constant)
    except (UnicodeDecodeError, ValueError) as e:
        raise ValueError(f"corrupt configuration ({e})") from None
    cfg = _check_config(cfg)
    files = _Files(files)
    files.frames = _imported_frames(files)          # the histories, checked here once
    return cfg, files


class _Files(dict):
    """The archive members, with the histories already checked by parse()
    (`frames`), so a restore in the same run does not decode them again."""
    frames: dict | None = None


def _import_time(files: dict, ticker: str):
    """When the history was imported originally (its metadata in the
    archive), so a restore does not present it as imported today."""
    try:
        meta = json.loads(files.get(f"imported/{cs.file_stem(ticker)}.json", b"{}"))
        when = str(meta.get("last_checked") or "")
        return when if pd.notna(pd.to_datetime(when, errors="coerce")) and when else None
    except (ValueError, TypeError, AttributeError):
        return None


def _imported_frames(files: dict) -> dict:
    """{ticker: DataFrame} of the imported histories in the archive, checked:
    readable Parquet, price columns only, numeric and finite, a dated index
    without duplicates, at least one positive Close."""
    out = {}
    for name, data in files.items():
        if name.endswith(".json"):
            try:
                meta = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                meta = None
            if not isinstance(meta, dict):
                raise ValueError(f"{name}: corrupt metadata")
            continue
        t = cs.ticker_of(name[len("imported/"):-len(".parquet")])
        if not cs.is_valid_ticker(t):
            raise ValueError(f"invalid ticker in the archive: {t!r}")
        try:
            df = pd.read_parquet(io.BytesIO(data))
        except Exception:                                            # noqa: BLE001
            raise ValueError(f"{t}: not a readable history") from None
        if "Close" not in df.columns or not set(df.columns) <= set(cs.PRICE_COLS) \
                or not isinstance(df.index, pd.DatetimeIndex) or df.empty:
            raise ValueError(f"{t}: not a price history")
        if df.index.has_duplicates or df.index.hasnans:
            raise ValueError(f"{t}: duplicate or missing dates")
        cs.check_prices(t, df)            # the rule of save_imported
        out[t] = df.sort_index()
    return out


# --- import: stage, commit, rollback -------------------------------------------------------
_STAGE = ".restore"
_DONE = "COMPLETE"
_IGNORE = shutil.ignore_patterns("*.lock", "*.tmp", _STAGE)


def _stage_dir():
    return ws.folder(_STAGE)


def _snapshot():
    """Copy of the user's private folder, marked complete only when whole."""
    home, st_ = ws.folder(create=True), _stage_dir()
    shutil.rmtree(st_, ignore_errors=True)
    shutil.copytree(home, st_ / "data", ignore=_IGNORE, copy_function=shutil.copy)
    ws.atomic_write(st_ / _DONE, "1")


def _rollback():
    """Put the staged copy back (every file of the user's folder as it was)."""
    home, data = ws.folder(), _stage_dir() / "data"
    try:
        for p in home.iterdir():
            if p.name == _STAGE or p.suffix in (".lock", ".tmp"):
                continue
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
        for p in data.iterdir():
            if p.is_dir():
                shutil.copytree(p, home / p.name, ignore=_IGNORE, copy_function=shutil.copy)
            else:
                shutil.copy(p, home / p.name)
    finally:
        ws.note_write()                  # after the files are back
    _drop()


def _drop():
    st_ = _stage_dir()
    (st_ / _DONE).unlink(missing_ok=True)       # first: an incomplete stage is never applied
    shutil.rmtree(st_, ignore_errors=True)


def _recover_locked() -> bool:
    """Finish crash recovery while owning the user lock; propagate failures so
    a normal reader/writer cannot accidentally use an unrecovered workspace."""
    st_ = _stage_dir()
    if not st_.exists():
        return False
    if (st_ / _DONE).exists():
        _rollback()
        return True
    _drop()                       # snapshot never completed: data untouched
    return False


def recover() -> bool:
    """Explicit startup recovery. Normal outer user-lock acquisitions also
    recover interrupted transactions before accessing private files."""
    if not _stage_dir().exists():
        return False
    try:
        with ws.user_lock(timeout=30, recover=False):
            return _recover_locked()
    except (OSError, TimeoutError, ValueError):
        return False


def _restored_name(name: str, taken: set) -> str:
    """name, "name (restored)", "name (restored 2)"... — the first not in
    `taken` (casefolded names, updated)."""
    out, n = name, 1
    while out.casefold() in taken:
        out = f"{name} (restored)" if n == 1 else f"{name} (restored {n})"
        n += 1
    taken.add(out.casefold())
    return out


def _apply(cfg, frames, portfolios, replace, times=None) -> dict:
    from data import saved_portfolios
    from data import watchlists as wl
    rep = {"watchlists": [], "portfolios": [], "imported": [], "skipped": [], "renamed": []}
    # an import named like a core series (e.g. ACWI before it became one) is
    # restored as "<T>-CSV", with the backup's references to it
    moved = {}
    for t in frames:
        if cs.is_core(t):
            moved[t] = cs.core_alias(t, set(frames) | set(moved.values()))
    if moved:
        frames = {moved.get(t, t): df for t, df in frames.items()}
        cfg = cs.rename_refs(cfg, moved, ())
        portfolios = [cs.rename_refs(p, moved) for p in portfolios]
        rep["renamed"] += [f"import {t} → {a} ({t} is now an official core series)"
                           for t, a in moved.items()]
    have_imp = set(cs.private_tickers())
    have_public = set(ws.assets()) - have_imp
    skipped_imports = set()
    for t, df in frames.items():
        if cs.is_core(t):                       # never replaces an official series
            rep["skipped"].append(f"import {t} (official core series of the app: not "
                                  "replaced; import it under another name)")
            continue
        if not replace and (t in have_imp or t in have_public):
            rep["skipped"].append(f"import {t} (existing private import or public asset: kept)")
            skipped_imports.add(t)
            continue
        cs.save_imported(t, df, imported_at=(times or {}).get(t))
        rep["imported"].append(t)
    assets = {t: p for t, p in cfg.get("assets", {}).items() if t not in frames}
    labels = {t: v for t, v in cfg.get("labels", {}).items() if t not in skipped_imports}

    def merge(d):
        now = dt.date.today().isoformat()
        for t, p in assets.items():
            if t in d["assets"] and not replace:
                continue                         # my preferences are kept
            cur = dict(d["assets"].get(t) or {"added": now, "auto_update": True})
            cur.update({k: p[k] for k in _ASSET_PREFS if p.get(k) is not None})
            d["assets"][t] = cur
        for t, lab in labels.items():
            if replace or not d["labels"].get(t):
                d["labels"][t] = {k: v for k, v in lab.items() if v}
        # my index groups: a group of the backup with the id or name of one of
        # mine is kept as mine (replace: the backup's wins)
        names = {v.get("name", "").casefold(): k for k, v in d["groups"].items()}
        ids = {}
        for k, v in groups.items():
            mine = k if k in d["groups"] else names.get(v["name"].casefold())
            if mine is not None and not replace:
                ids[k] = mine
                continue
            key = mine or k
            d["groups"][key] = {"name": v["name"], "benchmark": v.get("benchmark", "")}
            ids[k] = key
        for t, gids in members.items():
            have = list(d["members"].get(t) or []) if not replace else []
            for g in gids:
                g = ids.get(g, g)
                if g not in have:
                    have.append(g)
            if have:
                d["members"][t] = have
    groups, members = cfg.get("groups", {}), cfg.get("members", {})
    if assets or labels or groups or members:
        ws._update(merge)
    existing = {n.casefold() for n in wl.names()}
    done = set()                                 # names restored by this backup
    for w in cfg.get("watchlists", []):
        name = wl._clean_name(w["name"])
        if replace and name.casefold() not in done:
            new = name
            done.add(name.casefold())
        else:
            new = _restored_name(name, existing | done)
            done.add(new.casefold())
        if new != name:
            rep["renamed"].append(f"watchlist '{name}' → '{new}'")
        rep["watchlists"].append(wl.save(new, w["tickers"], overwrite=replace)["name"])
    rep["portfolios"] = saved_portfolios.import_portfolios(portfolios, replace=replace)
    rep["renamed"] += [f"portfolio '{p['name'].strip()}' → '{n}'"
                       for p, n in zip(portfolios, rep["portfolios"], strict=True)
                       if p["name"].strip() != n]
    shared = set(cs.shared_tickers())
    rep["available"] = sorted(t for t in assets if t in shared)
    rep["missing"] = sorted(t for t in assets if t not in shared)
    rep["missing_imports"] = sorted(set(cfg.get("imported", [])) - set(frames)
                                    - set(cs.private_tickers()))
    rep["settings"] = {k: v for k, v in (cfg.get("settings") or {}).items()
                       if k in SETTINGS_KEYS}
    return rep


def restore(cfg: dict, files: dict, replace: bool = False) -> dict:
    """Write a parsed backup into the current user's workspace, as one
    transaction (see the module docstring). Existing items with the same name
    are kept and the restored ones renamed, unless `replace`. Returns a report:
    what was restored, renamed, skipped, what is available on the server and
    what must be downloaded (never downloaded here)."""
    from data import saved_portfolios
    cfg = _check_config(cfg)                     # validate everything first
    frames = getattr(files, "frames", None)
    if frames is None:
        frames = _imported_frames(files)
    portfolios = [saved_portfolios.validate(p) for p in cfg.get("portfolios", [])]
    with ws.user_lock(timeout=30):
        recover()
        _snapshot()
        try:
            rep = _apply(cfg, frames, portfolios, replace,
                         {t: _import_time(files, t) for t in frames})
        except BaseException:
            _rollback()
            raise
        _drop()
    return rep


def apply_pending(state):
    """Settings of a restored backup, written before the widgets exist (called
    at the top of the app run)."""
    s = state.pop(PENDING, None)
    if not s:
        return
    from engine import capm_settings
    s = capm_settings.migrate_settings(dict(s))
    if any(k.startswith("mk_") for k in s):
        for k in list(state):
            if k in CAPM_KEYS or str(k).startswith(("mk_capm_erp_", "mk_capm_override_")):
                state.pop(k, None)
    for k, v in s.items():
        if k not in SETTINGS_KEYS:
            continue
        if k in _DATE_KEYS:
            try:
                v = pd.Timestamp(v).date()
            except (TypeError, ValueError):
                continue
        elif k == "mk_limits_per":
            v = {t: tuple(x) for t, x in (v or {}).items()}
        if k == "mk_assets":
            from app import ui
            ui.set_selection("mk_uni", v or [])
        state[k] = v
        if k in ("mk_capm_mapping", "mk_capm_premiums"):
            prefix = "mk_capm_override_" if k.endswith("mapping") else "mk_capm_erp_"
            for old in list(state):
                if str(old).startswith(prefix): state.pop(old, None)
            for t, x in v.items(): state[prefix+t] = x
    state["mk_limits_ver"] = state.get("mk_limits_ver", 0) + 1


# --- the block in the Cache tab --------------------------------------------------------------
def render():
    import streamlit as st

    from data import market_update as mu
    st.caption("Everything private to you — your cache list and preferences, labels, "
               "watchlists, saved portfolios, Markowitz settings and download preferences — "
               "in one file. **On Streamlit Community Cloud your workspace is lost when the "
               "app restarts**: export it and restore it later. *With data* adds your CSV "
               "imports (public prices are never included: they are downloaded again on "
               "request).")
    ss = st.session_state
    c1, c2 = st.columns(2)
    if c1.button("Prepare configuration backup (JSON)", key="btn_bk_json", width="stretch"):
        ss["_bk_file"] = ("workspace.json", export_json(ss), "application/json")
    if c2.button("Prepare backup with data (ZIP)", key="btn_bk_zip", width="stretch"):
        ss["_bk_file"] = ("workspace.zip", export_zip(ss), "application/zip")
    f = ss.get("_bk_file")
    if f:                                           # built on request, not on every rerun
        st.download_button(f":material/download: Download {f[0]} ({len(f[1]) / 1024:.0f} KB)", f[1], f[0], f[2],
                           key="dl_bk_file")
    up = st.file_uploader("Restore a workspace backup (.json or .zip)", type=["json", "zip"],
                          key="imp_ws")
    replace = st.checkbox("Replace items with the same name (otherwise kept, restored "
                          "ones renamed)", key="cache_bk_replace")
    if up is not None and st.button("Restore", key="btn_bk_restore", type="primary"):
        try:
            cfg, files = parse(up.getvalue(), up.name)
            rep = restore(cfg, files, replace)
            ss[PENDING] = rep.pop("settings")
            ss["_bk_report"] = rep
            st.rerun()
        except (ValueError, TimeoutError) as e:
            st.error(f"Not restored: {e}")
    rep = ss.get("_bk_report")
    if rep:
        from app.ui import count, failed_text
        st.success(f"Restored: {count(len(rep['watchlists']), 'watchlist')}, "
                   f"{count(len(rep['portfolios']), 'portfolio')}, "
                   f"{count(len(rep['imported']), 'imported history', 'imported histories')}, "
                   f"{count(len(rep['available']), 'cache asset')} available on the server, "
                   "settings.")
        for s in rep.get("renamed", []):
            st.caption(f"Renamed (a name already in use): {s}")
        for s in rep["skipped"]:
            st.caption(f"Skipped: {s}")
        if rep["missing_imports"]:
            st.warning("CSV imports not in this backup (restore a ZIP with data, or import "
                       "the files again): " + ", ".join(rep["missing_imports"]))
        if rep["missing"]:
            st.warning(f"To download ({len(rep['missing'])}): " + ", ".join(rep["missing"])
                       + (". Not downloaded: " + failed_text(rep["failed"]) + "."
                          if rep.get("failed") else ""))
            if st.button(f":material/download: Download missing data ({len(rep['missing'])})",
                         key="btn_bk_missing"):
                bar = st.progress(0.0, text="Downloading...")
                stt = mu.update(rep["missing"], start=cs.history_start(cs.DEFAULT_PERIOD),
                                progress=lambda q, t: bar.progress(q, text=f"Downloading {t}"))
                rep["missing"], rep["failed"] = sorted(stt["failed"]), stt["failed"]
                st.rerun()
        if st.button("Close this report", key="btn_bk_close"):
            ss.pop("_bk_report", None)
            st.rerun()
