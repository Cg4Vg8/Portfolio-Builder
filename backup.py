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

Imports are validated before anything is written: size, file names (no path
traversal: a fixed pattern), compression ratio (ZIP bombs), JSON structure,
tickers, Parquet content.
"""
from __future__ import annotations

import datetime as dt
import io
import json
import re
import zipfile

import pandas as pd

import cache_store as cs
import workspace as ws

SCHEMA = "portfolio-builder/workspace"
VERSION = 1
MAX_JSON = 20_000_000
MAX_ZIP = 100_000_000                 # compressed
MAX_UNZIPPED = 300_000_000
MAX_RATIO = 100                       # uncompressed / compressed, per member
MAX_FILES = 4000
_MEMBER_RE = re.compile(r"^(workspace\.json|imported/[A-Za-z0-9_^=&.-]{1,40}\.(parquet|json))$")
SETTINGS_KEYS = ("mk_start", "mk_end", "mk_base", "mk_rf_sel", "mk_rf", "mk_cons_on",
                 "mk_short", "mk_lo", "mk_lo_s", "mk_hi", "mk_gross", "mk_borrow",
                 "mk_limits_per", "mk_assets", "cat_cov", "cat_cov_start", "cat_cov_end",
                 "single_ext")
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


def export_config(state=None) -> dict:
    import analyses
    import watchlists as wl
    w = ws.load()
    pf = []
    for s in analyses.list_allocations():
        try:
            pf.append(analyses.load_allocation(s))
        except Exception:                                            # noqa: BLE001
            continue
    return {"schema": SCHEMA, "version": VERSION,
            "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "assets": w["assets"], "labels": w["labels"],
            "watchlists": [{k: v for k, v in wl.load(n).items()} for n in wl.names()],
            "portfolios": pf, "settings": _settings(state or {}),
            "imported": cs.private_tickers()}


def export_json(state=None) -> bytes:
    return json.dumps(export_config(state), indent=1, default=str).encode("utf-8")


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


# --- import ------------------------------------------------------------------------------
def _check_config(c) -> dict:
    if not isinstance(c, dict) or c.get("schema") != SCHEMA:
        raise ValueError("not a Portfolio Builder workspace backup")
    if not isinstance(c.get("version"), int) or c["version"] > VERSION:
        raise ValueError("made by a newer version of the app")
    for k, typ in (("assets", dict), ("labels", dict), ("watchlists", list),
                   ("portfolios", list), ("settings", dict), ("imported", list)):
        if not isinstance(c.get(k, typ()), typ):
            raise ValueError(f"'{k}' has the wrong type")
    for t, p in c.get("assets", {}).items():
        if not cs.is_valid_ticker(t) or not isinstance(p, dict):
            raise ValueError(f"invalid asset {t!r}")
    for t, lab in c.get("labels", {}).items():
        if not cs.is_valid_ticker(t) or not isinstance(lab, dict) or \
                any(f not in cs.INFO_FIELDS or not isinstance(v, str) for f, v in lab.items()):
            raise ValueError(f"invalid labels for {t!r}")
    for w in c.get("watchlists", []):
        if not (isinstance(w, dict) and isinstance(w.get("name"), str)
                and isinstance(w.get("tickers"), list)):
            raise ValueError("invalid watchlist")
    return c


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
        total, files = 0, {}
        for i in infos:
            if i.is_dir():
                continue
            if not _MEMBER_RE.match(i.filename) or ".." in i.filename:
                raise ValueError(f"unexpected file in the archive: {i.filename!r}")
            total += i.file_size
            if total > MAX_UNZIPPED or (i.compress_size and
                                        i.file_size / max(i.compress_size, 1) > MAX_RATIO
                                        and i.file_size > 1_000_000):
                raise ValueError("archive expands too much (refused)")
            with z.open(i) as f:
                data = f.read(i.file_size + 1)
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
        cfg = json.loads(raw_cfg.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"corrupt configuration ({e})") from None
    return _check_config(cfg), files


def _imported_frames(files: dict) -> dict:
    """{ticker: DataFrame} of the imported histories in the archive, checked."""
    out = {}
    for name, data in files.items():
        if not name.endswith(".parquet"):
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
        out[t] = df
    return out


def restore(cfg: dict, files: dict, replace: bool = False) -> dict:
    """Write a parsed backup into the current user's workspace. Existing items
    with the same name are kept and the restored ones renamed, unless
    `replace`. Returns a report: what was restored, what is available on the
    server and what must be downloaded (never downloaded here)."""
    import analyses
    import watchlists as wl
    frames = _imported_frames(files)             # validated before anything is written
    portfolios = [analyses.validate(p) for p in cfg.get("portfolios", [])]
    rep = {"watchlists": [], "portfolios": [], "imported": [], "skipped": []}
    have_imp = set(cs.private_tickers())
    for t, df in frames.items():
        if cs.is_core(t):                       # never replaces an official series
            rep["skipped"].append(f"import {t} (official core series of the app: not "
                                  "replaced; import it under another name)")
            continue
        if t in have_imp and not replace:
            rep["skipped"].append(f"import {t} (you already have one)")
            continue
        cs.save_imported(t, df)
        rep["imported"].append(t)
    assets = {t: p for t, p in cfg.get("assets", {}).items() if t not in frames}
    for t, p in assets.items():
        ws.add_assets([t], auto_update=bool(p.get("auto_update", True)),
                      coverage=p.get("coverage"))
    for t, lab in cfg.get("labels", {}).items():
        if replace or not ws.labels(t):
            ws.set_labels(t, lab)
    names = set(wl.names())
    for w in cfg.get("watchlists", []):
        name = w["name"]
        if name in names and not replace:
            name = f"{name} (restored)"
        rep["watchlists"].append(wl.save(name, w["tickers"])["name"])
    rep["portfolios"] = analyses.import_portfolios(portfolios, replace=replace)
    shared = set(cs.shared_tickers())
    rep["available"] = sorted(t for t in assets if t in shared)
    rep["missing"] = sorted(t for t in assets if t not in shared)
    rep["missing_imports"] = sorted(set(cfg.get("imported", [])) - set(frames)
                                    - set(cs.private_tickers()))
    rep["settings"] = cfg.get("settings") or {}
    return rep


def apply_pending(state):
    """Settings of a restored backup, written before the widgets exist (called
    at the top of the app run)."""
    s = state.pop(PENDING, None)
    if not s:
        return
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
            import ui
            ui.set_selection("mk_uni", v or [])
        state[k] = v
    state["mk_limits_ver"] = state.get("mk_limits_ver", 0) + 1


# --- the block in the Cache tab --------------------------------------------------------------
def render():
    import streamlit as st

    import market_update as mu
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
        st.download_button(f"⬇️ Download {f[0]} ({len(f[1]) / 1024:.0f} KB)", f[1], f[0], f[2],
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
        st.success(f"Restored: {len(rep['watchlists'])} watchlists, {len(rep['portfolios'])} "
                   f"portfolios, {len(rep['imported'])} imported histories, "
                   f"{len(rep['available'])} cache assets available on the server, settings.")
        for s in rep["skipped"]:
            st.caption(f"Skipped: {s}")
        if rep["missing_imports"]:
            st.warning("CSV imports not in this backup (restore a ZIP with data, or import "
                       "the files again): " + ", ".join(rep["missing_imports"]))
        if rep["missing"]:
            st.warning(f"To download ({len(rep['missing'])}): " + ", ".join(rep["missing"]))
            if st.button(f"⬇️ Download missing data ({len(rep['missing'])})",
                         key="btn_bk_missing"):
                bar = st.progress(0.0, text="Downloading...")
                stt = mu.update(rep["missing"], start=cs.history_start(cs.DEFAULT_PERIOD),
                                progress=lambda q, t: bar.progress(q, text=f"Downloading {t}"))
                rep["missing"] = sorted(stt["failed"])
                st.rerun()
