"""
The running server follows the code on disk.

Streamlit reloads the changed modules through the pages open at that moment. When a
new version arrives while nobody is connected, or while the only page is being
reloaded, the old modules stay in memory until the server restarts, and on Streamlit
Community Cloud a restart can delete private data. So the entry script calls check()
at every run, before importing anything of the app: one listing of the app folder.
"""
from __future__ import annotations

import importlib
import os
import sys
import threading
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent


def _sources() -> frozenset:
    """Name, date and size of every module of the app."""
    with os.scandir(ROOT) as files:
        return frozenset((f.name, f.stat().st_mtime_ns, f.stat().st_size)
                         for f in files if f.name.endswith(".py"))


@st.cache_resource(show_spinner=False)
def _state() -> dict:
    """Kept by Streamlit, not here: it outlives a reload of this module."""
    return {"seen": _sources(), "lock": threading.Lock()}


def _loaded() -> dict:
    """The modules of the app in memory, except this one and the entry script."""
    return {name: m for name, m in list(sys.modules.items())
            if name not in (__name__, "__main__") and getattr(m, "__file__", None)
            and Path(m.__file__).resolve().parent == ROOT}


def check() -> bool:
    """Forget the modules in memory if a source file changed since the last check: the
    imports that follow read the new ones. True if they were forgotten."""
    state = _state()
    with state["lock"]:
        try:
            now = _sources()
        except OSError:                             # a file replaced right now: next run
            return False
        if now == state["seen"]:
            return False
        old = _loaded()
        if any(getattr(m.__spec__, "_initializing", False) for m in old.values()):
            return False                            # another visit is importing: next run
        for name in old:
            sys.modules.pop(name, None)
        importlib.invalidate_caches()
        state["seen"] = now
    return True
