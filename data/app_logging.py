"""
Centralized application logging (server log only, never shown in the app).

One logger tree, "portfolio_builder", with one stderr handler installed once
per process: Streamlit reruns, re-imports and every module asking for a
logger reuse it, so no line is ever printed twice. The root logger, Streamlit's
and third-party loggers (yfinance, urllib3...) are not touched.

Format: one line per event, UTC timestamp, level, event name, key=value fields

    2026-12-07T21:53:01Z INFO storage.summary core=13 missing=0 mismatch=0

Level: PORTFOLIO_LOG_LEVEL (DEBUG, INFO, WARNING, ERROR, CRITICAL; default
INFO). INFO is concise (startup, aggregate storage summary, download
summaries, recoveries); DEBUG adds per-series storage details and timings.

Privacy: values are redacted before they are written: e-mail addresses,
absolute or private workspace paths (users/<space>/...), user space names
(u_/s_ tokens) and anything that looks like a secret. Callers never pass
holdings, weights, imported file names or private labels.
"""
from __future__ import annotations

import logging
import math
import os
import re
import sys
import threading
import time

ROOT = "portfolio_builder"
ENV_LEVEL = "PORTFOLIO_LOG_LEVEL"
LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
_HANDLER_NAME = "portfolio_builder.stderr"
_lock = threading.Lock()

_REDACT = [
    (re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+"), "<email>"),
    # private workspace folders and the user space name inside them
    (re.compile(r"users[\\/][^\\/\s'\"]+"), "users/<space>"),
    (re.compile(r"\b[us]_[0-9a-f]{12,}\b"), "<space>"),
    # absolute paths (POSIX home/mount folders, Windows drives): keep the file name only
    (re.compile(r"(?:[A-Za-z]:)?(?:[\\/][^\\/\s'\":]+){2,}[\\/]([^\\/\s'\":]+)"), r"…/\1"),
    (re.compile(r"(?i)\b(token|secret|password|passwd|api[_-]?key|authorization)\b\s*[=:]\s*\S+"),
     r"\1=<redacted>"),
]


def redact(text) -> str:
    """The text with e-mails, private paths, space names and secrets removed."""
    s = str(text)
    for rx, repl in _REDACT:
        s = rx.sub(repl, s)
    return s


class _UTCFormatter(logging.Formatter):
    converter = time.gmtime

    def formatTime(self, record, datefmt=None):
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", self.converter(record.created))

    def format(self, record):
        return redact(super().format(record))    # message and traceback


def level_from_env(default: str = "INFO") -> int:
    name = str(os.environ.get(ENV_LEVEL, default) or default).strip().upper()
    return getattr(logging, name if name in LEVELS else default)


def configure(force_level: int | None = None) -> logging.Logger:
    """Install the single handler of the "portfolio_builder" tree (idempotent,
    thread safe) and apply the level from PORTFOLIO_LOG_LEVEL."""
    base = logging.getLogger(ROOT)
    with _lock:
        if not any(getattr(h, "name", None) == _HANDLER_NAME for h in base.handlers):
            h = logging.StreamHandler(sys.stderr)
            h.name = _HANDLER_NAME
            h.setFormatter(_UTCFormatter("%(asctime)s %(levelname)s %(message)s"))
            base.addHandler(h)
        base.propagate = False                   # never duplicated by the root logger
        base.setLevel(force_level if force_level is not None else level_from_env())
    return base


def get(name: str) -> logging.Logger:
    """The logger "portfolio_builder.<name>" (the handler is installed once)."""
    configure_once()
    return logging.getLogger(f"{ROOT}.{name}")


_configured = False


def configure_once():
    global _configured
    if not _configured:
        configure()
        _configured = True


def _fmt(v) -> str:
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.3f}".rstrip("0").rstrip(".")
    s = str(v)
    return f'"{s}"' if (" " in s or not s) else s


def event(logger: logging.Logger, level: int, name: str, /, **fields):
    """One structured line: "<event> key=value ..." (cheap when filtered out)."""
    if logger.isEnabledFor(level):
        logger.log(level, " ".join([name, *(f"{k}={_fmt(v)}" for k, v in fields.items())]))


class Timer:
    """with Timer() as t: ...; t.s = elapsed seconds (monotonic clock)."""

    def __enter__(self):
        self._t0 = time.perf_counter()
        self.s = 0.0
        return self

    def __exit__(self, *exc):
        self.s = time.perf_counter() - self._t0
        return False
