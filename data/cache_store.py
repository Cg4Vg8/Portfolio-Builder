"""
Local OHLCV cache for Yahoo Finance data.

Storage, same file layout everywhere (<TICKER>.parquet + <TICKER>.json):
  seed/                 core data shipped with the app, READ ONLY (13 series:
                        FX, risk-free rates, five benchmark ETFs; tools/build_seed.py)
  cache/                SHARED public histories downloaded from Yahoo / ECB / BoE:
                        one physical copy, whoever downloaded it
  users/<space>/imported/   PRIVATE CSV imports of one user (workspace.py)
Reading: my import, else cache/, else seed/ (a newer seed copy wins over an
older cache/ copy). My cache = core data + the shared histories listed in my
workspace (workspace.assets) + my imports: removing a history from my cache
removes it from my list; the shared file is deleted only when no user lists it.
Labels a user sets (name, type, currency, sector) live in the workspace too:
the shared metadata hold the provider's values only. OHLCV_NO_SEED=1 disables
the seed layer (tests). Legacy CSV caches are migrated on first read. Writes are
atomic (temporary file + os.replace).

Columns: OHLCV is the base. "Adj Close" and "Dividends" are optional extras,
stored only when requested (`extras=True`) or present in an imported file.
Once a ticker has the extras they are kept up to date on every refresh.

Update rules (get_data):
  * CSV-imported instruments are never fetched from Yahoo.
  * Missing cache or `force` -> full download.
  * Extras requested but not cached -> full download (Adj Close needs the whole
    history).
  * Cache already holds the last *completed* session of the ticker's exchange
    -> served from disk.
  * Otherwise only the missing days are downloaded. The download starts on the
    last cached day, so one day overlaps: if Yahoo's Close (or Adj Close) for
    that day differs from the cached one, the history was re-adjusted (split,
    or dividend for Adj Close) and the whole history is re-downloaded.
  * Bars of sessions that have not closed yet are never stored, so an intraday
    (partial) bar cannot get stuck in the cache.

Euro-area tickers (.MI, .PA, .DE, ...):
  * Their history is requested from Yahoo starting on 2002-01-01 (a start
    before that is moved forward), so nothing older is ever downloaded: before
    euro cash Yahoo mixes old-currency dividends (e.g. lire) with euro prices,
    which corrupts Adj Close. Nothing is dropped after the download.
  * A cache written by an older version that still holds earlier rows is
    flagged stale and fully re-downloaded (from 2002) on its next use.

Data hygiene (save_cache), any market:
  * A dividend worth half the share price or more is ignored as a data error
    and Adj Close is rebuilt from Close + the remaining dividends.
"""
import contextlib
import contextvars
import copy
import datetime
import functools
import importlib
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from data import workspace as ws


class _LazyModule:
    """Imports a module on first attribute access (yfinance costs ~0.75 s at
    start-up and is needed only to download). Attributes set on the proxy (e.g.
    a test's fake download) take precedence over the module's."""

    def __init__(self, name):
        self._name, self._mod = name, None

    def __getattr__(self, attr):
        if self._mod is None:
            self._mod = importlib.import_module(self._name)
        return getattr(self._mod, attr)


yf = _LazyModule("yfinance")
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)

CACHE_DIR = Path(__file__).parents[1] / "cache"
CACHE_DIR.mkdir(exist_ok=True)

# Risk-free rate series kept in the cache like any history (Close = quote in % p.a.);
# the Markowitz tab takes r_f from the one of the analysis currency.
RISK_FREE_INFO = {
    "ESTR": {"name": "€STR — euro short-term rate", "type": "Risk-free",
             "currency": "EUR", "exchange": "ECB"},
    "^IRX": {"name": "13-week US Treasury bill (^IRX)", "type": "Risk-free",
             "currency": "USD"},
    "SONIA": {"name": "SONIA — sterling overnight index average", "type": "Risk-free",
              "currency": "GBP", "exchange": "Bank of England"},
}
# downloaded from the central bank (rates.OFFICIAL_DOWNLOADS), not from Yahoo
CB_SERIES = {"ESTR": "ECB", "SONIA": "Bank of England"}

SCHEMA_VERSION = 3          # 3 = Parquet storage
# lossless ZSTD level 3: 29% smaller than Snappy on the shipped data, same read
# speed; levels 6 and 9 save 1-3% more at 1.3-2.2x the write time
PARQUET_OPTS = {"compression": "zstd", "compression_level": 3}
OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]
EXTRA_COLS = ["Adj Close", "Dividends"]                  # optional
PRICE_COLS = ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends"]
RECHECK_MINUTES = 60        # min. gap between two empty incremental checks
ADJ_RTOL = 1e-4             # tolerance when comparing the overlapping day

# --- Tickers -------------------------------------------------------------------
# Yahoo symbols: letters/digits plus . - ^ = & (e.g. ENI.MI, BRK-B, ^GSPC,
# EURUSD=X, M&M.NS). Anything else (spaces, commas, slashes...) is rejected,
# which also keeps file names safe.
_TICKER_RE = re.compile(r"^[A-Z0-9^][A-Z0-9.\-=^&]{0,24}$")
_HEADER_WORDS = {"TICKER", "TICKERS", "SYMBOL", "SYMBOLS", "NAME"}


def is_valid_ticker(ticker: str) -> bool:
    return bool(_TICKER_RE.match(ticker or ""))


def normalize_tickers(items) -> tuple:
    """
    Split/clean user input into tickers.
    `items` is a string ("ENI.MI, RACE.MI aapl") or an iterable of strings.
    Returns (valid, invalid), both de-duplicated and in input order.
    """
    if isinstance(items, str):
        items = [items]
    tokens = []
    for it in items:
        tokens += re.split(r"[,;\s]+", str(it).strip().upper())
    valid, invalid = [], []
    for t in dict.fromkeys(tokens):
        if not t or t in _HEADER_WORDS:
            continue
        (valid if is_valid_ticker(t) else invalid).append(t)
    return valid, invalid


# --- Exchange calendar (approximation) ---------------------------------------
class _NYSECalendar(AbstractHolidayCalendar):
    rules = [
        Holiday("New Year", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01",
                observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


_NYSE_HOLIDAYS = set(
    _NYSECalendar().holidays(start="1990-01-01", end="2040-12-31").date
)

# suffix -> (timezone, session close + publishing buffer)
_EXCHANGES = {
    "US": ("America/New_York", datetime.time(16, 30)),
    "L": ("Europe/London", datetime.time(17, 0)),
    "T": ("Asia/Tokyo", datetime.time(15, 30)),
    "HK": ("Asia/Hong_Kong", datetime.time(16, 40)),
    "AX": ("Australia/Sydney", datetime.time(16, 40)),
    "TO": ("America/Toronto", datetime.time(16, 30)),
}
_DEFAULT_EXCHANGE = ("Europe/Rome", datetime.time(18, 0))   # .MI .PA .DE .AS ...
_INDEX_MARKET = {"^FTSE": "L"}          # index levels computed on a non-US exchange


def _utc(now=None) -> pd.Timestamp:
    """`now` (default: current time) as a UTC timestamp; naive = UTC."""
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    return now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")


def _exchange(ticker: str):
    if ticker in _INDEX_MARKET:
        m = _INDEX_MARKET[ticker]
        return m, _EXCHANGES[m]
    if "." not in ticker or ticker.startswith("^"):
        return "US", _EXCHANGES["US"]
    suffix = ticker.rsplit(".", 1)[1]
    return suffix, _EXCHANGES.get(suffix, _DEFAULT_EXCHANGE)


CB_EXPECTED_AFTER = datetime.time(16, 0)    # Frankfurt, London; before the 18:15 Rome update


# market -> provider with the same holidays (rates.publication_holidays)
_HOLIDAYS_OF = {"ESTR": "ESTR", "DE": "ESTR", "MI": "ESTR", "SONIA": "SONIA", "L": "SONIA"}


def _market(ticker: str) -> str:
    """Whose calendar `ticker` follows: a series of CB_SERIES or an exchange."""
    return ticker if ticker in CB_SERIES else _exchange(ticker)[0]


@functools.lru_cache(maxsize=256)
def _closed_weekdays(market: str, year: int) -> frozenset:
    """Weekdays of `year` without a session of `market` (central-bank series:
    without a publication). From the official calendars of 2026 and 2027:
    Frankfurt closes on the TARGET holidays and on 24 and 31 December; Milan did
    the same, and on 15 August, until 2026 and trades on those days from 2027;
    London closes on its bank holidays (half days are sessions). The other
    exchanges have no entry: a closure taken for a session costs one request, a
    session taken for a closure would arrive a day late."""
    if market == "US":
        return frozenset(d for d in _NYSE_HOLIDAYS if d.year == year)
    if market not in _HOLIDAYS_OF:
        return frozenset()
    from engine import rates
    days = set(rates.publication_holidays(_HOLIDAYS_OF[market], year, year).tolist())
    if market == "DE" or (market == "MI" and year <= 2026):
        days |= {datetime.date(year, 12, 24), datetime.date(year, 12, 31)}
    if market == "MI" and year <= 2026:
        days.add(datetime.date(year, 8, 15))
    return frozenset(days)


def is_session_day(ticker: str, day: datetime.date) -> bool:
    """The market of `ticker` has a session (a central bank: a publication) on
    `day`: neither a weekend nor a known holiday."""
    return day.weekday() < 5 and day not in _closed_weekdays(_market(ticker), day.year)


_SESSION_MEMO: dict = {}
_ONE_DAY = datetime.timedelta(days=1)


def _per_minute(ticker: str, t: pd.Timestamp, compute, *of):
    """compute(), remembered per market, minute of `t` (UTC) and `of`: every
    ticker of one exchange has the same answer (a table of hundreds of titles
    asks once per exchange). Session closes and publication times are whole
    minutes, so the minute is exact."""
    key = (_market(ticker), t.value // 60_000_000_000, *of)       # t.floor() takes 18 µs
    hit = _SESSION_MEMO.get(key)
    if hit is None:
        if len(_SESSION_MEMO) > 4096:
            _SESSION_MEMO.clear()
        hit = _SESSION_MEMO[key] = compute()
    return hit


def expected_last_session(ticker: str, now=None) -> pd.Timestamp:
    """_expected_last_session, computed once per market and minute."""
    t = _utc(now)
    return _per_minute(ticker, t, lambda: _expected_last_session(ticker, t))


def _session_before(ticker: str, day: datetime.date, sessions: int = 1) -> datetime.date:
    """The n-th session of the ticker's market before `day`."""
    for _ in range(sessions):
        day -= _ONE_DAY
        while not is_session_day(ticker, day):
            day -= _ONE_DAY
    return day


def _expected_last_session(ticker: str, now=None) -> pd.Timestamp:
    """
    Date of the most recent session of the ticker's exchange that has already
    closed (days without a session: see is_session_day). €STR for a day is
    published by the ECB the next TARGET day at 08:00 CET, but its data API can
    lag several hours (2026-12-08: Monday's value still missing at 13:07 CET):
    it is expected from CB_EXPECTED_AFTER, Frankfurt time. SONIA for a day is
    published by the Bank of England the next London business day and reaches
    its database a few days later: the value of three business days before is
    expected from CB_EXPECTED_AFTER, London time.
    """
    if ticker == "SONIA":                               # counted from the day itself
        tz, due, back = "Europe/London", CB_EXPECTED_AFTER, 3
    elif ticker in CB_SERIES:
        # the last publication day carries the value of the business day before:
        # on a weekend the latest is Thursday's (Friday's comes out on Monday)
        tz, due, back = "Europe/Berlin", CB_EXPECTED_AFTER, 2
    else:
        (tz, due), back = _exchange(ticker)[1], 1
    local = _utc(now).tz_convert(tz)
    day = local.date() if local.time() >= due else local.date() - _ONE_DAY     # the last one due
    return pd.Timestamp(_session_before(
        ticker, day if ticker == "SONIA" else day + _ONE_DAY, back))


AWAIT_HOURS = 12        # a session closed since less than this: the next update brings it
MISSING_OK = 2          # sessions the source may lack before the history is Stale
NOT_CURRENT = ("Update due", "No data yet", "Stale", "Update failed")   # without the last session


def behind(ticker: str, to, asked=None, now=None) -> str:
    """Where a public history that ends on `to` stands; `asked`: the last
    session its source was asked for and did not have (meta["empty_check"]).
      ""             it holds the last expected session
      "Update due"   that session closed (or was published) less than AWAIT_HOURS
                     ago and nothing older is missing: the next update brings it
      "No data yet"  the source was asked for it and had no price
      "Stale"        an update is late, or the source has had nothing for more
                     than MISSING_OK sessions."""
    to, asked, t = as_date(to), as_date(asked), _utc(now)
    if pd.isna(to):
        return "Stale"
    exp = expected_last_session(ticker, t)
    if to >= exp:
        return ""
    return _per_minute(ticker, t, lambda: _behind(ticker, to, asked, exp, t), to, asked, exp)


def _behind(ticker: str, to, asked, exp, now) -> str:
    if to < pd.Timestamp(_session_before(ticker, exp.date(), MISSING_OK)):
        return "Stale"
    if pd.notna(asked) and asked >= exp:
        return "No data yet"
    complete = to if pd.isna(asked) else max(to, asked)       # up to there nothing is late
    recent = expected_last_session(ticker, now - pd.Timedelta(hours=AWAIT_HOURS)) < exp
    return ("Update due" if recent and complete >= pd.Timestamp(_session_before(ticker, exp.date()))
            else "Stale")


# one ticker per calendar: the known exchanges, those with holidays of their own, any other
_CALENDARS = ("X", *(f"X.{m}" for m in (*_EXCHANGES, "DE", "MI", "PA") if m != "US"), *CB_SERIES)
_DUE_MEMO: dict = {}


def _sessions_due(now=None) -> tuple:
    """All that the state of the stored histories (see behind) takes from the time: the
    day, the last session due on every calendar and whether it closed less than
    AWAIT_HOURS ago. It changes a few times a day; worked out once a minute."""
    now = _utc(now)
    minute = now.value // 60_000_000_000
    hit = _DUE_MEMO.get(minute)
    if hit is None:
        before = now - pd.Timedelta(hours=AWAIT_HOURS)
        hit = (now.date(), datetime.date.today(),
               *(expected_last_session(t, at).value for t in _CALENDARS for at in (now, before)))
        _DUE_MEMO.clear()
        _DUE_MEMO[minute] = hit
    return hit


GAP_DAYS = 30


def recent_gaps(ticker: str, index: pd.DatetimeIndex) -> list:
    """Sessions of the last GAP_DAYS days of a history without a price: the
    source had none (Yahoo sometimes sends an empty bar). Stocks, ETFs and funds
    of the markets whose holidays are known: New York, London, Frankfurt, Milan."""
    if (_market(ticker) not in ("US", "L", "DE", "MI") or ticker.startswith("^")
            or "=" in ticker or re.search(r"-[A-Z]{3}$", ticker) or len(index) < 2):
        return []                                      # BTC-USD, EURUSD=X, ^IRX: other calendars
    day, first = index.max().date(), index.min().date()
    first = max(first, day - datetime.timedelta(days=GAP_DAYS))
    have = set(index[-2 * GAP_DAYS:].date)
    out = []
    while day > first:
        if day not in have and is_session_day(ticker, day):
            out.append(str(day))
        day -= _ONE_DAY
    return out[::-1]


# --- Files -----------------------------------------------------------------------
# Windows device names: no file may be called CON.*, NUL.*, COM1.* ... (CON.DE =
# Continental), so those tickers are stored as _CON.DE.*
_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
             *(f"LPT{i}" for i in range(1, 10))}


def file_stem(ticker: str) -> str:
    return "_" + ticker if ticker.split(".")[0].upper() in _RESERVED else ticker


def ticker_of(stem: str) -> str:
    return stem[1:] if stem.startswith("_") and stem[1:].split(".")[0].upper() in _RESERVED else stem


def _paths(ticker: str):
    """Files in the shared cache/ (public histories): (parquet, json, legacy
    csv). Extensions are appended, never substituted: Path.with_suffix() would
    turn 'ENI.MI' into 'ENI.csv'."""
    s = file_stem(ticker)
    return (CACHE_DIR / f"{s}.parquet", CACHE_DIR / f"{s}.json", CACHE_DIR / f"{s}.csv")


def _private_paths(ticker: str):
    """(parquet, json) of the current user's CSV import of `ticker`."""
    from data import workspace as ws
    d = ws.folder("imported")
    s = file_stem(ticker)
    return d / f"{s}.parquet", d / f"{s}.json"


@ws.consistent_read
def is_private(ticker: str) -> bool:
    """True if `ticker` is one of the current user's CSV imports."""
    return _private_paths(ticker)[0].exists()


SEED_DIR = Path(__file__).parents[1] / "seed"


def _seed_dir():
    """The read-only seed layer, or None (missing, or OHLCV_NO_SEED=1)."""
    if os.environ.get("OHLCV_NO_SEED") == "1" or SEED_DIR is None:
        return None
    d = Path(SEED_DIR)
    return d if d.is_dir() else None


def _in_seed(ticker: str) -> bool:
    d = _seed_dir()
    return d is not None and (d / f"{file_stem(ticker)}.parquet").exists()


def is_core(ticker: str) -> bool:
    """Official core series (exchange rates, risk-free rates):
    never replaced by a user's CSV import."""
    from data import indices
    return ticker in CB_SERIES or ticker in indices.core_tickers() or _in_seed(ticker)


# Storage layers of one dataset. A dataset is a Parquet file and its JSON
# metadata IN THE SAME FOLDER: the two are always resolved as a pair, never
# picked independently (a JSON without its Parquet — "orphan" — is ignored).
#   private  my CSV import (users/<space>/imported/), never for a core series
#   cache    the shared, writable cache/ (public histories)
#   seed     the read-only seed/ shipped with the app (core series)
# Operational state of a seed dataset (last check, last failure, ...) is kept
# in cache/<stem>.state.json, never in seed/ and never mixed with the dataset
# metadata (rows, from, to, digest, ...), which only save_cache writes, together
# with its Parquet file.
STRUCTURAL = ("schema", "rows", "from", "to", "last_close", "columns", "digest", "saved",
              "imported", "gaps")
STATE_SUFFIX = ".state.json"


def _layer_candidates(ticker: str) -> dict:
    """{layer: (parquet, json)} of the layers that hold the Parquet file."""
    out = {}
    st = file_stem(ticker)
    ppq, pjs = _private_paths(ticker)
    if ppq.exists() and not is_core(ticker):
        out["private"] = (ppq, pjs)
    pq, js, _ = _paths(ticker)
    if pq.exists():
        out["cache"] = (pq, js)
    d = _seed_dir()
    if d is not None and (d / f"{st}.parquet").exists():
        out["seed"] = (d / f"{st}.parquet", d / f"{st}.json")
    return out


def _prefer_seed(cache_meta: dict, seed_meta: dict) -> bool:
    """Choose between the shared copy and the seed copy of one dataset:
    a copy that starts earlier (a longer history) is never hidden; otherwise the
    later last date wins; with the same dates a correction (different digest)
    saved later wins; identical data: the shared copy."""
    c_from, s_from = str(cache_meta.get("from") or ""), str(seed_meta.get("from") or "")
    c_to, s_to = str(cache_meta.get("to") or ""), str(seed_meta.get("to") or "")
    if c_from and s_from and c_from < s_from:
        return False
    if c_to != s_to:
        return s_to > c_to
    if s_from and c_from and s_from < c_from:
        return True
    return (seed_meta.get("digest") != cache_meta.get("digest")
            and str(seed_meta.get("saved") or "") > str(cache_meta.get("saved") or ""))


def storage_stamp() -> tuple:
    """A cheap fingerprint of everything a metadata table reads: the number of
    writes made by this process (workspace.write_count), the folders of the
    shared cache, the seed, my workspace and my imports (every write is an
    atomic replace or a delete, which changes the folder: writes of other
    processes), my workspace file, the user space and what the freshness
    depends on (_sessions_due)."""
    out = [ws.space(), ws.write_count(), _sessions_due()]
    for p in (CACHE_DIR, _seed_dir(), ws.root(), ws.folder(), ws.folder("imported"),
              ws.folder() / ws.WORKSPACE):
        try:
            s = p.stat()
            out.append((str(p), s.st_mtime_ns, s.st_size))
        except (OSError, AttributeError, TypeError):
            out.append((str(p), None))
    return tuple(out)


def cached_table(fn):
    """Decorator for a read-only table (DataFrame) built from stored metadata:
    built under the user's read lock and one storage snapshot (each dataset
    resolved once), then remembered until storage_stamp changes. The Catalog,
    Markowitz and Black-Litterman tabs rebuild such tables on every
    interaction, which otherwise reads the metadata of every instrument each
    time. Callers get a copy. Unhashable arguments (a DataFrame) are not
    remembered."""
    memo, lock = {}, threading.Lock()

    def build(*args, **kwargs):
        with composite_read():
            return fn(*args, **kwargs)

    def hashable(v):
        return tuple(v) if isinstance(v, list) else v

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        try:
            key = (storage_stamp(), tuple(hashable(a) for a in args),
                   tuple(sorted((k, hashable(v)) for k, v in kwargs.items())))
            hash(key)
        except TypeError:
            return build(*args, **kwargs)
        with lock:
            table = memo.get(key)
        if table is None:
            table = build(*args, **kwargs)
            with lock:
                if len(memo) >= 16:
                    memo.clear()
                memo[key] = table
        if isinstance(table, (pd.DataFrame, list, dict)):
            return table.copy()
        return table

    wrapped.cache_clear = memo.clear
    return wrapped


_SNAPSHOT = contextvars.ContextVar("read_snapshot", default=None)


@contextlib.contextmanager
def snapshot():
    """Resolve each dataset and read its metadata once for the duration of a
    composite read (a table, a panel of returns, one run of the app page): the
    layer chosen for a ticker is remembered instead of probing
    private/cache/seed files again on every access. Any write of this process,
    from any thread (a download worker, a legacy cache converted on reading),
    clears what was remembered (workspace.write_count); writes of other
    processes are seen by the next snapshot. Nested blocks share the outer
    one."""
    if _SNAPSHOT.get() is not None:
        yield
        return
    token = _SNAPSHOT.set({"_writes": ws.write_count()})
    try:
        yield
    finally:
        _SNAPSHOT.reset(token)


def _stored_data_changed():
    """A dataset is being written or deleted: remembered tables are rebuilt
    and every snapshot forgets what it resolved (workspace.note_write)."""
    ws.note_write()


def _snapshot_memo():
    """The current snapshot's memo (None outside a snapshot), emptied when
    this process wrote stored data since it was filled."""
    memo = _SNAPSHOT.get()
    if memo is not None:
        writes = ws.write_count()
        if memo.get("_writes") != writes:
            memo.clear()
            memo["_writes"] = writes
    return memo


@contextlib.contextmanager
def composite_read():
    """Many metadata reads as one: the user's read lock taken once (not once
    per read, about 1 ms each on Windows) and each dataset resolved once.
    For a loop over titles while a table is built — never around a download
    or the rendering of widgets."""
    with ws.user_lock(timeout=30), snapshot():
        yield


def _resolve(ticker: str):
    """(layer, parquet, json) of the dataset to read; layer None (and the
    cache/ paths, where a download would go) when nothing is stored."""
    memo = _snapshot_memo()
    if memo is None:
        return _resolve_now(ticker)
    hit = memo.get(ticker)
    if hit is None:
        hit = memo[ticker] = _resolve_now(ticker)
    return hit


def _resolve_now(ticker: str):
    c = _layer_candidates(ticker)
    if "private" in c:
        return ("private",) + c["private"]
    if "cache" in c and "seed" in c:
        layer = "seed" if _prefer_seed(_layer_meta(*c["cache"]),
                                       _layer_meta(*c["seed"])) else "cache"
        return (layer,) + c[layer]
    for layer in ("cache", "seed"):
        if layer in c:
            return (layer,) + c[layer]
    return (None,) + _paths(ticker)[:2]


def _read_paths(ticker: str):
    """(parquet, json) of the dataset to READ: one coherent pair of one layer."""
    return _resolve(ticker)[1:]


def _state_path(ticker: str) -> Path:
    return CACHE_DIR / f"{file_stem(ticker)}{STATE_SUFFIX}"


GENERATION_KEY = b"pb_generation"


def _pq_summary(path):
    """(rows, columns, generation) from the Parquet footer (no data read).
    `generation` is the digest save_cache stamped into the file (None for files
    written before the stamp existed)."""
    import pyarrow.parquet as pqt
    md = pqt.ParquetFile(path).metadata
    names = [n for n in md.schema.names if n in PRICE_COLS]
    gen = (md.metadata or {}).get(GENERATION_KEY)
    return md.num_rows, names, gen.decode() if gen else None


def _write_parquet(path: Path, df: pd.DataFrame, generation: str):
    """Write `df` to `path` with `generation` in the footer: the JSON written
    next to it carries the same value as its digest, so a reader detects a pair
    left half-written by a crash (_layer_meta) even when the row count agrees."""
    import pyarrow as pa
    import pyarrow.parquet as pqt
    table = pa.Table.from_pandas(df)
    table = table.replace_schema_metadata(
        {**(table.schema.metadata or {}), GENERATION_KEY: generation.encode()})
    pqt.write_table(table, path, compression=PARQUET_OPTS["compression"],
                    compression_level=PARQUET_OPTS["compression_level"])


_LAYER_MEMO: dict = {}


def _stamp(p: Path):
    try:
        st_ = p.stat()
        return st_.st_mtime_ns, st_.st_size
    except OSError:
        return None


def _layer_meta(pq: Path, js: Path) -> dict:
    """The metadata of the dataset in (pq, js), checked against its Parquet
    file: missing, corrupt or inconsistent metadata (row count differs, no last
    date) is rebuilt from the Parquet file itself (READ ONLY result)."""
    key = (str(pq), _stamp(pq), _stamp(js))
    hit = _LAYER_MEMO.get(key)
    if hit is not None:
        return hit
    try:
        raw = _memo_read(js, _json_reader)
    except Exception:                                                # noqa: BLE001
        raw = None
    meta = raw if isinstance(raw, dict) else {}
    try:
        rows, cols, gen = _memo_read(pq, _pq_summary, "column")
    except Exception:                                                # noqa: BLE001
        rows, cols, gen = None, None, None
    stale = gen is not None and meta.get("digest") != gen     # pair from two generations
    if rows is not None and (stale or meta.get("rows") != rows or not meta.get("to")):
        meta = dict(meta)
        try:
            idx = _memo_read(pq, _read_index, "column").index
            close = _memo_read(pq, _COLUMN_READERS["Close"], "column")
            meta.update({"rows": rows, "columns": cols,
                         "from": str(idx.min().date()) if rows else None,
                         "to": str(idx.max().date()) if rows else None,
                         "last_close": float(close["Close"].iloc[-1])
                         if rows and "Close" in close else None,
                         "gaps": recent_gaps(ticker_of(pq.stem), idx)
                         if rows and not meta.get("imported") else [],
                         "meta_rebuilt": True})
            if gen is not None:
                meta["digest"] = gen
            meta.setdefault("schema", SCHEMA_VERSION)
        except Exception:                                            # noqa: BLE001
            pass
    if len(_LAYER_MEMO) > 2048:
        _LAYER_MEMO.clear()
    _LAYER_MEMO[key] = meta
    return meta


def _write_lock(ticker: str, layer: str | None):
    """Lock serialising the writes of one dataset (Parquet + JSON, state)."""
    from data import workspace as ws
    pq = _private_paths(ticker)[0] if layer == "private" else _paths(ticker)[0]
    return ws.locked(pq)


@contextlib.contextmanager
def _fetch_lock(ticker: str):
    """One fetch of a ticker at a time. If the owner is still active after
    FETCH_WAIT_S, fail explicitly instead of entering the critical section
    without a lock. Network requests and the ordinary download algorithm are
    unchanged. Callers already handle download errors and retries."""
    with ws.locked(CACHE_DIR / f"{file_stem(ticker)}.fetch", timeout=FETCH_WAIT_S):
        yield


FETCH_WAIT_S = 90.0


def _atomic_write(path: Path, write_fn):
    """Write to a unique temporary file, then rename: a reader never sees a
    partial file and two writers never share the temporary file."""
    import time
    import uuid
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        write_fn(tmp)
        for attempt in range(20):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:     # Windows: the target is open in a reader
                if attempt == 19:
                    raise
                time.sleep(0.01 * (attempt + 1))
    finally:
        tmp.unlink(missing_ok=True)
        _stored_data_changed()          # after the replace: no reader keeps the old copy




# Files read once and kept in memory until they change on disk (key: path,
# modification time and size): every Streamlit rerun reads the metadata of each
# ticker many times. Bounded (least recently used out): JSON metadata and date
# indexes are small; whole histories are few.
_MEMO_LIMITS = {"json": 1024, "frame": 48, "column": 512}
_FILE_MEMO: dict = {k: {} for k in _MEMO_LIMITS}
_MEMO_LOCK = threading.Lock()


def _memo_read(path: Path, reader, kind: str = "json"):
    try:
        st_ = path.stat()
    except OSError:
        return None
    memo = _FILE_MEMO[kind]
    key = (str(path), reader if kind == "column" else None)
    stamp = (st_.st_mtime_ns, st_.st_size)
    with _MEMO_LOCK:                                  # download workers share it
        hit = memo.get(key)
    if hit is None or hit[0] != stamp:
        hit = (stamp, reader(path))                   # read outside the lock
    with _MEMO_LOCK:
        memo.pop(key, None)
        memo[key] = hit                               # most recent last
        while len(memo) > _MEMO_LIMITS[kind]:
            memo.pop(next(iter(memo)))
    return hit[1]


@ws.consistent_read
def _read_meta_ro(ticker: str) -> dict:
    """The metadata of the dataset actually read (checked against its Parquet
    file) and, for a read-only seed dataset, its operational state: READ ONLY
    (no copy; use _read_meta to change it)."""
    memo = _snapshot_memo()
    if memo is not None:                  # inside a snapshot: read once
        hit = memo.get(("meta", ticker))
        if hit is None:
            hit = memo[("meta", ticker)] = _read_meta_now(ticker)
        return hit
    return _read_meta_now(ticker)


def _read_meta_now(ticker: str) -> dict:
    try:
        layer, pq, js = _resolve(ticker)
        if layer is None:
            return {}
        meta = _layer_meta(pq, js)
        if layer == "seed":
            state = _memo_read(_state_path(ticker), _json_reader)
            if isinstance(state, dict) and state:
                over = {k: v for k, v in state.items() if k not in STRUCTURAL}
                if _asked(meta) > _asked(over):        # the daily job asked after this server
                    over.pop("empty_check", None)
                return {**meta, **over}
        return meta
    except Exception:                                                # noqa: BLE001
        return {}


def _asked(meta: dict) -> str:
    """The last session (ISO date) the source was asked for in vain ("": none)."""
    return str((meta.get("empty_check") or {}).get("session") or "")


def _json_reader(q):
    return json.loads(q.read_text())


def _read_meta(ticker: str) -> dict:
    return copy.deepcopy(_read_meta_ro(ticker))


def _clean_meta(meta: dict) -> dict:
    return {k: v for k, v in meta.items()
            if k not in ("user", "name", "meta_rebuilt")}        # labels: private


@ws.consistent_read
def _update_meta(ticker: str, changes: dict):
    """Change descriptive or operational fields (last check, failure, info,
    custom range end...) of the stored dataset — never its structural fields,
    which only save_cache writes with the data. Value None removes the field.
    Under the dataset's write lock, on the metadata as it is on disk now:
    a concurrent save of new data is never overwritten with older dates.
    Seed datasets are read only: their fields go to cache/<stem>.state.json."""
    changes = {k: v for k, v in changes.items() if k not in STRUCTURAL}
    layer, pq, js = _resolve(ticker)
    if layer is None or not changes:
        return
    target = _state_path(ticker) if layer == "seed" else js
    with _write_lock(ticker, layer):
        if layer != "seed" and not pq.exists():          # replaced meanwhile: nothing
            return
        try:
            cur = json.loads(target.read_text()) if target.exists() else {}
        except Exception:                                            # noqa: BLE001
            cur = {}
        if not isinstance(cur, dict):
            cur = {}
        if layer != "seed" and not cur.get("to"):        # missing / corrupt metadata
            cur = {**_layer_meta(pq, js), **cur}
        for k, v in changes.items():
            if v is None:
                cur.pop(k, None)
            else:
                cur[k] = v
        target.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps(_clean_meta(cur), indent=1, default=str)
        _atomic_write(target, lambda p: p.write_text(data))


def _clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise index (tz-naive daily dates) and keep known columns only.
    Extras are never invented: they stay only if they are in the input."""
    df = df.copy()
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df.index.name = "Date"
    cols = [c for c in PRICE_COLS if c in df.columns]
    df = df[cols].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["Close"])
    if "Dividends" in df:
        df["Dividends"] = df["Dividends"].fillna(0.0)
    if "Volume" in df:
        df["Volume"] = df["Volume"].fillna(0.0)          # blank volume = 0
    return df[~df.index.duplicated(keep="last")].sort_index()


def has_extras(df) -> bool:
    """True if the frame holds Adj Close and Dividends."""
    return df is not None and all(c in df.columns for c in EXTRA_COLS)


# Euro-area exchanges (Yahoo suffix). Before euro notes and coins (2002-01-01)
# Yahoo mixes currencies for these tickers: prices are converted to euro but
# dividends are often still in the old currency (e.g. lire), which makes
# Adj Close negative / explosive. So their history is requested from 2002.
EURO_SUFFIXES = ("MI", "PA", "DE", "F", "AS", "MC", "BR", "LS", "VI", "HE",
                 "IR", "AT")
EURO_START = pd.Timestamp("2002-01-01")


def euro_cutoff(ticker: str):
    """Earliest date requested for a euro-area ticker, None for other markets."""
    suffix = ticker.rsplit(".", 1)[1] if "." in ticker else ""
    return EURO_START if suffix in EURO_SUFFIXES else None


def download_start(ticker: str, start=None):
    """Start date actually requested from Yahoo: for euro-area tickers a
    missing or pre-2002 start is moved forward to 2002-01-01."""
    cutoff = euro_cutoff(ticker)
    if cutoff is not None and (start is None or pd.Timestamp(start) < cutoff):
        return cutoff
    return None if start is None else pd.Timestamp(start)


def has_pre_euro_rows(ticker: str, df, meta: dict) -> bool:
    """True for a cached euro-area history (not imported) that still holds
    rows before 2002, i.e. written by an older version of this app."""
    cutoff = euro_cutoff(ticker)
    return (cutoff is not None and not meta.get("imported")
            and df is not None and len(df) > 0 and df.index.min() < cutoff)


# Safety net for any other market: a single dividend worth half the share
# price or more is treated as a data error.
# A cash dividend at or above the previous close would make the adjustment
# factor (1 - D / P) <= 0, i.e. a zero or negative Adjusted Close: impossible,
# so it is a source-unit error (e.g. Italian dividends still in lire). Large
# legitimate special dividends (50-99% of the price) are kept.
MAX_DIVIDEND_YIELD = 1.0


def recompute_adj_close(df: pd.DataFrame) -> pd.Series:
    """Adj Close from Close + Dividends, with Yahoo's method: on each ex-date
    every earlier price is multiplied by (1 - dividend / previous close).
    (Close is already split-adjusted.)"""
    prev = df["Close"].shift(1)
    factor = (1 - df["Dividends"] / prev).where(df["Dividends"] > 0, 1.0).fillna(1.0)
    mult = factor[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    return df["Close"] * mult


def sanitize_extras(df: pd.DataFrame):
    """Ignore implausible dividends (>= MAX_DIVIDEND_YIELD x previous close)
    and rebuild Adj Close if needed. Returns (df, ignored); data that is
    already consistent is returned unchanged with an empty list."""
    if not has_extras(df) or df.empty:
        return df, []
    prev = df["Close"].shift(1)
    bad = (df["Dividends"] > 0) & (df["Dividends"] >= MAX_DIVIDEND_YIELD * prev)
    if not bad.any() and not (df["Adj Close"] <= 0).any():
        return df, []
    ignored = [{"date": str(d.date()), "dividend": round(float(v), 6),
                "close_before": round(float(prev[d]), 6)}
               for d, v in df.loc[bad, "Dividends"].items()]
    df = df.copy()
    df.loc[bad, "Dividends"] = 0.0
    df["Adj Close"] = recompute_adj_close(df)
    return df, ignored


@ws.consistent_read
def load_cache(ticker: str):
    """Return (df, meta); (None, meta) if nothing is stored. Migrates legacy CSV.
    The frame is a copy: changing it never alters the memory."""
    pq, _ = _read_paths(ticker)
    legacy = _paths(ticker)[2]
    meta = _read_meta(ticker)
    if pq.exists():
        try:
            return _memo_read(pq, pd.read_parquet, "frame").copy(), meta
        except Exception:
            # unreadable (corrupt/partial) file: behave as if nothing was
            # stored, so the next download rebuilds it instead of failing forever
            return None, {k: v for k, v in meta.items() if k == "imported"}
    if legacy.exists():
        df = _clean_frame(pd.read_csv(legacy, index_col=0, parse_dates=True))
        meta["schema"] = SCHEMA_VERSION
        df = save_cache(ticker, df, meta)
        legacy.unlink(missing_ok=True)
        return df, _read_meta(ticker)
    return None, meta


@ws.consistent_read
def load_column(ticker: str, column: str):
    """One column of the stored history (a Series, read-only: do not modify),
    or None. Reads only that column from the Parquet file."""
    pq, _ = _read_paths(ticker)
    try:
        df = _memo_read(pq, _COLUMN_READERS[column], "column")
    except Exception:
        return None
    if df is None or column not in df:
        return None
    return df[column]


@ws.consistent_read
def load_dates(ticker: str):
    """The dates of the stored history (DatetimeIndex), or None. Reads only the
    index from the Parquet file."""
    pq, _ = _read_paths(ticker)
    try:
        df = _memo_read(pq, _read_index, "column")
    except Exception:
        return None
    return None if df is None else df.index


def _read_index(path):
    return _pq_columns(path, [])


def _pq_columns(path, columns: list) -> pd.DataFrame:
    """`columns` of the Parquet file and its date index. ParquetFile.read is
    about 2x faster than pd.read_parquet for one small file (no dataset
    discovery) and returns the same frame."""
    import pyarrow.parquet as pqt
    return pqt.ParquetFile(path).read(columns=columns, use_pandas_metadata=True).to_pandas()


def _column_reader(column):
    def read(path):
        try:
            return _pq_columns(path, [column])
        except Exception:                     # the column is not in the file
            return _pq_columns(path, [])
    return read


_COLUMN_READERS = {c: _column_reader(c) for c in PRICE_COLS}


def save_cache(ticker: str, df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    t0 = time.perf_counter()
    try:
        if meta.get("imported"):
            with ws.user_lock(timeout=30):
                return _save_cache(ticker, df, meta)
        return _save_cache(ticker, df, meta)
    finally:
        _stat("write_s", time.perf_counter() - t0)


def _save_cache(ticker: str, df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """Clean, sanitize and store `df`; returns the frame actually saved."""
    meta = dict(meta)
    for old_key in ("converted_dividends", "pre_euro_dropped",   # older versions
                    "last_failure"):                             # data saved: no failure
        meta.pop(old_key, None)
    df = _clean_frame(df)
    df, ignored = sanitize_extras(df)
    if ignored:
        meta["ignored_dividends"] = ignored
        meta["adj_close_recomputed"] = True
    layer = "private" if meta.get("imported") else "cache"
    pq, js = _private_paths(ticker) if layer == "private" else _paths(ticker)[:2]
    pq.parent.mkdir(parents=True, exist_ok=True)
    meta.setdefault("schema", SCHEMA_VERSION)
    meta.update({
        "rows": len(df),
        "from": str(df.index.min().date()) if len(df) else None,
        "to": str(df.index.max().date()) if len(df) else None,
        "last_close": float(df["Close"].iloc[-1]) if len(df) else None,
        "gaps": [] if layer == "private" else recent_gaps(ticker, df.index),
        "columns": list(df.columns),
        "digest": f"{int(pd.util.hash_pandas_object(df).sum()) & (2**64 - 1):016x}",
        "saved": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ"),   # UTC: comparable across machines
    })
    from data import shares
    meta["market_cap"] = shares.latest_cap(ticker, meta, df["Close"] if len(df) else None)
    data = json.dumps(_clean_meta(meta), indent=1, default=str)
    # the pair is written under the dataset's lock (two writers never interleave
    # a Parquet of one with the JSON of the other); the Parquet footer carries
    # the digest as its generation, so a reader that comes between the two
    # renames, or after a crash between them, sees the generations differ and
    # rebuilds the metadata from the Parquet file (_layer_meta)
    with _write_lock(ticker, layer):
        _atomic_write(pq, lambda p: _write_parquet(p, df, meta["digest"]))
        _atomic_write(js, lambda p: p.write_text(data))
        if layer == "cache":                   # state of the seed copy: superseded
            _state_path(ticker).unlink(missing_ok=True)
    return df


def data_notes(ticker: str) -> dict:
    """What the user should know about a cached ticker:
    euro_start  -> "2002-01-01" for euro-area tickers downloaded from Yahoo
                   whose history is cut there (it begins in the first days of
                   2002: a shorter one loses nothing), else None;
    ignored_dividends -> dividends ignored as implausible."""
    meta = _read_meta(ticker)
    euro = None if meta.get("imported") else euro_cutoff(ticker)
    if euro is not None and as_date(meta.get("from")) > euro + pd.Timedelta(days=10):
        euro = None
    return {"euro_start": str(euro.date()) if euro is not None else None,
            "ignored_dividends": meta.get("ignored_dividends", [])}


@ws.consistent_read
def delete_cached_ticker(ticker: str) -> bool:
    """Remove `ticker` from MY cache: my CSV import is deleted, the instrument
    leaves my list; the shared public history is deleted only when no other
    user lists it. Core data (seed/) are protected: False, nothing done."""
    from data import workspace as ws
    if _in_seed(ticker):
        return False
    try:
        for p in _private_paths(ticker):
            p.unlink(missing_ok=True)
        ws.remove_assets([ticker])
        if not ws.used_by_anyone(ticker):
            for p in (*_paths(ticker), _state_path(ticker)):
                p.unlink(missing_ok=True)
    finally:
        _stored_data_changed()          # after the deletes
    return True


def _stems(d, exts) -> set:
    """File stems with the given extensions in folder `d` (memoised on the
    folder's modification time; a folder changed in the last 2 s is listed
    again, as file-system clocks can be coarser than two quick writes)."""
    try:
        stamp = os.stat(d).st_mtime_ns
    except OSError:
        return set()
    key = (str(d), exts)
    hit = _STEMS.get(key)
    if hit is None or hit[0] != stamp or time.time_ns() - stamp < 2_000_000_000:
        try:
            names = {e.name.rsplit(".", 1)[0] for e in os.scandir(d)
                     if e.name.rsplit(".", 1)[-1] in exts}
        except OSError:
            names = set()
        hit = _STEMS[key] = (stamp, names)
    return hit[1]


_STEMS: dict = {}


def seed_tickers() -> set:
    d = _seed_dir()
    return set() if d is None else {ticker_of(s) for s in _stems(d, ("parquet",))}


@cached_table
def shared_bytes() -> int:
    """Size of the shared histories on this server, all users together."""
    total = 0
    with os.scandir(CACHE_DIR) as files:             # one read of the folder, sizes included
        for f in files:
            if f.name.endswith(".parquet"):
                with contextlib.suppress(OSError):   # deleted a moment ago
                    total += f.stat().st_size
    return total


def shared_tickers() -> list:
    """Every public history on this server: seed/ and the shared cache/ (all
    users together; used for housekeeping and to avoid new downloads)."""
    found = {ticker_of(s) for s in _stems(CACHE_DIR, ("parquet", "csv"))}  # csv: legacy
    return sorted(found | seed_tickers())


@ws.consistent_read
def private_tickers() -> list:
    """The current user's CSV imports."""
    from data import workspace as ws
    return sorted(ticker_of(s) for s in _stems(ws.folder("imported"), ("parquet",)))


@ws.consistent_read
def cached_tickers() -> list:
    """MY cache: core data (seed/), the shared histories in my workspace, my
    CSV imports."""
    from data import workspace as ws
    shared = {ticker_of(s) for s in _stems(CACHE_DIR, ("parquet", "csv"))}
    mine = set(ws.assets()) & (shared | seed_tickers())
    return sorted(mine | seed_tickers() | set(private_tickers()))


def migrate_legacy_imports() -> int:
    """CSV imports stored by older versions in the shared cache/ are moved to
    the private space "local" (users/local/imported/): never shown to the
    visitors of a shared server. Returns how many were moved."""
    from data import workspace as ws
    n = 0
    dest = ws.root() / "local" / "imported"
    for s in _stems(CACHE_DIR, ("json",)):
        js = CACHE_DIR / f"{s}.json"
        try:
            meta = json.loads(js.read_text())
        except Exception:                                            # noqa: BLE001
            continue
        if not (isinstance(meta, dict) and meta.get("imported")):
            continue
        dest.mkdir(parents=True, exist_ok=True)
        for ext in ("parquet", "json", "csv"):
            src = CACHE_DIR / f"{s}.{ext}"
            if src.exists():
                os.replace(src, dest / src.name)
                _stored_data_changed()
        n += 1
    return n


def running_commit() -> str:
    """Short hash of the checked-out commit (read from .git, no subprocess)."""
    g = Path(__file__).parents[1] / ".git"
    try:
        head = (g / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return head[:7]
        ref = head[4:].strip()
        if (g / ref).exists():
            return (g / ref).read_text().strip()[:7]
        for line in (g / "packed-refs").read_text().splitlines():
            if line.endswith(" " + ref):
                return line[:7]
    except OSError:
        pass
    return "unknown"


def _digest(df: pd.DataFrame) -> str:
    return f"{int(pd.util.hash_pandas_object(df).sum()) & (2**64 - 1):016x}"


def _original_meta(js: Path):
    """(metadata dict or None, problem or None) as stored on disk: the JSON
    file itself, never the metadata rebuilt from the Parquet file."""
    if not js.exists():
        return None, "metadata file missing"
    try:
        raw = json.loads(js.read_text(encoding="utf-8"))
    except Exception as e:                                           # noqa: BLE001
        return None, f"metadata unreadable ({type(e).__name__})"
    if not isinstance(raw, dict):
        return None, "metadata is not an object"
    return raw, None


def storage_check(tickers=None, full: bool = False, now=None) -> dict:
    """Integrity of the public core series (no network, no personal data).

    Routine (cheap) checks, per series: the Parquet footer and date index are
    readable; dates are unique and increasing; the ORIGINAL JSON metadata on
    disk (not the copy the app rebuilds from the Parquet file when it is
    missing or inconsistent) is readable and agrees with the Parquet file on
    first/last date and row count; the layer read (seed/ or the shared cache/)
    and the other copies; data older than expected by more than a week (the
    exchange calendar, weekends and central-bank publication lags are already
    in expected_last_session). `full`: the stored digest is recomputed from the
    whole file (expensive: explicit diagnostics only).

    Returns {"commit", "seed", "core", "available", "missing", "mismatch",
    "orphans", "corrupt", "rebuilt", "states", "stale", "duration_s",
    "series": [per-series dict]} — lists hold tickers or public file names."""
    from data import indices
    t0 = time.perf_counter()
    seed = ("off" if os.environ.get("OHLCV_NO_SEED") == "1"
            else "on" if _seed_dir() is not None else "missing")
    shared_pq = _stems(CACHE_DIR, ("parquet",))
    shared_js = {x for x in _stems(CACHE_DIR, ("json",)) if not x.endswith(".state")}
    states = {x[:-len(".state")] for x in _stems(CACHE_DIR, ("json",)) if x.endswith(".state")}
    orphans = sorted(f"cache/{x}.json" for x in shared_js - shared_pq)
    d = _seed_dir()
    if d is not None:
        seed_pq, seed_js = _stems(d, ("parquet",)), _stems(d, ("json",))
        orphans += sorted(f"seed/{x}.json" for x in seed_js - seed_pq
                          if not x.startswith("_"))           # _update_status.json
    out = {"commit": running_commit(), "seed": seed, "missing": [], "mismatch": [],
           "corrupt": [], "rebuilt": [], "stale": [], "orphans": orphans,
           "states": len(states), "series": []}
    wanted = list(tickers or sorted(set(indices.core_tickers()) | set(CB_SERIES)))
    for t in wanted:
        layer, pq, js = _resolve(t)
        row = {"ticker": t, "layer": layer}
        out["series"].append(row)
        if layer is None:
            out["missing"].append(t)
            continue
        row.update(parquet=f"{pq.parent.name}/{pq.name}", json=f"{js.parent.name}/{js.name}",
                   layers="+".join(sorted(_layer_candidates(t))),
                   state=file_stem(t) in states)
        problems = []
        try:
            rows, _cols, _gen = _memo_read(pq, _pq_summary, "column")
            idx = _memo_read(pq, _read_index, "column").index
        except Exception as e:                                       # noqa: BLE001
            row["problems"] = [f"parquet unreadable ({type(e).__name__})"]
            out["corrupt"].append(t)
            continue
        first = str(idx.min().date()) if len(idx) else None
        last = str(idx.max().date()) if len(idx) else None
        row.update(rows=rows, first=first, last=last)
        if not idx.is_unique or not idx.is_monotonic_increasing:
            problems.append("duplicate or unordered dates")
            out["corrupt"].append(t)
        raw, why = _original_meta(js)
        if why:
            problems.append(why)
            (out["corrupt"] if "unreadable" in why or "object" in why
             else out["mismatch"]).append(t)
        else:
            diff = [k for k, v in (("from", first), ("to", last), ("rows", rows))
                    if k in raw and raw.get(k) != v]
            if not raw.get("to"):
                diff.append("to missing")
            if _gen is not None and raw.get("digest") != _gen:
                diff.append("generation")
            if diff:
                problems.append("metadata disagrees with the parquet file: " + ", ".join(diff))
                out["mismatch"].append(t)
            row.update(digest=raw.get("digest"), saved=raw.get("saved"))
        if _layer_meta(pq, js).get("meta_rebuilt"):
            out["rebuilt"].append(t)
        if full and raw:
            # The stored digest hashes the frame in memory before it was written;
            # dtypes may change in the Parquet round trip (index resolution,
            # integer Volume), so it is only compared when reproducible. The
            # content itself is checked against the metadata: columns, last close.
            try:
                df = pd.read_parquet(pq)
                cands = {_digest(df), _digest(df.astype("float64"))}
                if raw.get("digest") and raw["digest"] not in cands:
                    row["notes"] = ["digest not reproducible from the file (dtypes)"]
                if raw.get("columns") and list(df.columns) != list(raw["columns"]):
                    problems.append("columns differ from the metadata")
                    out["mismatch"].append(t)
                lc = raw.get("last_close")
                if lc is not None and len(df) and not np.isclose(
                        float(df["Close"].iloc[-1]), float(lc), rtol=1e-9, atol=0):
                    problems.append("last close differs from the metadata")
                    out["mismatch"].append(t)
            except Exception as e:                                   # noqa: BLE001
                problems.append(f"parquet unreadable ({type(e).__name__})")
                out["corrupt"].append(t)
        if last is not None:
            try:
                expected = expected_last_session(t, now)
                if pd.Timestamp(last) < expected - pd.Timedelta(days=7):
                    out["stale"].append(t)
                    problems.append(f"last date {last}, expected {expected.date()}")
            except Exception as e:                                   # noqa: BLE001
                problems.append(f"freshness not checked ({type(e).__name__})")
        row["problems"] = problems
    for k in ("mismatch", "corrupt"):
        out[k] = list(dict.fromkeys(out[k]))
    out["core"] = len(wanted)
    out["available"] = len(wanted) - len(out["missing"])
    out["duration_s"] = time.perf_counter() - t0
    return out


def log_storage_check(report: dict | None = None):
    """The storage check in the server log: one INFO summary; per series at
    DEBUG; problems at WARNING (missing, inconsistent, orphan, stale,
    rebuilt metadata) or ERROR (corrupt or unreadable)."""
    from data import app_logging as al
    log = al.get("storage")
    try:
        r = report or storage_check()
    except Exception:
        log.exception("storage.check failed")
        return None
    status = ("ERROR" if r["corrupt"] else
              "WARNING" if (r["missing"] or r["mismatch"] or r["orphans"] or r["rebuilt"]
                            or r["stale"]) else "OK")
    al.event(log, logging.INFO, "storage.summary", commit=r["commit"], status=status,
             seed=r["seed"], core=r["core"], available=r["available"],
             missing=len(r["missing"]), mismatch=len(r["mismatch"]),
             orphans=len(r["orphans"]), corrupt=len(r["corrupt"]),
             rebuilt=len(r["rebuilt"]), stale=len(r["stale"]), states=r["states"],
             duration_ms=round(r["duration_s"] * 1000, 1))
    for row in r["series"]:
        al.event(log, logging.DEBUG, "storage.series", ticker=row["ticker"],
                 layer=row.get("layer"), parquet=row.get("parquet"), json=row.get("json"),
                 first=row.get("first"), last=row.get("last"), rows=row.get("rows"),
                 digest=row.get("digest"), saved=row.get("saved"), layers=row.get("layers"))
        for p in row.get("problems") or []:
            lvl = logging.ERROR if row["ticker"] in r["corrupt"] else logging.WARNING
            al.event(log, lvl, "storage.problem", ticker=row["ticker"], problem=p)
    if r["missing"]:
        al.event(log, logging.WARNING, "storage.missing", tickers=",".join(r["missing"]))
    for o in r["orphans"]:
        al.event(log, logging.WARNING, "storage.orphan", file=o)
    if r["rebuilt"]:
        al.event(log, logging.WARNING, "storage.rebuilt_metadata",
                 tickers=",".join(r["rebuilt"]))
    return r


def adopt_legacy_cache(app_dir: Path | None = None) -> int:
    """Single-user install upgraded from a version without private spaces
    (OHLCV_USER_SPACE set, no workspace.json yet): the histories already in the
    shared cache/ become that user's cache, and the watchlists / saved
    portfolios of the old app folders watchlists/ and portfolios/ are imported
    (copied; the old files are left in place). Done once (the workspace file
    then exists). Returns how many histories."""
    from data import saved_portfolios
    from data import watchlists as wl
    from data import workspace as ws
    if not os.environ.get("OHLCV_USER_SPACE") or (ws.folder() / ws.WORKSPACE).exists():
        return 0
    app_dir = Path(app_dir or Path(__file__).parents[1])
    mine = sorted(shared_tickers())
    ws.add_assets(mine)
    if not (ws.folder() / ws.WORKSPACE).exists():                   # nothing to add: mark it
        ws._update(lambda d: None)
    for f in sorted((app_dir / "watchlists").rglob("*.json")):
        try:
            name, tks = wl.parse_import(f.read_bytes(), f.name)
            if name and name not in wl.names():
                wl.save(name, tks, overwrite=False)
        except (OSError, ValueError):
            continue
    for f in sorted((app_dir / "portfolios").glob("*.json")):
        try:
            saved_portfolios.import_portfolios(saved_portfolios.parse_import(f.read_bytes()))
        except (OSError, ValueError, TimeoutError):
            continue
    return len(mine)


def export_frame(ticker: str, extended: bool = False) -> pd.DataFrame:
    """Cached history for export: OHLCV, plus Adj Close + Dividends when
    `extended` and the ticker has them."""
    df, _ = load_cache(ticker)
    if df is None:
        return pd.DataFrame(columns=OHLCV_COLS)
    wanted = PRICE_COLS if extended else OHLCV_COLS
    return df[[c for c in wanted if c in df.columns]]


@ws.consistent_read
def check_prices(ticker: str, df: pd.DataFrame):
    """The rule a stored or restored history must meet (also used by the
    backup restore, so that an import the app accepts is one it can restore):
    a Close column, numeric price columns, no infinite value, at least one
    positive Close. Raises ValueError with the reason."""
    if df is None or df.empty or "Close" not in df.columns:
        raise ValueError(f"{ticker}: not a price history (no Close prices)")
    cols = [c for c in df.columns if c in PRICE_COLS]
    if not all(pd.api.types.is_numeric_dtype(df[c]) for c in cols):
        raise ValueError(f"{ticker}: non-numeric prices")
    v = df[cols].to_numpy(dtype=float)
    if np.isinf(v).any():
        bad = [c for c in cols if np.isinf(df[c].to_numpy(dtype=float)).any()]
        raise ValueError(f"{ticker}: infinite values in {', '.join(bad)}: fix the file and "
                         "import it again")
    if not (df["Close"] > 0).any():
        raise ValueError(f"{ticker}: no positive Close price")


def save_imported(ticker: str, df: pd.DataFrame, imported_at: str | None = None):
    """Store a user-provided history (never refreshed from Yahoo).
    `imported_at`: the original import time (restore of a backup).
    Adj Close / Dividends are kept only if the file had them. The symbol of an
    official core series (e.g. SONIA, ESTR, ^IRX, EURUSD=X) is refused: a
    private file must never replace it silently."""
    if is_core(ticker):
        raise ValueError(f"'{ticker}' is an official core series of the app: import "
                         f"your file under another name (e.g. '{ticker}-CSV')")
    check_prices(ticker, df)              # before writing: a valid stored series stays
    save_cache(ticker, df, {
        "imported": True, "schema": SCHEMA_VERSION,
        "last_checked": imported_at or _now_str(),
    })


# A symbol that later became an official core series (e.g. ACWI) may already be
# a private CSV import of a user. Core series hide private files, so such an
# import is renamed "<T>-CSV" with every reference of that user to it: nothing
# is deleted and the user's data keeps meaning what it meant before.
def core_alias(ticker: str, taken=()) -> str:
    """First free "<T>-CSV", "<T>-CSV2"... (not a private import nor in `taken`)."""
    n = 1
    while True:
        alias = f"{ticker}-CSV" + (str(n) if n > 1 else "")
        if alias not in taken and not _private_paths(alias)[0].exists():
            return alias
        n += 1


def rename_refs(obj, mapping: dict, keep=("name",)):
    """`obj` with every string value and dict key exactly equal to a key of
    `mapping` replaced; the top-level fields in `keep` (a display name) are not."""
    if isinstance(obj, dict):
        return {(mapping.get(k, k) if isinstance(k, str) else k):
                (v if k in keep else rename_refs(v, mapping, ())) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rename_refs(v, mapping, ()) for v in obj]
    return mapping.get(obj, obj) if isinstance(obj, str) else obj


@cached_table
def _core_imports() -> list:
    """My CSV imports whose symbol is now a core series (asked at every run of the app)."""
    return [t for t in private_tickers() if is_core(t)]


def migrate_core_imports() -> dict:
    """Rename the current user's private imports whose symbol is now a core
    series; returns {old: new} (empty when there is nothing to do). Idempotent and safe to rerun after a crash: references
    are rewritten first, the Parquet file (which defines the import) moves last."""
    from data import workspace as ws
    if not _core_imports():
        return {}
    from data import saved_portfolios
    from data import watchlists as wl
    with ws.user_lock():
        legacy = [t for t in private_tickers() if is_core(t)]
        mapping = {}
        for t in legacy:
            mapping[t] = core_alias(t, set(mapping.values()))
        if not mapping:
            return {}
        def keys(d: dict) -> dict:
            # ticker keys only: label texts and group ids are never rewritten
            return {mapping.get(k, k): v for k, v in d.items()}
        ws._update(lambda d: d.update(assets=keys(d["assets"]), labels=keys(d["labels"]),
                                      members=keys(d["members"])))
        for w in wl._all(fresh=True):
            if set(w["tickers"]) & set(mapping):
                data = {k: v for k, v in w.items() if k != "_file"}
                wl._write({**data, "tickers": rename_refs(w["tickers"], mapping)}, w["_file"])
        for stem in saved_portfolios.list_allocations():
            data = saved_portfolios.load_allocation(stem)
            new = rename_refs(data, mapping)
            if new != data:
                saved_portfolios.save_allocation(data["name"], new, keep_date=True, _stem=stem)
        for t, alias in mapping.items():
            (spq, sjs), (dpq, djs) = _private_paths(t), _private_paths(alias)
            if sjs.exists():
                os.replace(sjs, djs)
            os.replace(spq, dpq)
            _stored_data_changed()
        _LAYER_MEMO.clear()
    return mapping


# --- Yahoo -----------------------------------------------------------------------
def _now_str() -> str:
    return pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")


LAST_ERRORS = {}      # ticker -> (kind, detail) of the last failed download

_NOT_FOUND_HINTS = ("quote not found", "possibly delisted", "no timezone",
                    "no data found", "symbol may be delisted", "not found")


class _ErrorCatcher(logging.Handler):
    """Collects yfinance's error log lines during one download."""

    def __init__(self):
        super().__init__(logging.ERROR)
        self.messages = []
        self.thread = threading.get_ident()

    def emit(self, record):
        # the yfinance logger is shared: only this thread's download counts
        if record.thread == self.thread:
            self.messages.append(record.getMessage().strip())


# --- Yahoo rate limit ---------------------------------------------------------------------
# Yahoo answers "Too Many Requests" when many tickers are loaded in a short time
# (each new ticker costs several requests: history, info, search, metadata).
# Every Yahoo call goes through _yahoo_gate (a minimum interval between calls);
# a rate-limited history download is retried after RATE_LIMIT_WAITS seconds,
# and the optional info calls are skipped for INFO_COOLDOWN_S seconds. The
# interval is adaptive: YAHOO_MIN_INTERVAL normally, YAHOO_SLOW_INTERVAL for
# INFO_COOLDOWN_S seconds after any rate-limit answer. Measured live from an
# empty cache, 100 tickers, 10 years with Adj Close: 0.25 s and 4 workers
# 27.2 s; 0.15 s and 6 workers 16.9 s; no 429 at either pace (2026-12-08).
YAHOO_MIN_INTERVAL = 0.15
YAHOO_SLOW_INTERVAL = 1.0
RATE_LIMIT_WAITS = (5.0, 15.0, 30.0)
INFO_COOLDOWN_S = 120.0
_YAHOO = {"last": 0.0, "info_off_until": 0.0}
_sleep = time.sleep
_clock = time.monotonic

# Download diagnostics: counters of one batch (reset by stats_reset), read by
# the Download tab for the download.timing log line. Never holds data.
STATS = {}
_LOG_DL = logging.getLogger("portfolio_builder.download")   # handler: app_logging


def _zero_stats(d: dict) -> dict:
    d.clear()
    d.update(yahoo_calls=0, gate_wait_s=0.0, history_s=0.0, info_s=0.0,
             write_s=0.0, rate_limits=0, retries=0, retry_wait_s=0.0)
    return d


def stats_reset():
    _zero_stats(STATS)


stats_reset()


class Job:
    """One download job (fetch_many): its own counters, errors and status
    text, so concurrent sessions and their worker threads never mix them.
    Code outside a job uses the module-level STATS / LAST_ERRORS / hook."""

    def __init__(self):
        self.stats = _zero_stats({})
        self.errors = {}                 # ticker -> (kind, detail)
        self.status = None               # last "waiting for ..." text of a worker
        self.stop = threading.Event()    # set on a persistent rate limit


_JOB = contextvars.ContextVar("download_job", default=None)
_STATS_LOCK = threading.Lock()


@contextlib.contextmanager
def own_job():
    """Run single downloads (get_data) as a job of their own: their counters and
    errors never touch the module-level ones shared by every session. Used by
    the UI; scripts and tests may keep the module-level state."""
    job = Job()
    token = _JOB.set(job)
    try:
        yield job
    finally:
        _JOB.reset(token)


def _stat(key: str, value):
    job = _JOB.get()
    d = job.stats if job is not None else STATS
    with _STATS_LOCK:
        d[key] = d.get(key, 0) + value


def _errs() -> dict:
    """Where download errors are written: the current job's, else the module's."""
    job = _JOB.get()
    return job.errors if job is not None else LAST_ERRORS


def _status(text: str):
    job = _JOB.get()
    if job is not None:                  # shown by the job's caller thread
        job.status = text


_GATE_LOCK = threading.Lock()


def _yahoo_gate():
    """Process-wide pacing of Yahoo requests (all sessions and download
    workers): each call reserves the next free slot, then waits for it."""
    with _GATE_LOCK:
        interval = YAHOO_SLOW_INTERVAL if _info_paused() else YAHOO_MIN_INTERVAL
        now = _clock()
        slot = max(now, _YAHOO["last"] + interval)
        _YAHOO["last"] = slot
    wait_s = slot - now
    if wait_s > 0:
        _sleep(wait_s)
        _stat("gate_wait_s", wait_s)
    _stat("yahoo_calls", 1)


def _is_rate_limit(e: Exception) -> bool:
    text = f"{type(e).__name__} {e}".lower()
    return "ratelimit" in text or "too many requests" in text or "rate limit" in text


def _info_paused() -> bool:
    return _clock() < _YAHOO["info_off_until"]


def _pause_info():
    _YAHOO["info_off_until"] = _clock() + INFO_COOLDOWN_S


def _classify_failure(messages: list) -> tuple:
    """(kind, detail): kind is not_found | rate_limited | error | no_data."""
    msgs = [m for m in messages if m and "failed download" not in m.lower()]
    text = " ".join(msgs).lower()
    detail = msgs[-1] if msgs else ""
    if any(h in text for h in _NOT_FOUND_HINTS):
        return "not_found", detail
    if "too many requests" in text or "rate limit" in text:
        return "rate_limited", detail
    if msgs:
        return "error", detail
    return "no_data", ""


def fetch_error(ticker: str) -> tuple:
    """Why the last download of `ticker` returned nothing: (kind, detail)
    (the current job's error first)."""
    job = _JOB.get()
    if job is not None and ticker in job.errors:
        return job.errors[ticker]
    return LAST_ERRORS.get(ticker, ("no_data", ""))


def _cb_download(ticker: str, start=None, now=None, extras: bool = False,
                 end=None) -> pd.DataFrame:
    """A rate series from its central bank (€STR: ECB, SONIA: Bank of England)
    as a history: Open = High = Low = Close = the quote in % p.a., Volume 0
    (and Adj Close = Close, no dividends)."""
    from engine import rates
    cols = OHLCV_COLS + (EXTRA_COLS if extras else [])
    try:
        q = getattr(rates, rates.OFFICIAL_DOWNLOADS[ticker])()
    except Exception as e:                                           # noqa: BLE001
        _errs()[ticker] = ("error", f"{CB_SERIES[ticker]} not reachable ({e})")
        return pd.DataFrame(columns=cols)
    if start is not None:
        q = q[q.index >= pd.Timestamp(start)]
    q = q[q.index <= expected_last_session(ticker, now)].dropna()
    if end is not None:
        q = q[q.index <= pd.Timestamp(end)]
    if q.empty:
        _errs()[ticker] = ("no_data", "")
        return pd.DataFrame(columns=cols)
    _errs().pop(ticker, None)
    df = pd.DataFrame({"Open": q, "High": q, "Low": q, "Close": q, "Volume": 0.0},
                      index=pd.DatetimeIndex(q.index))
    if extras:
        df["Adj Close"], df["Dividends"] = q, 0.0
    return _clean_frame(df[cols])


def download(ticker: str, start=None, now=None, extras: bool = False,
             end=None) -> pd.DataFrame:
    """Download daily OHLCV (+ Adj Close and Dividends if `extras`), full
    history or from `start`, up to `end` (None: the last completed session).
    For euro-area tickers the start is never before 2002-01-01 (see
    download_start). Bars of sessions not closed yet are dropped. On an empty
    result the reason is stored in LAST_ERRORS. Central-bank series (€STR,
    SONIA) come from the ECB and the Bank of England."""
    if start == FULL:
        start = None
    if ticker in CB_SERIES:
        return _cb_download(ticker, start, now, extras, end)
    kw = dict(progress=False, auto_adjust=False, actions=extras, threads=False)
    if end is not None:                      # Yahoo's end is exclusive
        kw["end"] = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    requested = start
    start = download_start(ticker, start)
    yf_logger = logging.getLogger("yfinance")
    for attempt in range(len(RATE_LIMIT_WAITS) + 1):
        catcher = _ErrorCatcher()
        yf_logger.addHandler(catcher)
        _yahoo_gate()
        t_call = time.perf_counter()
        try:
            if start is not None:
                raw = yf.download(ticker, start=pd.Timestamp(start).strftime("%Y-%m-%d"),
                                  **kw)
            else:
                raw = yf.download(ticker, period="max", **kw)
        except Exception as e:                                       # noqa: BLE001
            raw = None
            catcher.messages.append(f"{type(e).__name__}: {e}")
        finally:
            yf_logger.removeHandler(catcher)
            _stat("history_s", time.perf_counter() - t_call)
        if raw is not None and not raw.empty:
            break
        kind, detail = _classify_failure(catcher.messages)
        if kind != "rate_limited" and not any("ratelimit" in m.lower()
                                              for m in catcher.messages):
            break
        _pause_info()                  # the optional info calls wait too
        _stat("rate_limits", 1)
        if attempt < len(RATE_LIMIT_WAITS):
            wait = RATE_LIMIT_WAITS[attempt]
            _LOG_DL.warning("download.rate_limit ticker=%s attempt=%d wait_s=%.0f",
                            ticker, attempt + 1, wait)
            _status(f"Yahoo rate limit — waiting {wait:.0f} s before retrying {ticker} "
                    f"({attempt + 1}/{len(RATE_LIMIT_WAITS)})")
            _stat("retries", 1)
            _stat("retry_wait_s", wait)
            _sleep(wait)
    cols = OHLCV_COLS + (EXTRA_COLS if extras else [])
    if raw is None or raw.empty:
        kind, detail = _classify_failure(catcher.messages)
        moved = start is not None and (requested is None or pd.Timestamp(requested) < start)
        if moved and (kind == "no_data" or "no price data" in detail.lower()):
            kind = "pre_euro"           # the ticker exists, but only before 2002
        _errs()[ticker] = (kind, detail)
        return pd.DataFrame(columns=cols)
    _errs().pop(ticker, None)
    if raw.columns.nlevels > 1:
        raw.columns = raw.columns.get_level_values(0)
    if extras and "Dividends" not in raw.columns:
        raw["Dividends"] = 0.0          # Yahoo returned no dividend events
    raw = raw[[c for c in cols if c in raw.columns]]
    df = _clean_frame(raw)
    df = df[df.index <= expected_last_session(ticker, now)]
    return df if end is None else df[df.index <= pd.Timestamp(end)]


ASSET_TYPES = ["Stock", "ETF", "Fund", "Index", "Currency", "Crypto", "Future", "Bond",
               "Risk-free", "Other"]
_YAHOO_TYPES = {"EQUITY": "Stock", "ETF": "ETF", "MUTUALFUND": "Fund", "INDEX": "Index",
                "CURRENCY": "Currency", "CRYPTOCURRENCY": "Crypto", "FUTURE": "Future",
                "BOND": "Bond", "MONEYMARKET": "Fund"}


def fetch_info(ticker: str) -> dict:
    """Name, asset type, currency, sector, industry, exchange from Yahoo
    (best effort, never raises; missing fields are left out)."""
    if ticker in CB_SERIES:
        return dict(RISK_FREE_INFO[ticker])
    out = {}
    if _info_paused():                 # Yahoo is rate limiting: guessed from the symbol,
        return out                     # asked again on the next update
    t_info = time.perf_counter()
    try:
        return _fetch_info(ticker)
    finally:
        _stat("info_s", time.perf_counter() - t_info)


def _fetch_info(ticker: str) -> dict:
    out = {}
    try:
        _yahoo_gate()
        info = yf.Ticker(ticker).info or {}
        out = {
            "name": info.get("longName") or info.get("shortName"),
            "type": _YAHOO_TYPES.get(str(info.get("quoteType", "")).upper(),
                                     "Other" if info.get("quoteType") else None),
            "currency": info.get("currency") or info.get("financialCurrency"),
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "exchange": info.get("exchange"),
            "country": info.get("country"),
        }
    except Exception as e:
        if _is_rate_limit(e):
            _pause_info()
            return {}
    out = {k: v for k, v in out.items() if v}
    # Ticker.info needs a Yahoo "crumb" that servers (e.g. Streamlit Cloud) are often
    # refused (HTTP 401): fill the gaps from the search API and the chart metadata
    if not all(out.get(k) for k in ("name", "type", "currency")):
        for k, v in _info_fallback(ticker).items():
            out.setdefault(k, v)
    if not out.get("currency") and not _info_paused():
        try:
            _yahoo_gate()
            out["currency"] = getattr(yf.Ticker(ticker).fast_info, "currency", None)
        except Exception:
            pass
    return {k: v for k, v in out.items() if v}


def _info_fallback(ticker: str) -> dict:
    """Name, type, sector, industry, exchange, currency without Ticker.info:
    Yahoo's search API (no crumb) and the chart metadata (the source of the
    prices). Best effort, never raises."""
    out = {}
    if _info_paused():
        return out
    try:
        _yahoo_gate()
        q = next((x for x in yf.Search(ticker, max_results=5, news_count=0).quotes
                  if str(x.get("symbol", "")).upper() == ticker.upper()), None)
        if q:
            qt = str(q.get("quoteType", "")).upper()
            out = {"name": q.get("longname") or q.get("shortname"),
                   "type": _YAHOO_TYPES.get(qt, "Other" if qt else None),
                   "sector": q.get("sectorDisp") or q.get("sector"),
                   "industry": q.get("industryDisp") or q.get("industry"),
                   "exchange": q.get("exchange")}
    except Exception as e:
        if _is_rate_limit(e):
            _pause_info()
    if _info_paused():
        return out
    try:
        _yahoo_gate()
        m = yf.Ticker(ticker).get_history_metadata() or {}
        it = str(m.get("instrumentType", "")).upper()
        for k, v in (("name", m.get("longName") or m.get("shortName")),
                     ("type", _YAHOO_TYPES.get(it, "Other" if it else None)),
                     ("currency", m.get("currency")), ("exchange", m.get("exchangeName"))):
            if v and not out.get(k):
                out[k] = v
    except Exception:
        pass
    return {k: v for k, v in out.items() if v}


def _adjusted_since_cache(cached: pd.DataFrame, new: pd.DataFrame) -> bool:
    """True if Yahoo's values on ANY overlapping day differ from the cache
    (=> history re-adjusted: split on Close, split/dividend on Adj Close, or a
    historical correction). Every common date is compared, not only the last."""
    days = cached.index.intersection(new.index)
    if not len(days):
        return False
    for col in ("Close", "Adj Close"):
        if col not in cached.columns or col not in new.columns:
            continue
        a = cached.loc[days, col].to_numpy(dtype=float)
        b = new.loc[days, col].to_numpy(dtype=float)
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.any() and not np.allclose(a[ok], b[ok], rtol=ADJ_RTOL, atol=0):
            return True
    return False


OVERLAP_DAYS = 10     # calendar days re-requested before the last cached date


HISTORY_PERIODS = {"1 year": 1, "3 years": 3, "5 years": 5, "10 years": 10,
                   "20 years": 20, "Full history": None}
CUSTOM_RANGE = "Custom date range"
COVERAGE_CHOICES = list(HISTORY_PERIODS) + [CUSTOM_RANGE]
DEFAULT_PERIOD = "10 years"
FULL = "full"        # start of a request for the whole history the provider has


def history_start(period: str, now=None):
    """First date requested for a coverage choice: a Timestamp, or FULL for
    "Full history" (never None, which means "keep the stored range")."""
    years = HISTORY_PERIODS[period]
    if years is None:
        return FULL
    return (_utc(now).tz_localize(None).normalize() - pd.DateOffset(years=years))


def stored_range(ticker: str) -> tuple:
    """(first date requested, last date requested) of the stored history:
    (None = everything the provider has, None = up to the last session)."""
    meta = _read_meta_ro(ticker)
    s, e = meta.get("history_start"), meta.get("history_end")
    return (pd.Timestamp(s) if s else None, pd.Timestamp(e) if e else None)


@ws.consistent_read
def covers(ticker: str, start, end=None) -> bool:
    """True if the stored history already covers [start, end] as requested
    (no download needed for the range; freshness is a separate question)."""
    meta = _read_meta_ro(ticker)
    if not meta.get("to"):
        return False
    s, e = stored_range(ticker)
    if start is not None:
        if start == FULL:
            if s is not None:
                return False
        elif s is not None and pd.Timestamp(start) < s:
            return False
    if e is not None and (end is None or pd.Timestamp(end) > e):
        return False
    return True


def _keep_stored(ticker: str, new: pd.DataFrame, stored: pd.DataFrame) -> pd.DataFrame:
    """`new`, a history downloaded again, plus the stored sessions the source no
    longer sends: Yahoo sometimes empties bars it had sent (on 23 December 2026
    the last sessions of the European ETFs, there the evening before). A session
    is kept only if its prices are on the basis of the new ones: the same Close
    on the sessions around it (no split), and one ratio for Adj Close, applied to
    it (a later dividend changes every earlier day in the same proportion). After
    the last common session nothing may have changed. A bar on a day without a
    session is not kept: the source has corrected it."""
    if not set(new.columns) <= set(stored.columns):       # Adj Close asked for the first time
        return new
    common, lost = stored.index.intersection(new.index), stored.index.difference(new.index)
    lost = lost[lost > new.index.min()]
    lost = lost[[is_session_day(ticker, d.date()) for d in lost]] if len(lost) else lost
    if not len(lost) or not len(common):
        return new
    out, at = stored.loc[lost, list(new.columns)].copy(), common.searchsorted(lost)
    same = np.ones(len(lost), dtype=bool)
    for col in ("Close", "Adj Close"):
        if col in new.columns:
            with np.errstate(divide="ignore", invalid="ignore"):
                r = new.loc[common, col].to_numpy(float) / stored.loc[common, col].to_numpy(float)
            r = np.r_[r[0], r, 1.0]                      # the ratio before and after each session
            same &= np.isclose(r[at], r[at + 1], rtol=ADJ_RTOL, atol=0)
            if col == "Close":
                same &= np.isclose(r[at], 1.0, rtol=ADJ_RTOL, atol=0)
            else:
                out[col] *= r[at]
    return pd.concat([new, out[same]]).sort_index() if same.any() else new


def _full_download(ticker: str, meta: dict, reason: str, extras: bool, now=None, info_hint=None,
                   stored: pd.DataFrame | None = None, whole: bool = False):
    """The whole history from meta["history_start"] (none: everything the
    provider has) to meta["history_end"] (none: the last completed session).
    One download, so Adjusted Close is on a single adjustment basis.
    `stored`: the history it replaces, whose sessions are not lost when the
    provider no longer sends them (_keep_stored). `whole`: a replacement that
    starts later or ends earlier than it (truncated answer) is rejected (None)."""
    start, end = meta.get("history_start"), meta.get("history_end")
    new = download(ticker, start=start, now=now, extras=extras, end=end)
    if new.empty:
        return None
    if stored is not None and len(stored):
        new = _keep_stored(ticker, new, stored)
        if whole and (new.index.min() > stored.index.min() + pd.Timedelta(days=7)
                      or new.index.max() < stored.index.max()):
            _errs()[ticker] = ("truncated", (
                f"replacement {new.index.min().date()} – {new.index.max().date()} shorter "
                f"than the stored {stored.index.min().date()} – {stored.index.max().date()}"))
            return None
    # The catalog describes public instruments only. Prefer existing provider
    # metadata when present; explicit forced refresh still consults Yahoo.
    info = ({**info_hint, **(meta.get("info") or {})}
            if info_hint and reason != "forced" else fetch_info(ticker))
    # keep: Yahoo info already known (if this fetch fails) and the stored range
    meta = {k: v for k, v in meta.items()
            if k in ("currency", "exchange", "info", "history_start", "history_end", "shares",
                     "fund_assets", "cap_checked")}
    if info:
        meta["info"] = {**meta.get("info", {}), **info}
    from data import shares
    meta.update(shares.ensure(ticker, meta))  # outside the catalog: once, with the first download
    meta.update({"schema": SCHEMA_VERSION, "last_checked": _now_str(),
                 "last_full_download": _now_str(), "full_download_reason": reason})
    expected = expected_last_session(ticker, now)
    if not end and new.index.max() < expected:           # asked: the source does not have it
        meta["empty_check"] = {"session": str(expected.date()), "at": str(_utc(now))}
    return save_cache(ticker, new, meta)


def get_data(ticker: str, force: bool = False, extras: bool = False, now=None,
             start=None, end=None, add: bool = True, info_hint=None):
    """
    Return (df, source) and, when `add`, put the instrument in the current
    user's cache (workspace). `extras=True` also fetches Adj Close + Dividends
    (kept from then on).

    Coverage — what the stored history holds, never the period of an analysis:
      start=None   keep the stored range (a new history: everything available)
      start=FULL   the whole history (a stored shorter one is extended)
      start=date   from that date; an earlier start than the stored one extends
                   the history (downloaded again from `start`, so Adjusted Close
                   stays on one adjustment basis); a later one never truncates
      end=date     custom range: the history stops there (not updated after
                   it); end=None, or a later end, brings it up to date again.
    The incremental daily update is what happens when nothing above applies.
    source is one of: "cache", "updated", "downloaded", "extended",
    "redownloaded" (Yahoo re-adjusted the history: split/dividend), "empty".
    """
    t0 = time.perf_counter()
    with _fetch_lock(ticker):
        df, src = _get_data(ticker, force, extras, now, start, end, info_hint)
    _LOG_DL.debug("download.ticker ticker=%s source=%s rows=%d duration_ms=%.0f%s",
                  ticker, src, 0 if df is None else len(df),
                  (time.perf_counter() - t0) * 1000,
                  "" if df is not None and not df.empty
                  else f" error={fetch_error(ticker)[0]}")
    if add and df is not None and not df.empty:
        add_to_workspace([ticker])
    return df, src


def add_to_workspace(tickers):
    """Put downloaded public histories in the current user's cache (one
    workspace write for the whole list); imports and core data are not added."""
    keep = [t for t in tickers if not is_private(t) and not _in_seed(t)]
    if keep:
        ws.add_assets(keep)


# --- Download engine ---------------------------------------------------------------------
# Every multi-ticker download (Catalog, Cache, Watchlists, Optimizer, Black–
# Litterman, backup restore, scheduled update) goes through fetch_many:
#   * bounded concurrency: DOWNLOAD_WORKERS threads, one pool per job, never
#     nested (get_data downloads one ticker with yfinance threads=False);
#     yfinance 1.8 keeps its download state per call, so concurrent calls are
#     safe; all of them share the process-wide request pacing (_yahoo_gate);
#   * the first ticker runs alone: it opens the Yahoo session and, if Yahoo is
#     rate limiting, stops the job before the other requests are sent;
#   * retries with exponential backoff and jitter only for transient errors
#     (not for "not found", "no data", or a rate limit that already waited);
#   * a persistent rate limit stops the job: the tickers not started are
#     reported "not attempted" (their stored data is unchanged);
#   * counters, errors and status text belong to the job (Job), the worker
#     threads are bound to the caller's workspace, and the workspace is
#     updated once at the end;
#   * progress and status callbacks run in the caller's thread only (safe for
#     Streamlit elements).
# yfinance asks Yahoo one ticker per HTTP request even for a multi-ticker
# yf.download, so the job schedules tickers rather than multi-ticker calls.
DOWNLOAD_WORKERS = 6
TRANSIENT_ERRORS = ("error",)


@dataclass
class Fetched:
    ticker: str
    ok: bool                     # current data, no error
    source: str | None           # get_data source ("cache", "updated", "downloaded", ...)
    rows: int = 0                # rows available after the call (kept data included)
    error: tuple | None = None   # (kind, detail)


def _jitter() -> float:
    import random
    return random.random()


def _fetch_one(job: Job, tk: str, kw: dict, hint, attempts: int, backoff: float,
               sleep, check) -> Fetched:
    if job.stop.is_set():
        return Fetched(tk, False, None,
                       error=("not_attempted", "not attempted: Yahoo rate limit"))
    src, rows, err = None, 0, ("no_data", "")
    for attempt in range(max(1, attempts)):
        job.errors.pop(tk, None)
        LAST_ERRORS.pop(tk, None)
        try:
            df, src = get_data(tk, add=False, info_hint=hint, **kw)
            rows = 0 if df is None else len(df)
            err = job.errors.get(tk) or LAST_ERRORS.get(tk)
            if rows and err is None:
                if check is not None:
                    check(df)
                return Fetched(tk, True, src, rows)
            err = err or fetch_error(tk)
        except Exception as e:
            err = ("error", str(e) or type(e).__name__)
        if err[0] not in TRANSIENT_ERRORS or attempt >= attempts - 1:
            break
        _stat("retries", 1)
        sleep(backoff * 2 ** attempt * (1 + 0.25 * _jitter()))
    if err[0] == "rate_limited":
        job.stop.set()
    return Fetched(tk, False, src, rows, err)


def fetch_many(tickers, *, workers: int | None = None, attempts: int = 3,
               backoff: float = 2.0, sleep=None, progress=None, status=None,
               add: bool = True, info_hints: dict | None = None, check=None,
               **kw) -> tuple:
    """Download / update `tickers` (get_data keyword arguments in `kw`).
    Returns ([Fetched in input order], Job). `progress(done, total, ticker)`
    and `status(text)` are called in the caller's thread."""
    tickers = list(dict.fromkeys(tickers))
    job = Job()
    sleep = sleep or time.sleep
    hints = info_hints or {}
    workers = max(1, workers or DOWNLOAD_WORKERS)
    space = ws.space()
    out = {}
    shown = [None]

    def task(tk):
        token = _JOB.set(job)
        try:
            with ws.bound(space):
                return _fetch_one(job, tk, kw, hints.get(tk), attempts, backoff, sleep, check)
        finally:
            _JOB.reset(token)

    def done(r: Fetched):
        out[r.ticker] = r
        if progress is not None:
            progress(len(out), len(tickers), r.ticker)

    def pump():
        if status is not None and job.status != shown[0]:
            shown[0] = job.status
            with contextlib.suppress(Exception):
                status(job.status or "")

    if tickers:
        done(contextvars.copy_context().run(task, tickers[0]))     # the probe, alone
        pump()
    rest = tickers[1:]
    if rest and workers > 1 and not job.stop.is_set():
        with ThreadPoolExecutor(max_workers=min(workers, len(rest)),
                                thread_name_prefix="download") as pool:
            pending = {pool.submit(contextvars.copy_context().run, task, tk) for tk in rest}
            while pending:
                finished, pending = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
                pump()
                for f in finished:
                    done(f.result())
    else:
        for tk in rest:
            done(contextvars.copy_context().run(task, tk))
            pump()
    results = [out[t] for t in tickers]
    if add:
        add_to_workspace([r.ticker for r in results if r.rows])
    return results, job


def _retry_incomplete_info(ticker: str, meta: dict):
    """No info yet, or an incomplete one (e.g. Yahoo refused Ticker.info on a
    server): asked again at most once a day, and only when the history itself
    needs a request anyway (never for valid cached data); known values kept."""
    today = pd.Timestamp.today().strftime("%Y-%m-%d")
    info = meta.get("info") or {}
    if (info.get("name") and info.get("type")) or meta.get("info_checked") == today:
        return
    meta["info"] = {**info, **fetch_info(ticker)}
    meta["info_checked"] = today
    _update_meta(ticker, {"info": meta["info"], "info_checked": today})


def _get_data(ticker, force, extras, now, start, end, info_hint=None):
    df, meta = load_cache(ticker)

    if meta.get("imported") and df is not None and not df.empty:
        return df, "cache"

    cached = df is not None and not df.empty
    stored_end = meta.get("history_end")
    keep_extras = extras or (cached and has_extras(df))

    pre_euro = has_pre_euro_rows(ticker, df, meta)
    longer = False
    have = meta.get("history_start") if cached else None     # None: full history
    if start is not None:
        s = None if start == FULL else str(pd.Timestamp(start).date())
        if not cached:
            meta.pop("history_start", None)
            if s:
                meta["history_start"] = s
        elif have and (s is None or s < have):      # an extension
            meta.pop("history_start", None)
            if s:
                meta["history_start"] = s
            longer = True
    expected = expected_last_session(ticker, now)
    if not cached:
        meta.pop("history_end", None)
        if end is not None and pd.Timestamp(end) < expected:
            meta["history_end"] = str(pd.Timestamp(end).date())
    elif meta.get("history_end") and (end is None or str(pd.Timestamp(end).date())
                                      > meta["history_end"]):
        # a later end (or none: up to date) -> the custom range is lifted
        if end is not None and pd.Timestamp(end) < expected:
            meta["history_end"] = str(pd.Timestamp(end).date())
        else:
            meta.pop("history_end", None)
    if not cached or force or (extras and not has_extras(df)) or pre_euro or longer:
        reason = ("forced" if force else "new ticker" if not cached
                  else "history extended" if longer
                  else "pre-2002 history from an older version" if pre_euro
                  else "Adj Close & Dividends requested")
        new = _full_download(ticker, meta, reason, keep_extras, now, info_hint,
                             stored=None if pre_euro else df)
        if new is None:
            return (df, "cache") if cached else (None, "empty")
        if cached and not force and not pre_euro:
            return new, "extended"
        return new, "downloaded"

    last_cached = df.index.max()
    if meta.get("history_end"):                       # custom range: not updated after it
        expected = min(expected, pd.Timestamp(meta["history_end"]))
    if last_cached >= expected:
        # valid cached data: no request and no metadata write (Last checked is
        # the last time the provider was asked); only a lifted range is saved
        if meta.get("history_end") != stored_end:
            _update_meta(ticker, {"history_end": meta.get("history_end")})
        return df, "cache"

    # Yahoo had nothing for this same session a moment ago (e.g. a holiday our
    # calendar ignores, or data not published yet) -> don't ask again yet
    now_utc = _utc(now)
    empty = meta.get("empty_check") or {}
    if empty.get("session") == str(expected.date()):
        at = pd.to_datetime(empty.get("at"), utc=True, errors="coerce")
        if pd.notna(at) and now_utc - at < pd.Timedelta(minutes=RECHECK_MINUTES):
            return df, "cache"

    _retry_incomplete_info(ticker, meta)
    from data import shares
    upd = shares.ensure(ticker, meta)        # a history saved before: its capitalization
    if upd:
        meta.update(upd)
        _update_meta(ticker, {**upd, "market_cap": shares.latest_cap(ticker, meta, df["Close"])})
    # a few sessions before the last cached one are requested again, so a
    # re-adjustment is detected on several overlapping observations
    new = download(ticker, start=last_cached - pd.Timedelta(days=OVERLAP_DAYS), now=now,
                   extras=keep_extras, end=meta.get("history_end"))
    if new.empty and _errs().get(ticker, ("",))[0] in ("error", "rate_limited"):
        return df, "cache"             # no answer: nothing is known, so nothing is noted (the
                                       # error is reported and the request can be repeated)
    meta["last_checked"] = _now_str()
    if new.empty or new.index.max() < expected:      # asked: the source does not have it
        meta["empty_check"] = {"session": str(expected.date()), "at": str(now_utc)}
    else:
        meta.pop("empty_check", None)
    if new.empty or new.index.max() <= last_cached:
        _update_meta(ticker, {"last_checked": meta["last_checked"],
                              "empty_check": meta["empty_check"],
                              "history_end": meta.get("history_end")})
        return df, "cache"

    if _adjusted_since_cache(df, new):
        full = _full_download(ticker, meta, "split/dividend adjustment", keep_extras, now,
                              info_hint, stored=df, whole=True)
        if full is not None:
            return full, "redownloaded"
        # The replacement failed: never append prices of a new adjustment basis
        # to the old one. The last valid history is kept and the pending
        # reconciliation is recorded (retried at the next update).
        _errs()[ticker] = ("adjustment_pending",
                               "the provider re-adjusted the history (split, dividend or "
                               "correction) and the full re-download failed: the stored "
                               "history is kept unchanged")
        _update_meta(ticker, {"adjustment_pending": str(now_utc),
                              "last_checked": meta["last_checked"]})
        return df, "adjustment_pending"
    meta.pop("adjustment_pending", None)

    combined = pd.concat([df, new])
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    return save_cache(ticker, combined, meta), "updated"


# --- Overview ----------------------------------------------------------------------
def coverage_label(meta: dict) -> str:
    """The stored range as requested: "Full history", "From 2016-12-06",
    "2010-01-04 → 2020-12-31" (custom range) or "Imported"."""
    if meta.get("imported"):
        return "Imported"
    s, e = meta.get("history_start"), meta.get("history_end")
    if e:
        return f"{s or 'start'} → {e}"
    return f"From {s}" if s else "Full history"


@functools.lru_cache(maxsize=65536)
def _parse_date(value: str) -> pd.Timestamp:
    try:
        return pd.Timestamp(value)
    except (ValueError, TypeError, OverflowError):
        return pd.NaT


def as_date(value, local: bool = False):
    """A stored date (ISO text, as the metadata keep them) as a Timestamp; NaT
    when missing or unreadable. Remembered per text: pd.to_datetime guesses the
    format of every single value (about 1 ms each), which made tables of a few
    hundred titles slow. `local`: a time stored with its zone (UTC), on the
    clock of this server, without the zone (as "last_checked")."""
    if value is None or value == "":
        return pd.NaT
    ts = value if isinstance(value, pd.Timestamp) else _parse_date(str(value))
    if local and ts is not pd.NaT and ts.tzinfo is not None:
        ts = pd.Timestamp(ts.to_pydatetime().astimezone().replace(tzinfo=None))
    return ts


def freshness(ticker: str, meta: dict, now=None) -> str:
    """Up to date · Update due · No data yet · Stale (see behind) · Update failed
    · Range end (custom range) · Imported."""
    if meta.get("imported"):
        return "Imported"
    to = as_date(meta.get("to"))
    if meta.get("history_end"):
        return "Range end" if pd.notna(to) else "Stale"
    pre_euro = (euro_cutoff(ticker) is not None and pd.notna(as_date(meta.get("from")))
                and as_date(meta.get("from")) < EURO_START)
    state = "Stale" if pre_euro else behind(ticker, to, _asked(meta) or None, now)
    if not state:
        return "Up to date"
    failure = meta.get("last_failure")
    # a failure of a session that has arrived since (the daily job) is over
    if failure and not (failure.get("session") and to >= as_date(failure["session"])):
        return "Update failed"
    return state


def note_failure(ticker: str, why):
    """Remember (why: text) or clear (None) the failure of the last update of a
    shared history: a stale history is shown as "Update failed" until an update
    succeeds. Only the shared copy actually read is touched (never seed/ from
    the app, never an import)."""
    meta = _read_meta_ro(ticker)
    old = meta.get("last_failure") or {}
    new = {"why": str(why)[:300], "session": str(expected_last_session(ticker).date())
           } if why else {}
    if not meta or meta.get("imported") or all(old.get(k) == new.get(k)
                                               for k in ("why", "session")):
        return
    _update_meta(ticker, {"last_failure": {"at": _now_str(), **new} if new else None})


@ws.consistent_read
def _cap_columns(ticker: str, meta: dict) -> dict:
    """Market capitalization at the last Close (stored with the prices; for a
    history saved before, computed from the same metadata)."""
    from data import shares
    cap = meta.get("market_cap")
    if cap is not None and cap.get("v") != shares.CAP_VERSION:
        cap = None                          # stored by an older version: computed again
    if cap is None and (meta.get("info") or {}).get("type") in ("Stock",) + shares.FUNDS:
        cap = shares.latest_cap(ticker, meta)            # saved before: computed once here
    return {"Market cap (bn)": cap["value"] / 1e9 if cap else float("nan"),
            "Market cap currency": cap["currency"] if cap else "",
            "Market cap date": as_date(cap["date"]) if cap else pd.NaT}


@cached_table
def cache_overview(now=None) -> pd.DataFrame:
    """One row per history of MY cache (core data, my shared histories, my
    imports). Uses the stats stored in the metadata, so the data files are only
    read for caches that predate them."""
    from data import index_groups, indices
    core = set(indices.core_tickers()) | seed_tickers()
    wsdata = ws.load()
    rows = []
    for tk in cached_tickers():
        try:
            meta = _read_meta_ro(tk)
            if not _read_paths(tk)[0].exists() or not meta.get("to"):
                df, _ = load_cache(tk)             # migrates legacy CSV
                if df is None:
                    raise ValueError("unreadable history file (it is downloaded again "
                                     "on its next use)")
                meta = _read_meta(tk)
            to = as_date(meta.get("to"))
            imported = bool(meta.get("imported"))
            cols = meta.get("columns", [])
            ai = asset_info(tk)
            pq = _read_paths(tk)[0]
            first = as_date(meta.get("from"))
            fresh = freshness(tk, meta, now)
            rows.append({
                "Ticker": tk,
                "Category": ("Core" if tk in core else "Imported" if imported
                             else "Personal"),
                "Name": ai["name"] or "",
                "Type": ai["type"] or "",
                "Sector": ai["sector"] or "",
                "Exchange": (meta.get("info") or {}).get("exchange") or "",
                "Country": ai["country"] or "",
                "Index": index_groups.label(tk, wsdata),
                "Source": ("CSV import" if imported else
                           CB_SERIES.get(tk, "Yahoo")),
                "Currency": ai["currency"] or "",
                "From": first,
                "To": to,
                "Rows": int(meta.get("rows", 0)),
                "Coverage (years)": round((to - first).days / 365.25, 1),
                "Stored range": coverage_label(meta),
                "Size (KB)": round(pq.stat().st_size / 1024, 1),
                "Last update": as_date(meta.get("saved") or meta.get("last_full_download"),
                                       local=True),
                "Auto update": tk in core or auto_update_enabled(tk),
                "Last close": meta.get("last_close"),
                **_cap_columns(tk, meta),
                "Adj Close": "Adj Close" in cols,
                "Dividends": "Dividends" in cols,
                "Freshness": fresh,
                "Missing sessions": ", ".join(meta.get("gaps") or []),
                "Stale": fresh in ("Stale", "Update failed"),
                "Last checked": as_date(meta.get("last_checked")),
                "Error": "",
            })
        except Exception as e:
            rows.append({
                "Ticker": tk, "Category": "", "Name": "", "Type": "", "Sector": "",
                "Exchange": "", "Coverage (years)": float("nan"), "Stored range": "",
                "Size (KB)": float("nan"), "Last update": pd.NaT, "Auto update": False,
                "Country": "", "Index": "", "Source": "?",
                "Currency": "", "From": pd.NaT,
                "To": pd.NaT, "Rows": 0, "Last close": float("nan"),
                "Market cap (bn)": float("nan"), "Market cap currency": "",
                "Market cap date": pd.NaT,
                "Adj Close": False, "Dividends": False, "Freshness": "", "Missing sessions": "",
                "Stale": False, "Last checked": pd.NaT, "Error": str(e),
            })
    return pd.DataFrame(rows)


ISO_CURRENCIES = {
    "USD", "EUR", "GBP", "CHF", "JPY", "CNY", "HKD", "CAD", "AUD", "NZD", "SEK", "NOK",
    "DKK", "PLN", "CZK", "HUF", "RON", "TRY", "ILS", "ZAR", "BRL", "MXN", "ARS", "CLP",
    "INR", "KRW", "TWD", "SGD", "THB", "MYR", "IDR", "PHP", "SAR", "AED", "QAR", "KWD",
    "RUB", "ISK", "EGP", "NGN", "VND",
}
INFO_FIELDS = ("name", "type", "currency", "sector", "industry", "country")

# Names shown when neither the user nor Yahoo provide one
KNOWN_NAMES = {
    "^892400-USD-STRD": "MSCI ACWI (USD, standard)",
    "ACWI": "iShares MSCI ACWI ETF",
}


def _inferred_info(ticker: str) -> dict:
    """What can be guessed from the symbol alone."""
    out = {}
    m = re.fullmatch(r"([A-Z]{3})([A-Z]{3})=X", ticker)
    if m and {m.group(1), m.group(2)} <= ISO_CURRENCIES:
        out.update(type="Currency", currency=m.group(2), name=f"{m.group(1)}/{m.group(2)}")
    elif ticker.startswith("^"):
        out["type"] = "Index"
    m = re.search(r"-([A-Z]{3})-", ticker)              # MSCI style ^892400-USD-STRD
    if m and m.group(1) in ISO_CURRENCIES:
        out.setdefault("currency", m.group(1))
    if ticker == "ACWI":
        out.update(type="ETF", currency="USD")
    if ticker in KNOWN_NAMES:
        out.setdefault("name", KNOWN_NAMES[ticker])
    return out


@ws.consistent_read
def asset_info(ticker: str, auto_only: bool = False) -> dict:
    """Effective name, type, currency, sector, industry of a cached ticker.
    Priority: the user's values (Cache tab) > Yahoo's (the catalog's country when
    it has none) > guessed from the symbol.
    auto_only=True ignores the user's values (what Yahoo / the symbol say)."""
    meta = _read_meta_ro(ticker)                         # read only: new dicts built below
    from data import indices
    yahoo = dict(meta.get("info") or {})
    if ticker in indices.BENCHMARK_MARKETS:
        country, currency = indices.BENCHMARK_MARKETS[ticker]
        yahoo["country"] = country
        yahoo.setdefault("currency", currency)
    elif ticker == "ACWI":
        yahoo["country"] = "WORLD"
    elif not yahoo.get("country"):               # downloaded before the app kept it
        from data import catalog
        yahoo["country"] = catalog.country(ticker)
    if meta.get("currency"):                             # stored by older versions
        yahoo.setdefault("currency", meta["currency"])
    if auto_only:
        user = {}
    else:
        from data import workspace as ws
        user = ws.labels(ticker)                         # the current user's labels only
    guess = _inferred_info(ticker)
    if ticker in RISK_FREE_INFO:                         # a rate, whatever Yahoo calls it
        yahoo.update(RISK_FREE_INFO[ticker])
    return {f: (user.get(f) or yahoo.get(f) or guess.get(f) or None) for f in INFO_FIELDS}


@ws.consistent_read
def set_user_info(ticker: str, **fields):
    """Store the current user's values (name, type, currency, sector, industry)
    for a ticker, in their private workspace: other users keep the provider's
    values. An empty value removes the override. Only labels: the ticker, its
    file and its updates never change."""
    from data import workspace as ws
    user = dict(ws.labels(ticker))
    for f, v in fields.items():
        if f not in INFO_FIELDS:
            raise ValueError(f"unknown field {f}")
        v = (v or "").strip() if isinstance(v, str) or v is None else v
        if f == "currency" and v and v not in ("GBp", "ZAc", "ILA"):   # keep minor units
            v = v.upper()
        if v:
            user[f] = v
        else:
            user.pop(f, None)
    ws.set_labels(ticker, user)


# Yahoo's sector names (the keys of yfinance.const.SECTOR_INDUSTY_MAPPING; a fixed
# list, so that importing yfinance - ~0.4 s - is not needed to show the page)
YF_SECTORS = ["Basic Materials", "Communication Services", "Consumer Cyclical",
              "Consumer Defensive", "Energy", "Financial Services", "Healthcare",
              "Industrials", "Real Estate", "Technology", "Utilities"]
CURRENCY_CHOICES = sorted(ISO_CURRENCIES) + ["GBp", "ILA", "ZAc"]
_FX_ON_YAHOO: dict = {}


def currency_on_yahoo(ccy: str) -> bool:
    """True if Yahoo quotes an exchange rate for `ccy` against the US dollar
    (direct or inverse), i.e. prices in it can be converted. Cached per session."""
    major = {"GBp": "GBP", "ILA": "ILS", "ZAc": "ZAR"}.get(ccy, ccy)
    if major == "USD":
        return True
    if major not in _FX_ON_YAHOO:
        ok = False
        for sym in (f"{major}USD=X", f"USD{major}=X"):
            try:
                d = yf.download(sym, period="1mo", progress=False, auto_adjust=False,
                                threads=False)
                if d is not None and not d.empty:
                    ok = True
                    break
            except Exception:
                continue
        _FX_ON_YAHOO[major] = ok
    return _FX_ON_YAHOO[major]


def validate_info(ticker: str, field: str, value: str) -> tuple:
    """Check a value the user wants to set against Yahoo Finance.
    Returns (ok, message): ok False = not a value Yahoo uses (rejected);
    ok True with a message = accepted but different from what Yahoo reports."""
    value = (value or "").strip()
    if len(value) > 200:
        return False, "Labels must be at most 200 characters"
    if not value or field in ("name", "country", "industry"):
        return True, None
    if field == "type" and value not in ASSET_TYPES:
        return False, f"'{value}' is not a valid type ({', '.join(ASSET_TYPES)})"
    if field == "sector" and value not in YF_SECTORS:
        return False, f"'{value}' is not a Yahoo Finance sector ({', '.join(YF_SECTORS)})"
    if field == "currency":
        if value not in CURRENCY_CHOICES:
            return False, f"'{value}' is not a currency code used by Yahoo Finance"
        if not currency_on_yahoo(value):
            return False, f"Yahoo Finance has no exchange rate for {value}"
    yahoo_val = asset_info(ticker, auto_only=True).get(field)
    if yahoo_val and yahoo_val != value:
        return True, f"{ticker}: Yahoo Finance reports {field} '{yahoo_val}', you set '{value}'"
    return True, None


def refresh_info(ticker: str) -> dict:
    """Download Yahoo's info (name, type, currency, sector, ...) again for a
    Yahoo ticker and store it; the user's values are kept. Returns the info."""
    meta = _read_meta(ticker)
    if meta.get("imported"):
        return {}
    info = fetch_info(ticker)
    if info:
        _update_meta(ticker, {"info": info})
    return info


def auto_update_enabled(ticker: str) -> bool:
    """The current user's preference: include this history of my cache in the
    updates of my cache (on by default for downloads; never CSV imports; core
    data are always updated by the scheduled job)."""
    from data import workspace as ws
    if is_private(ticker):
        return False
    p = ws.assets().get(ticker)
    return p is not None and p.get("auto_update", True) is not False


def set_auto_update(ticker: str, on: bool):
    from data import workspace as ws
    ws.set_pref([ticker], "auto_update", bool(on))


@ws.consistent_read
def fingerprint(tickers) -> tuple:
    """A light fingerprint of the data a result was computed from: for each
    ticker the file actually read (cache/ or seed/), its modification time and
    size, and the effective currency. Only file metadata is read (os.stat and
    the in-memory metadata), never the history: any rewrite of the prices —
    new sessions or corrections of past values with the same last date —
    changes it, while edits of names or notes do not."""
    out = []
    for t in sorted(set(tickers)):
        pq = _read_paths(t)[0]
        try:
            st_ = pq.stat()
            stamp = (str(pq), st_.st_mtime_ns, st_.st_size)
        except OSError:
            stamp = None
        out.append((t, stamp, ticker_currency(t)))
    return tuple(out)


def ticker_currency(ticker: str):
    """Effective trading currency (user > Yahoo > symbol), or None."""
    return asset_info(ticker)["currency"]


def display_name(ticker: str):
    """Effective name (user > Yahoo > known default), or None. Only a label: the
    ticker (file name and Yahoo symbol) never changes, so the history keeps
    updating from Yahoo."""
    return asset_info(ticker)["name"]
