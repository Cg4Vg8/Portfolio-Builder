"""
Parse user CSV histories (instruments not on Yahoo Finance) into the cache
format: DatetimeIndex "Date" + Open, High, Low, Close, Volume, plus
Adj Close / Dividends when the user says the file has them.

Files come from banks, fund houses and spreadsheets of several countries, so
the separator, the order of day and month and the decimal mark are read from
the whole file, never guessed value by value: a file that can be read in two
ways is refused with the reason, and what is left out is reported.
"""
import csv
import re

import numpy as np
import pandas as pd


def ticker_from_filename(filename: str) -> str:
    """Default ticker for an imported file: the file name without extension,
    upper case, characters not allowed in a ticker replaced by '-'
    ("vanguard500_with_adj_div.csv" -> "VANGUARD500-WITH-ADJ-DIV")."""
    stem = filename.rsplit(".", 1)[0] if "." in filename else filename
    out = "".join(c if (c.isalnum() and c.isascii()) or c in ".-^=&" else "-"
                  for c in stem.strip().upper())
    out = "-".join(part for part in out.split("-") if part)      # no repeated '-'
    return (out.lstrip(".-=&") or "IMPORTED")[:25]


def _text(raw: bytes) -> str:
    """The text of an uploaded file (UTF-8, UTF-16 with its mark, or Western
    European). ValueError: empty, or not a text file."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):              # "Unicode text" of Excel
        try:
            text = raw.decode("utf-16")
        except UnicodeDecodeError:
            raise ValueError("not a text file: save the sheet as CSV") from None
    elif b"\x00" in raw or raw.startswith(b"PK\x03\x04"):         # .xlsx, .zip, images...
        raise ValueError("not a text file: save the sheet as CSV")
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1252", errors="replace")
    if not text.strip():
        raise ValueError("the file is empty")
    return text


# --- lists of tickers -------------------------------------------------------------------
LIST_HEADERS = ("ticker", "tickers", "symbol", "symbols")


def parse_ticker_list(raw_bytes: bytes) -> tuple:
    """Tickers from an uploaded list file (CSV or plain text).

    With a Ticker / Symbol header, only that column is read (all the values of
    each row when it is the only column): one ticker per value, so a value with
    spaces is not a ticker. Without a header: one ticker per row or several per
    row, separated by commas, semicolons or spaces; a table whose other columns
    are not tickers (names, weights) gives its first column.
    Returns (valid, invalid) as cache_store.normalize_tickers; an empty or
    unreadable file gives ([], []) instead of an error."""
    from data.cache_store import is_valid_ticker, normalize_tickers
    try:
        text = _text(raw_bytes)
    except ValueError:
        return [], []
    rows = [[c.strip().strip("\"'").strip() for c in re.split(r"[,;\t]", line)]
            for line in text.splitlines() if line.strip(" ,;\t")]
    if not rows:
        return [], []
    head = [c.lower() for c in rows[0]]
    col = next((i for i, h in enumerate(head) if h in LIST_HEADERS), None)
    if col is not None:
        cells = [c for r in rows[1:] for c in (r if len(head) == 1 else r[col:col + 1])]
        cells = list(dict.fromkeys(c.upper() for c in cells if c))
        return ([c for c in cells if is_valid_ticker(c)],
                [c for c in cells if not is_valid_ticker(c)])
    others = [c for r in rows for c in r[1:] if c]
    first = [r[0] for r in rows if r[0]]
    if (any(not is_valid_ticker(c.upper()) for c in others)
            and all(is_valid_ticker(c.upper()) for c in first)):
        return normalize_tickers(first)
    return normalize_tickers([c for r in rows for c in r])


# --- price histories --------------------------------------------------------------------
DATE_NAMES = ("date", "datetime", "time", "timestamp")
DATE_NAMES_IF = ("data", "datum", "fecha")          # only if the column holds dates
CLOSE_NAMES = ("close", "price", "chiusura", "prezzo", "ultimo", "nav", "quota", "valore quota")
OPEN_NAMES = ("open", "apertura")
HIGH_NAMES = ("high", "massimo", "max")
LOW_NAMES = ("low", "minimo", "min")
VOLUME_NAMES = ("volume", "vol.", "vol", "volumi")
ADJ_NAMES = ("adj close", "adjclose", "adj_close", "adj price", "adj_price",
             "adjusted close", "adjusted_close", "chiusura rettificata")
DIV_NAMES = ("dividends", "dividend", "div", "dividendi", "dividendo")


def _table(text: str, limit: int | None = None) -> pd.DataFrame:
    """The file as a table of texts, first row = header (generated names when
    the first row already holds data). The separator (comma, semicolon, tab or
    |) is the one that gives the most columns, the same in the header and in
    the rows. `limit`: read only the first lines."""
    lines = [x for x in text.splitlines()[:limit] if x.strip()]
    if lines and re.match(r"(?i)^sep=.$", lines[0].strip()):          # a hint for Excel
        lines = lines[1:]

    def split(sep, some):
        return [r for r in csv.reader(some, delimiter=sep) if any(r)]
    best = None
    for sep in (";", "\t", "|", ","):
        rows = split(sep, lines[:50])
        width = len(rows[0]) if rows else 0
        same = sum(len(r) == width for r in rows) / len(rows) if rows else 0
        if width >= 2 and (best is None or (same, width) > best[:2]):
            best = (same, width, sep)
    if best is None:
        raise ValueError("The CSV needs a date column plus at least one price column "
                         "(separated by commas, semicolons or tabs).")
    sep = best[2]
    rows = split(sep, lines)
    head = [c.strip().lstrip("\ufeff") for c in rows[0]]
    width = len(head)
    if _date_kind(head[0]) and all(_NUMBER.match(c) or not c for c in head[1:]):
        body, head = rows, ["Date"] + [f"column {i}" for i in range(1, width)]   # no header
        start = 1
    else:
        body, start = rows[1:], 2
    while width > 2 and not head[-1] and not any(len(r) >= width and r[width - 1].strip()
                                                 for r in body):
        width, head = width - 1, head[:-1]                      # a separator closes each row
    if not body:
        raise ValueError("the file has a header but no rows")
    for i, r in enumerate(body):
        if len(r) != width:
            if any(c.strip() for c in r[width:]):
                raise ValueError(f"row {i + start} has {len(r)} values but the header has "
                                 f"{width}" + (": with decimal commas, separate the columns "
                                               "with semicolons" if sep == "," else ""))
            body[i] = (r + [""] * width)[:width]
    names = []
    for i, h in enumerate(head):
        h = h or f"column {i}"
        names.append(h if h not in names else f"{h}.{i}")                     # no name twice
    out = pd.DataFrame(body, columns=names, dtype=object)
    out.attrs["sep"] = sep
    return out


_NUMBER = re.compile(r"^[-+]?[\d.,'\s\u00a0\u202f]*\d[\d.,]*\s*[%KMBkmb€$£]?$")
_YMD = re.compile(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?:[T\s,].*)?$")
_NUM = re.compile(r"^(\d{1,2})([-/.])(\d{1,2})[-/.](\d{4}|\d{2})(?:[T\s,].*)?$")
_COMPACT = re.compile(r"^(?:19|20)\d{6}$")
_WORDS = re.compile(r"[A-Za-z]{3}")


def _date_kind(cell: str):
    """How a cell writes a date: "ymd" (2024-01-31, 20240131), "num"
    (31/01/2024 or 01/31/2024), "words" (31 Jan 2024), or None."""
    c = str(cell).strip()
    if _YMD.match(c) or _COMPACT.match(c):
        return "ymd"
    if _NUM.match(c):
        return "num"
    if _WORDS.search(c) and re.search(r"\d", c) and pd.notna(
            pd.to_datetime(c, errors="coerce", format="mixed")):
        return "words"
    return None


def _same_format(c: pd.Series, formats: list) -> list:
    """[(format, dates)] of the `formats` that read every cell of `c`."""
    out = []
    for f in formats:
        try:
            out.append((f, pd.to_datetime(c, format=f)))
        except (ValueError, TypeError):
            pass
    return out


def _dates(cells: pd.Series, column: str) -> tuple:
    """(dates, note): the order of day and month is decided on the whole
    column. ValueError when it cannot be decided, or when the column holds
    dates written in different ways."""
    c = cells.str.strip()
    out = pd.Series(pd.NaT, index=c.index, dtype="datetime64[ns]")
    given = c[c != ""]
    if given.empty:
        raise ValueError(f"Could not parse dates from column '{column}'.")
    unclear = (f"the dates of column '{column}' can be read as day/month or as month/day "
               f"(e.g. '{given.iloc[0]}'): write them as YYYY-MM-DD")

    def note(day_first):
        return "dates read as " + ("day/month/year" if day_first else "month/day/year")

    # the usual case: every cell in one plain format (fast, whole column at once)
    m = _NUM.match(given.iloc[0])
    if m and not given.iloc[0][m.end(4):]:
        q, y = m.group(2), "%Y" if len(m.group(4)) == 4 else "%y"
        got = _same_format(given, [f"%d{q}%m{q}{y}"] + ([f"%m{q}%d{q}{y}"] if q != "." else []))
        if len(got) > 1:
            raise ValueError(unclear)
        if got:
            out[given.index] = got[0][1]
            return out, note(got[0][0].startswith("%d"))
    elif _YMD.match(given.iloc[0]):
        got = _same_format(given, ["%Y-%m-%d"])
        if got:
            out[given.index] = got[0][1]
            return out, None

    # otherwise cell by cell: times, blanks, totals and notes among the dates
    ymd, num = given.str.extract(_YMD), given.str.extract(_NUM)
    compact = given.str.match(_COMPACT)
    is_ymd, is_num = ymd[0].notna(), num[0].notna()

    def when(y, m, d):
        return pd.to_datetime(pd.DataFrame({"year": y, "month": m, "day": d}).astype(float),
                              errors="coerce")
    left = given[~(is_ymd | is_num | compact)]
    words = pd.to_datetime(left[left.str.contains(_WORDS) & left.str.contains(r"\d")],
                           errors="coerce", format="mixed", utc=True).dropna()
    found = {"ymd": given[is_ymd | compact], "num": given[is_num], "words": given[words.index]}
    found = {k: v for k, v in found.items() if len(v)}
    if sum(map(len, found.values())) * 2 < len(given):
        raise ValueError(f"Could not parse dates from column '{column}'.")
    if len(found) > 1:
        raise ValueError(f"dates written in different ways in column '{column}' (e.g. "
                         + " and ".join(f"'{v.iloc[0]}'" for v in found.values()) + ")")
    if "words" in found:
        out[words.index] = words.dt.tz_localize(None).dt.normalize()
        return out, None
    if "ymd" in found:
        got = ymd[is_ymd]
        out[got.index] = when(got[0], got[1], got[2])
        got = given[compact & ~is_ymd]
        out[got.index] = when(got.str[:4], got.str[4:6], got.str[6:8])
        return out, None
    got = num[is_num]
    first, second, y = got[0].astype(int), got[2].astype(int), got[3].astype(int)
    y = y.where(y > 99, y + np.where(y < 69, 2000, 1900))
    day_first = bool((first > 12).any() or (got[1] == ".").all())
    month_first = bool((second > 12).any())
    if day_first and month_first:
        raise ValueError(f"dates in two different orders in column '{column}': some are "
                         "day/month, others month/day")
    if not (day_first or month_first):
        raise ValueError(unclear)
    out[got.index] = when(y, second, first) if day_first else when(y, first, second)
    return out, note(day_first)


_GROUPED = re.compile(r"^[-+]?[1-9]\d{0,2}[.,]\d{3}$")            # 1.234 or 1,234
_PLAIN = re.compile(r"^[-+]?[\d.,]*\d[\d.,]*(?:[eE][-+]?\d+)?$")
_DIGITS = str.maketrans("23456789", "11111111")            # the shape: 1 = any digit, or 0
_NOISE = dict.fromkeys(map(ord, " \t\u00a0\u202f'\u2019€$£"))      # spaces, currency signs
_SCALE = {"K": 1e3, "M": 1e6, "B": 1e9}


def _numbers(data: pd.DataFrame, sep: str) -> tuple:
    """(numeric table, note): the decimal mark is decided on every value of the
    file. ValueError when the values disagree or can be read in two ways."""
    if sep == ",":                                  # the plain format: nothing to decide
        try:
            return data.apply(pd.to_numeric), None
        except (ValueError, TypeError):
            pass
    # one text per column, a value per line: checked and rewritten as a whole
    text = {c: "\n".join(data[c].tolist()).translate(_NOISE) for c in data}
    shapes = {s for t in text.values() for s in t.translate(_DIGITS).split("\n")}
    seen, either = {}, {}                         # {decimal mark: a shape that shows it}
    for shape in sorted(shapes):
        n = shape.rstrip("KMBkmb%")
        pt, cm = n.count("."), n.count(",")
        if not (pt or cm) or not _PLAIN.match(n):
            continue
        if pt and cm:
            m = "." if n.rfind(".") > n.rfind(",") else ","
        elif pt > 1 or cm > 1:
            m = "," if pt else "."                               # repeated: thousands
        elif _GROUPED.match(n):                                  # 1.234: either way
            either.setdefault("." if pt else ",", shape)
            continue
        else:
            m = "." if pt else ","
        seen.setdefault(m, shape)

    def example(shape):
        return next(v for t in text.values() for v in t.split("\n")
                    if v.translate(_DIGITS) == shape)
    if len(seen) > 1:
        raise ValueError(f"numbers written in two ways (e.g. '{example(seen['.'])}' and "
                         f"'{example(seen[','])}')")
    usual = {",": ".", ";": ","}.get(sep)        # the decimal mark that goes with it
    if seen:
        dec = next(iter(seen))
    elif not either or set(either) == {usual}:
        dec = usual if either else "."
    else:
        raise ValueError(f"the numbers can be read in two ways (e.g. '"
                         f"{example(next(iter(either.values())))}': a thousand and more, or "
                         "three decimals): write them with a decimal point and without a "
                         "separator of the thousands")

    def number(t):
        t = t.replace(".", "").replace(",", ".") if dec == "," else t.replace(",", "")
        s = pd.Series(t.split("\n"), index=data.index, dtype=object)
        try:
            return pd.to_numeric(s)
        except (ValueError, TypeError):
            unit = s.str[-1:].str.upper().map(_SCALE)
            out = pd.to_numeric(s.where(unit.isna(), s.str[:-1]), errors="coerce")
            return out * unit.fillna(1.0)
    return (pd.DataFrame({c: number(t) for c, t in text.items()}),
            "decimal comma" if dec == "," else None)


def _read(raw) -> tuple:
    """(table of texts, name of its date column) of an uploaded file."""
    raw = raw if isinstance(raw, bytes) else raw.read()
    table = _table(_text(raw))
    named = [c for c in table.columns if c.lower() in DATE_NAMES] + [
        c for i, c in enumerate(table.columns)
        if c.lower() in DATE_NAMES_IF and table.iloc[:20, i].map(_date_kind).notna().any()]
    return table, (named or list(table.columns))[0]


def detect_csv_extras(raw_bytes: bytes) -> tuple:
    """(has Adj Close column, has Dividends column) from the CSV header."""
    try:
        names = {str(c).strip().lower() for c in _table(_text(raw_bytes), 50).columns}
    except ValueError:
        return False, False
    return bool(names & set(ADJ_NAMES)), bool(names & set(DIV_NAMES))


def read_history_csv(uploaded_file, has_adj: bool = False, has_div: bool = False) -> tuple:
    """
    Parse a user CSV into the cache format (DatetimeIndex + OHLCV columns,
    plus Adj Close / Dividends when the user says the file has them). Returns
    (history, notes): how the file was read when it is not the plain format
    (order of the dates, decimal comma) and the rows left out.

    Accepted layouts (a date column first, or named Date):
      * named columns (case-insensitive): Open, High, Low, Close (or Price),
        Volume; Adj Close (also "Adj Price"); Dividends; the Italian names too;
      * unnamed ordered columns, Yahoo order: O, H, L, C, [Adj Close], V,
        [Dividends] -> 5, 6 or 7 columns depending on the two flags;
      * a single price column, treated as Close (O/H/L = Close, Volume = 0).
    `has_adj` / `has_div`: the file contains that column. If ticked and the
    column is missing -> ValueError; if not ticked, the column is ignored.
    A row without a valid date, or with a Close of zero or less, is left out
    and reported.
    """
    raw, date_col = _read(uploaded_file)
    notes = []
    idx, order = _dates(raw[date_col], date_col)
    if order:
        notes.append(order)
    texts = raw.drop(columns=[date_col])
    lower = {str(c).strip().lower(): c for c in texts.columns}

    def name(*names):
        return next((lower[n] for n in names if n in lower), None)
    adj, div, close = name(*ADJ_NAMES), name(*DIV_NAMES), name(*CLOSE_NAMES)
    n_ordered = 5 + int(has_adj) + int(has_div)
    cols = None                                                   # {our name: its column}
    if close is None and texts.shape[1] == n_ordered and adj is None and div is None:
        # unnamed columns in Yahoo order: O, H, L, C, [Adj Close], V, [Dividends]
        ours = ["Open", "High", "Low", "Close"] + (["Adj Close"] if has_adj else []) \
            + ["Volume"] + (["Dividends"] if has_div else [])
        cols = dict(zip(ours, texts.columns, strict=True))
    elif close is None and texts.shape[1] == 1:
        close = texts.columns[0]                                 # single column -> Close
    elif close is None:
        raise ValueError(
            "Could not find a 'Close' column. Provide named columns, "
            f"{n_ordered} ordered columns (O, H, L, C"
            + (", Adj Close" if has_adj else "") + ", V"
            + (", Dividends" if has_div else "") + "), or a single close column."
        )
    if cols is None:
        if has_adj and adj is None:
            raise ValueError("'Adj Close' is ticked but the file has no such column "
                             "(name it Adj Close or Adj Price), or untick it.")
        if has_div and div is None:
            raise ValueError("'Dividends' is ticked but the file has no such column "
                             "(name it Dividends), or untick it.")
        cols = {"Open": name(*OPEN_NAMES), "High": name(*HIGH_NAMES), "Low": name(*LOW_NAMES),
                "Close": close, "Volume": name(*VOLUME_NAMES),
                "Adj Close": adj if has_adj else None, "Dividends": div if has_div else None}
        cols = {k: v for k, v in cols.items() if v is not None}
    data, marks = _numbers(texts[list(dict.fromkeys(cols.values()))], raw.attrs["sep"])
    if marks:
        notes.append(marks)
    out = pd.DataFrame({k: data[v] for k, v in cols.items()})
    for k in ("Open", "High", "Low"):
        out[k] = out.get(k, out["Close"])
    out["Volume"] = out.get("Volume", 0.0)
    if "Dividends" in out:
        out["Dividends"] = out["Dividends"].fillna(0.0)
    order = [c for c in ("Open", "High", "Low", "Close", "Volume", "Adj Close", "Dividends")
             if c in out] if close is not None else list(cols)
    out = out[order]
    # rows left out: without a date, or without a usable Close
    text = raw[close if close is not None else cols["Close"]].str.strip()
    filled = raw[date_col].str.strip() != ""
    bad_date, bad_price = idx.isna(), out["Close"].isna()
    for what, m, eg in (
            ("without a valid date", bad_date & filled, raw[date_col]),
            ("without a number as price", ~bad_date & bad_price & (text != ""), text),
            ("with a price of zero or less", ~bad_date & (out["Close"] <= 0), text)):
        if m.any():
            notes.append(f"{_rows(int(m.sum()))} {what} left out (e.g. '{eg[m].iloc[0][:30]}')")
    keep = ~bad_date & ~bad_price & ~(out["Close"] <= 0)
    out = out[keep]
    out.index = pd.DatetimeIndex(idx[keep], name="Date")
    if len(out) and out.index[0] > out.index[-1]:          # newest first: of two rows of one
        out = out[::-1]                                    # day, the first is the latest
    out = out.sort_index(kind="stable")
    twice = int(out.index.duplicated(keep="last").sum())
    if twice:
        out = out[~out.index.duplicated(keep="last")]
        notes.append(f"{_rows(twice)} of a day already in the file left out (the latest is "
                     "kept)")
    return _checked(out), notes


def _rows(n: int) -> str:
    return f"{n} row{'s' if n != 1 else ''}"


def import_history_csv(uploaded_file, has_adj: bool = False,
                       has_div: bool = False) -> pd.DataFrame:
    """The history of read_history_csv, without its notes."""
    return read_history_csv(uploaded_file, has_adj, has_div)[0]


def _checked(out: pd.DataFrame) -> pd.DataFrame:
    """The parsed history, if the cache (and a later backup restore) accepts it."""
    from data import cache_store as cs
    cs.check_prices("The CSV", out)
    return out
