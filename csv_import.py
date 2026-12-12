"""
Parse user CSV histories (instruments not on Yahoo Finance) into the cache
format: DatetimeIndex "Date" + Open, High, Low, Close, Volume, plus
Adj Close / Dividends when the user says the file has them.
"""
import io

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


def parse_ticker_list(raw_bytes: bytes) -> tuple:
    """Tickers from an uploaded list file (CSV or plain text).

    Any layout works: one ticker per row, several per row separated by commas,
    semicolons or spaces, with or without a header (Ticker / Symbol / Name).
    Returns (valid, invalid) as cache_store.normalize_tickers; an empty or
    unreadable file gives ([], []) instead of an error."""
    from cache_store import normalize_tickers
    for enc in ("utf-8-sig", "latin-1"):
        try:
            text = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        return [], []
    return normalize_tickers(text.replace('"', " ").replace("'", " "))


ADJ_NAMES = ("adj close", "adjclose", "adj_close", "adj price", "adj_price",
             "adjusted close", "adjusted_close")
DIV_NAMES = ("dividends", "dividend", "div")


def detect_csv_extras(raw_bytes: bytes) -> tuple:
    """(has Adj Close column, has Dividends column) from the CSV header."""
    try:
        header = pd.read_csv(io.BytesIO(raw_bytes), nrows=0).columns
    except Exception:
        return False, False
    names = {str(c).strip().lower() for c in header}
    return bool(names & set(ADJ_NAMES)), bool(names & set(DIV_NAMES))


def import_history_csv(uploaded_file, has_adj: bool = False,
                       has_div: bool = False) -> pd.DataFrame:
    """
    Parse a user CSV into the cache format (DatetimeIndex + OHLCV columns,
    plus Adj Close / Dividends when the user says the file has them).

    Accepted layouts (a date column first, or named Date):
      * named columns (case-insensitive): Open, High, Low, Close (or Price),
        Volume; Adj Close (also "Adj Price"); Dividends;
      * unnamed ordered columns, Yahoo order: O, H, L, C, [Adj Close], V,
        [Dividends] -> 5, 6 or 7 columns depending on the two flags;
      * a single price column, treated as Close (O/H/L = Close, Volume = 0).
    `has_adj` / `has_div`: the file contains that column. If ticked and the
    column is missing -> ValueError; if not ticked, the column is ignored.
    """
    raw = pd.read_csv(uploaded_file)
    if raw.shape[1] < 2:
        raise ValueError("The CSV needs a date column plus at least one price column.")

    # Identify the date column (named, else the first column)
    date_col = None
    for c in raw.columns:
        if str(c).strip().lower() in ("date", "datetime", "time", "timestamp"):
            date_col = c
            break
    if date_col is None:
        date_col = raw.columns[0]

    idx = pd.to_datetime(raw[date_col], errors="coerce")
    mask = idx.notna()
    if not mask.any():
        raise ValueError(f"Could not parse dates from column '{date_col}'.")
    data = raw.loc[mask].drop(columns=[date_col]).apply(pd.to_numeric, errors="coerce")
    data.index = idx[mask]
    data.index.name = "Date"
    data = data.sort_index()

    lower = {str(c).strip().lower(): c for c in data.columns}

    def pick(*names):
        for n in names:
            if n in lower:
                return data[lower[n]]
        return None

    adj, div = pick(*ADJ_NAMES), pick(*DIV_NAMES)
    close = pick("close", "price")
    n_ordered = 5 + int(has_adj) + int(has_div)

    if close is None and data.shape[1] == n_ordered and adj is None and div is None:
        # unnamed columns in Yahoo order: O, H, L, C, [Adj Close], V, [Dividends]
        cols = ["Open", "High", "Low", "Close"] + (["Adj Close"] if has_adj else []) \
            + ["Volume"] + (["Dividends"] if has_div else [])
        out = data.copy()
        out.columns = cols
        return _checked(out.dropna(subset=["Close"]))

    if close is None:
        if data.shape[1] == 1:
            close = data.iloc[:, 0]                    # single column -> Close
        else:
            raise ValueError(
                "Could not find a 'Close' column. Provide named columns, "
                f"{n_ordered} ordered columns (O, H, L, C"
                + (", Adj Close" if has_adj else "") + ", V"
                + (", Dividends" if has_div else "") + "), or a single close column."
            )
    if has_adj and adj is None:
        raise ValueError("'Adj Close' is ticked but the file has no such column "
                         "(name it Adj Close or Adj Price), or untick it.")
    if has_div and div is None:
        raise ValueError("'Dividends' is ticked but the file has no such column "
                         "(name it Dividends), or untick it.")

    op, hi, lo, vol = pick("open"), pick("high"), pick("low"), pick("volume")
    out = pd.DataFrame({
        "Open": op if op is not None else close,
        "High": hi if hi is not None else close,
        "Low": lo if lo is not None else close,
        "Close": close,
        "Volume": vol if vol is not None else 0.0,
    })
    if has_adj:
        out["Adj Close"] = adj
    if has_div:
        out["Dividends"] = div.fillna(0.0)
    return _checked(out.dropna(subset=["Close"]))


def _checked(out: pd.DataFrame) -> pd.DataFrame:
    """The parsed history, if the cache (and a later backup restore) accepts it."""
    import cache_store as cs
    cs.check_prices("The CSV", out)
    return out
