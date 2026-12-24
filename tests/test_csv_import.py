"""Tests for csv_import: CSV histories with optional Adj Close / Dividends."""
import io

import pytest

from data.csv_import import detect_csv_extras, import_history_csv

NAMED = """Date,Open,High,Low,Close,Adj Close,Volume,Dividends
2024-01-02,10,11,9,10.5,10.1,100,0
2024-01-03,10.5,11,10,10.8,10.4,120,0.2
2024-01-04,10.8,11.2,10.6,11,10.6,90,0
"""


def f(text):
    return io.BytesIO(text.encode())


def test_detect_extras_from_header():
    assert detect_csv_extras(NAMED.encode()) == (True, True)
    assert detect_csv_extras(b"Date,Close\n2024-01-02,1\n") == (False, False)
    assert detect_csv_extras(b"date,price,adj_price\n2024-01-02,1,1\n") == (True, False)


def test_named_with_both_extras():
    df = import_history_csv(f(NAMED), has_adj=True, has_div=True)
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume", "Adj Close", "Dividends"]
    assert df.loc["2024-01-03", "Adj Close"] == 10.4 and df["Dividends"].sum() == 0.2


@pytest.mark.parametrize("has_adj, has_div, expected", [
    (False, False, set()),
    (True, False, {"Adj Close"}),
    (False, True, {"Dividends"}),
])
def test_unticked_extras_are_ignored(has_adj, has_div, expected):
    df = import_history_csv(f(NAMED), has_adj=has_adj, has_div=has_div)
    assert set(df.columns) - {"Open", "High", "Low", "Close", "Volume"} == expected


@pytest.mark.parametrize("has_adj, has_div", [(True, False), (False, True)])
def test_ticked_but_missing_column_is_an_error(has_adj, has_div):
    with pytest.raises(ValueError):
        import_history_csv(f("Date,Close\n2024-01-02,1\n2024-01-03,2\n"),
                           has_adj=has_adj, has_div=has_div)


def test_adj_price_name_accepted():
    df = import_history_csv(f("Date,Price,Adj Price\n2024-01-02,10,9.5\n"), has_adj=True)
    assert df.iloc[0]["Close"] == 10 and df.iloc[0]["Adj Close"] == 9.5


@pytest.mark.parametrize("has_adj, has_div, row, cols", [
    (False, False, "10,11,9,10.5,100", ["Open", "High", "Low", "Close", "Volume"]),
    (True, False, "10,11,9,10.5,10.1,100", ["Open", "High", "Low", "Close", "Adj Close", "Volume"]),
    (True, True, "10,11,9,10.5,10.1,100,0.3",
     ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends"]),
])
def test_unnamed_columns_in_yahoo_order(has_adj, has_div, row, cols):
    n = row.count(",") + 1
    header = "Date," + ",".join(f"c{i}" for i in range(n))
    df = import_history_csv(f(f"{header}\n2024-01-02,{row}\n"), has_adj=has_adj, has_div=has_div)
    assert list(df.columns) == cols and df.iloc[0]["Close"] == 10.5


def test_single_price_column():
    df = import_history_csv(f("Date,NAV\n2024-01-02,100\n2024-01-03,101\n"))
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert (df["Open"] == df["Close"]).all() and (df["Volume"] == 0).all()


def test_named_columns_any_order():
    text = ("Date,Dividends,Volume,Adj Close,Close,Open,Low,High\n"
            "2024-01-02,0,100,9.8,10,9.9,9.7,10.2\n")
    df = import_history_csv(f(text), has_adj=True, has_div=True)
    row = df.iloc[0]
    assert (row["Open"], row["High"], row["Low"], row["Close"], row["Adj Close"], row["Volume"]) \
        == (9.9, 10.2, 9.7, 10, 9.8, 100)


def test_mixed_header_without_close_is_an_error():
    """Documented in the README: a recognised name (Adj Close) but no Close."""
    with pytest.raises(ValueError, match="Close"):
        import_history_csv(f("Date,Close_EUR,Adj Close\n2024-01-02,10,9.8\n"), has_adj=True)


@pytest.mark.parametrize("name, expected", [
    ("vanguard500_with_adj_div.csv", "VANGUARD500-WITH-ADJ-DIV"),
    ("myfund.csv", "MYFUND"),
    ("ENI.MI history.csv", "ENI.MI-HISTORY"),
    ("fondo è bello (2024).csv", "FONDO-BELLO-2024"),
    ("___.csv", "IMPORTED"),
])
def test_ticker_from_filename(name, expected):
    from data import cache_store as cs
    from data.csv_import import ticker_from_filename
    got = ticker_from_filename(name)
    assert got == expected and cs.is_valid_ticker(got)


@pytest.mark.parametrize("content, valid, invalid", [
    (b"Ticker\nAAPL\nMSFT\n", ["AAPL", "MSFT"], []),
    (b"Ticker\nENI.MI, RACE.MI\nAAPL\n", ["ENI.MI", "RACE.MI", "AAPL"], []),   # used to crash
    (b"aapl;msft;aapl\n", ["AAPL", "MSFT"], []),
    (b'"Symbol"\n"G.MI"\nA/B\n', ["G.MI"], ["A/B"]),
    (b"\xef\xbb\xbfTicker\nKO\n", ["KO"], []),                                 # UTF-8 BOM
    (b"", [], []),                                                           # used to crash
    (b"\n\n", [], []),
])
def test_parse_ticker_list(content, valid, invalid):
    from data.csv_import import parse_ticker_list
    assert parse_ticker_list(content) == (valid, invalid)


def test_blank_volume_becomes_zero(tmp_path, monkeypatch):
    from data import cache_store as cs
    monkeypatch.setattr(cs, "CACHE_DIR", tmp_path)
    df = import_history_csv(f("Date,Close,Volume\n2024-01-02,10,\n2024-01-03,11,5\n"))
    cs.save_imported("BLANKVOL", df)
    assert cs.load_cache("BLANKVOL")[0]["Volume"].tolist() == [0.0, 5.0]
