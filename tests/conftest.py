"""
Shared fixtures: a fake Yahoo Finance and an empty, temporary cache.

Nothing here touches the network or the real cache/ folder.
"""
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data import cache_store as cs

# the app does not copy the shipped seed/ histories into the test caches
os.environ["OHLCV_NO_SEED"] = "1"


@pytest.fixture(autouse=True)
def private_space(tmp_path, monkeypatch):
    """Every test: private user data in a temporary folder, one fixed user space
    ("test"; the isolation tests change it)."""
    monkeypatch.setenv("OHLCV_USERS_DIR", str(tmp_path / "users"))
    monkeypatch.setenv("OHLCV_USER_SPACE", "test")
    return tmp_path / "users" / "test"


def make_history(start, end, base=50.0, dividends=None):
    """Synthetic daily history (business days) with Yahoo-like columns.

    `dividends` maps date -> amount. "Adj Close" is computed with Yahoo's own
    method, so bogus dividends give a negative Adj Close exactly as on Yahoo.
    """
    idx = pd.bdate_range(start, end)
    close = base * (1 + 0.3 * np.sin(np.linspace(0, 12, len(idx)))) + np.linspace(0, 20, len(idx))
    # reproducible noise (same seed -> same path prefix), different per base price
    rng = np.random.default_rng(int(base * 1000))
    close = close * np.exp(np.cumsum(rng.normal(0, 0.004, len(idx))))
    df = pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99,
                       "Close": close, "Volume": 1000.0, "Dividends": 0.0,
                       "Stock Splits": 0.0}, index=idx)
    for day, amount in (dividends or {}).items():
        df.loc[df.index[df.index >= pd.Timestamp(day)][0], "Dividends"] = amount
    df["Adj Close"] = cs.recompute_adj_close(df)
    return df


def italian_history(end, base=50.0):
    """Like UNI.MI on Yahoo: listed 1991, dividends in LIRE until 2001,
    in euro afterwards -> Adj Close negative before 2002."""
    lire = {f"{y}-06-15": 2240.0 for y in range(1991, 2002)}
    euro = {f"{y}-05-20": 1.1 for y in range(2002, 2027)}
    return make_history("1991-01-08", end, base=base, dividends={**lire, **euro})


class FakeYahoo:
    """Stands in for yfinance.download. Unknown tickers behave like Yahoo:
    an error is logged on the 'yfinance' logger and an empty frame returned."""

    def __init__(self):
        self.data = {}
        self.calls = []       # (ticker, "inc" if a start was given else "full")
        self.requests = []    # (ticker, start date requested or None = all history)

    def download(self, ticker, start=None, period=None, actions=False, **kw):
        self.calls.append((ticker, "inc" if start else "full"))
        self.requests.append((ticker, pd.Timestamp(start) if start else None))
        if ticker not in self.data:
            logging.getLogger("yfinance").error(
                f"['{ticker}']: possibly delisted; no timezone found")
            return pd.DataFrame()
        df = self.data[ticker].copy()
        if start:
            df = df[df.index >= pd.Timestamp(start)]
        if not actions:
            df = df.drop(columns=["Dividends", "Stock Splits"])
        df.columns = pd.MultiIndex.from_product([df.columns, [ticker]])
        return df


@pytest.fixture
def yahoo(tmp_path, monkeypatch):
    """Fake Yahoo + temporary cache dir, pre-loaded with a US and an Italian
    ticker whose history ends on the last completed session (as of now)."""
    fake = FakeYahoo()
    monkeypatch.setattr(cs, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(cs.yf, "download", fake.download)
    monkeypatch.setattr(cs, "fetch_info", lambda t: {"currency": "EUR" if "." in t else "USD"})
    from data import shares
    monkeypatch.setattr(shares, "fetch", lambda t: None)              # no network
    monkeypatch.setattr(shares, "fetch_fund", lambda t: None)
    # the ECB (EUR risk-free rate) is never contacted: a synthetic €STR in % p.a.
    from engine import rates
    estr_idx = pd.bdate_range("2019-10-01", cs.expected_last_session("AAPL"))
    estr = pd.Series(2.0 + 0.5 * np.sin(np.linspace(0, 6, len(estr_idx))), index=estr_idx)
    monkeypatch.setattr(rates, "ecb_download", lambda *a, **k: estr.copy())
    fake.estr = estr
    cs.LAST_ERRORS.clear()
    monkeypatch.setattr(cs, "YAHOO_MIN_INTERVAL", 0.0)     # no throttling in tests
    monkeypatch.setattr(cs, "YAHOO_SLOW_INTERVAL", 0.0)
    monkeypatch.setitem(cs._YAHOO, "info_off_until", 0.0)
    fake.data["AAPL"] = make_history("1990-01-02", cs.expected_last_session("AAPL"),
                                     base=30.0, dividends={"2020-02-07": 0.2})
    fake.data["UNI.MI"] = italian_history(cs.expected_last_session("UNI.MI"))
    fake.data["ENI.MI"] = italian_history(cs.expected_last_session("ENI.MI"), base=45.0)
    fake.data["ACWI"] = make_history("2008-03-28", cs.expected_last_session("ACWI"),
                                     base=40.0, dividends={"2021-06-10": 0.5})
    for proxy in ("OEF", "EXS1.DE", "CUKX.L"):            # benchmark ETFs
        fake.data[proxy] = fake.data["ACWI"].copy()
    fake.data["^IRX"] = make_history("2000-01-03", cs.expected_last_session("^IRX"), base=4.0)
    fake.data["MSFT"] = make_history("1990-01-02", cs.expected_last_session("MSFT"),
                                     base=20.0, dividends={"2022-05-18": 0.6})
    fake.data["^892400-USD-STRD"] = make_history("1988-01-01",
                                                 cs.expected_last_session("^892400-USD-STRD"),
                                                 base=300.0)
    for pair, base in (("USDEUR=X", 0.9), ("EURUSD=X", 1.1)):
        fx_hist = make_history("2003-12-01", cs.expected_last_session(pair), base=base * 10)
        fx_hist[["Open", "High", "Low", "Close", "Adj Close"]] /= 10
        fake.data[pair] = fx_hist
    return fake


def app_sources() -> list:
    """Every source file of the app: the entry point, the modules next to it and the folders."""
    root = Path(__file__).resolve().parents[1]
    files = [f for folder in (".", "app", "engine", "data") for f in sorted((root / folder).glob("*.py"))
             if f.name != "__init__.py"]
    assert len(files) >= 40                                  # none left out by a move
    return files


def open_tab(at, name: str):
    """Open the main tab whose label contains `name` and rerun: only the open
    tab is executed, so a test first opens the tab it checks."""
    name = {"download": "catalog"}.get(name.lower(), name)       # the Download tab is now Catalog
    label = next(t.label for t in at.tabs if name.lower() in t.label.lower())
    at.session_state["main_tab"] = label
    at.run()
    assert not at.exception, at.exception
    return at
