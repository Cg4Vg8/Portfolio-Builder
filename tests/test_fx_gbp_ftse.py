"""
FTSE 100 expansion, GBP / GBp handling, GBP exchange rates and SONIA.
Synthetic data, no network.
"""
import numpy as np
import pandas as pd
import pytest
from conftest import make_history

from data import cache_store as cs
from data import indices
from data import market_update as mu
from engine import allocation as alloc
from engine import frontier as fr
from engine import fx, rates

IDX = pd.bdate_range("2024-01-01", periods=300)


def _px(base, seed):
    rng = np.random.default_rng(seed)
    return pd.Series(base * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(IDX)))), index=IDX)


def test_universe_lists_are_consistent():
    top = indices.FTSE100
    assert len(top) == 100 == len(set(top)) and all(t.endswith(".L") for t in top)
    others = set(indices.SP100) | set(indices.DAX40) | set(indices.FTSEMIB40)
    assert not set(top) & others                                   # no duplicates
    core, every = indices.core_tickers(), indices.catalog_tickers()
    assert len(every) == len(set(every)) and set(core) <= set(every) and set(top) <= set(every)
    assert core == ["EURUSD=X", "GBPUSD=X", "GBPEUR=X", "GBPCHF=X", "GBPJPY=X",
                    "ESTR", "^IRX", "SONIA", "ACWI", "OEF", "EXS1.DE", "MIBA.MI", "CUKX.L"]
    assert "^FTSE" not in every                                    # no benchmark index
    assert not {"EURGBP=X", "USDEUR=X"} & set(core)                # inverses: derived, not stored
    assert not set(top) & set(core)                                # stocks: on demand only
    assert indices.membership("AZN.L") == "FTSE 100" and indices.membership("X") == ""
    assert list(indices.INDICES) == ["S&P 100", "DAX 40", "FTSE MIB", "FTSE 100"]
    assert cs._exchange("^FTSE")[0] == "L"          # added by hand: London calendar


def test_gbp_pence_are_divided_by_100_once():
    assert fx.major_currency("GBp") == ("GBP", 0.01) and fx.major_currency("GBX") == ("GBP", 0.01)
    p = pd.DataFrame({"VOD.L": [7000.0, 7070.0]}, index=IDX[:2])     # pence
    usd = pd.Series([1.25, 1.25], index=IDX[:2])
    load = {"GBPUSD=X": usd}.get
    conv, _ = fx.convert_prices(p, {"VOD.L": "GBp"}, "USD", load)
    assert conv["VOD.L"].tolist() == pytest.approx([87.5, 88.375])   # 70 GBP x 1.25
    same, _ = fx.convert_prices(p, {"VOD.L": "GBp"}, "GBP", load)
    assert same["VOD.L"].tolist() == pytest.approx([70.0, 70.7])
    # returns do not depend on the unit
    r = conv["VOD.L"].pct_change().iloc[-1]
    assert r == pytest.approx(p["VOD.L"].pct_change().iloc[-1])
    # shares bought with 1,000 GBP at 70 GBP (7000 GBp): 14, not 0.14 or 1400
    ep = alloc.end_prices(p, IDX[1], {"VOD.L": "GBp"}, "GBP", load)
    assert float(ep.table["Price"].iloc[0]) == pytest.approx(70.7)


def test_gbp_rates_direct_inverse_and_cross():
    gbpusd = pd.Series(1.25, index=IDX)
    gbpeur = pd.Series(1.17, index=IDX)
    eurusd = pd.Series(1.08, index=IDX)
    load = {"GBPUSD=X": gbpusd, "GBPEUR=X": gbpeur, "EURUSD=X": eurusd}.get
    s, how = fx.resolve_rate("GBP", "EUR", load)
    assert how == "GBPEUR=X" and s.iloc[0] == pytest.approx(1.17)
    s, how = fx.resolve_rate("EUR", "GBP", load)                      # inverse of GBPEUR
    assert how == "1/GBPEUR=X" and s.iloc[0] == pytest.approx(1 / 1.17)
    load2 = {"GBPUSD=X": gbpusd, "USDCHF=X": pd.Series(0.9, index=IDX)}.get
    s, how = fx.resolve_rate("GBP", "CHF", load2)                     # through USD
    assert "×" in how and s.iloc[0] == pytest.approx(1.25 * 0.9)
    assert fx.resolve_rate("GBP", "JPY", {}.get)[0] is None          # no silent fallback


def test_sonia_convention_and_default_for_gbp(yahoo, monkeypatch):
    assert rates.to_effective(5.0, "overnight_act365") == pytest.approx((1 + 0.05 / 365) ** 365 - 1)
    assert rates.RATE_SERIES["SONIA"].currency == "GBP"
    idx = pd.bdate_range("2020-01-01", cs.expected_last_session("SONIA"))
    q = pd.Series(4.0, index=idx)
    monkeypatch.setattr(rates, "boe_download", lambda *a, **k: q.copy())
    df, src = cs.get_data("SONIA", extras=True)
    assert src == "downloaded" and df["Close"].iloc[-1] == 4.0 and not yahoo.calls
    assert cs.asset_info("SONIA")["type"] == "Risk-free"
    ch = fr.rf_choices("GBP", idx[-1])
    assert ch[0]["key"] == "SONIA" and ch[0]["default"]
    r, txt = fr.risk_free_of("SONIA", "GBP", idx[-1], 0.0)
    assert r.effective == pytest.approx((1 + 0.04 / 365) ** 365 - 1) and "SONIA" in txt
    # causal: only values on or before the end date
    assert fr.risk_free_of("SONIA", "GBP", idx[0] - pd.Timedelta(days=5), 0.0)[0] is None


def test_unit_jump_is_reported_not_used():
    p = pd.DataFrame({"A.L": _px(5000, 1), "B": _px(50, 2)})
    p.iloc[100, 0] /= 100                                            # one day quoted in GBP
    with pytest.raises(fr.DataError) as e:
        fr.prepare_returns(p, {"A.L": "GBp", "B": "GBP"}, "GBP", {}.get)
    assert "unit error" in e.value.problems["A.L"]


def test_multi_currency_optimization_gbp_base():
    p = pd.DataFrame({"AZN.L": _px(11000, 3), "AAPL": _px(180, 4), "SAP.DE": _px(200, 5)})
    rates_ = {"GBPUSD=X": pd.Series(1.25, index=IDX), "GBPEUR=X": pd.Series(1.17, index=IDX)}
    panel = fr.prepare_returns(p, {"AZN.L": "GBp", "AAPL": "USD", "SAP.DE": "EUR"}, "GBP",
                               rates_.get)
    assert panel.prices["AZN.L"].iloc[0] == pytest.approx(p["AZN.L"].iloc[0] / 100)
    assert panel.prices["AAPL"].iloc[0] == pytest.approx(p["AAPL"].iloc[0] / 1.25)
    mu_, S = fr.estimate(panel.R)
    front = fr.compute_frontier(mu_, S, rf=0.04)
    w = front.tangency.weights
    assert w.sum() == pytest.approx(1) and (w >= -1e-12).all()


def test_daily_update_includes_the_new_instruments(yahoo):
    lst = mu.tickers_to_update()
    assert not set(indices.FTSE100) & set(lst)               # catalog only: not updated
    assert {"SONIA", "GBPUSD=X", "GBPJPY=X"} <= set(lst) and "^FTSE" not in lst
    cs.get_data("AZN.L") if "AZN.L" in yahoo.data else None
    # at 16:00 Rome (15:00 London) today's LSE session is not closed: not expected
    now = pd.Timestamp("2026-12-03 15:00", tz="Europe/London")
    assert cs.expected_last_session("AZN.L", now) == pd.Timestamp("2026-12-02")
    assert cs.expected_last_session("^FTSE", now) == pd.Timestamp("2026-12-02")


def test_catalog_period_and_extension(yahoo):
    from data import catalog
    cat = catalog.load()
    assert len(cat) == len(indices.catalog_tickers()) and cat["Ticker"].is_unique
    assert set(catalog.filter_frame(cat, "", Index=["DAX 40"])["Ticker"]) == set(indices.DAX40)
    assert "AZN.L" in set(catalog.filter_frame(cat, "astrazeneca")["Ticker"])
    st = catalog.with_status()
    assert st.set_index("Ticker").loc["AAPL", "Cache"] == "Not downloaded"
    s10 = cs.history_start("10 years")
    df, _ = cs.get_data("AAPL", start=s10)                         # 10 years by default
    assert df.index.min() >= s10 and catalog.with_status().set_index("Ticker").loc["AAPL", "Cache"] == "In my cache"
    df2, src = cs.get_data("AAPL", start=cs.history_start("5 years"))
    assert src == "cache" and df2.index.min() == df.index.min()   # never truncated
    df3, src = cs.get_data("AAPL", start=cs.history_start("20 years"))
    assert src == "extended" and df3.index.min() < df.index.min()  # extended
    assert pd.read_parquet(cs._paths("AAPL")[0]).equals(df3)       # lossless ZSTD round trip
    import pyarrow.parquet as pq
    assert pq.ParquetFile(cs._paths("AAPL")[0]).metadata.row_group(0).column(0).compression == "ZSTD"
    cs.set_auto_update("AAPL", False)
    assert "AAPL" not in mu.tickers_to_update()


def test_ftse_index_is_no_longer_core_but_can_be_added_by_hand(yahoo):
    assert not cs.is_core("^FTSE") and "^FTSE" not in cs.seed_tickers()
    assert "^FTSE" not in mu.tickers_to_update(personal=False)     # workflow: not updated
    yahoo.data["^FTSE"] = make_history("1984-01-03", cs.expected_last_session("^FTSE"),
                                       base=1000.0)
    df, _ = cs.get_data("^FTSE")                                  # Add custom ticker
    assert df is not None and not df.empty and "^FTSE" in cs.cached_tickers()
    assert "^FTSE" in mu.tickers_to_update()                      # now a personal series
    cs.save_imported("^FTSE", df)                                 # not protected as core


def test_earlier_group_names_still_select_the_same_components():
    from data import catalog
    cat = catalog.load()
    for old, new in (("FTSE 100 (top 50)", "FTSE 100"), ("FTSE MIB 40", "FTSE MIB")):
        assert indices.group_name(old) == new
        assert set(catalog.filter_frame(cat, "", Index=[old])["Ticker"]) ==             set(catalog.filter_frame(cat, "", Index=[new])["Ticker"]) == set(indices.INDICES[new])
    assert not cat["Index"].str.contains("top 50|MIB 40").any()
    assert "^FTSE" not in set(cat["Ticker"])
    uk = cat[cat["Ticker"].str.endswith(".L")]
    assert len(uk[uk["Type"] == "Stock"]) == 100                    # full UK index
    assert set(uk.loc[uk["Type"] != "Stock", "Ticker"]) == {"CUKX.L"}   # its benchmark ETF
