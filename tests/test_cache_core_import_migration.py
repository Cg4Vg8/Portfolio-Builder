"""A private import named like a symbol that later became a core series (EXS1.DE):
renamed "<T>-CSV" with its references, never hidden or lost."""
import os

import pandas as pd
from conftest import make_history

from data import backup, saved_portfolios
from data import cache_store as cs
from data import watchlists as wl
from data import workspace as ws


def _legacy_acwi():
    """A user's CSV import "EXS1.DE" saved before EXS1.DE was a core series."""
    df = make_history("2020-01-01", "2024-12-31", base=77.0)
    cs.save_imported("LEGACY", df)
    for src, dst in zip(cs._private_paths("LEGACY"), cs._private_paths("EXS1.DE"), strict=True):
        os.replace(src, dst)
    cs._LAYER_MEMO.clear()
    ws.set_labels("EXS1.DE", {"name": "My EXS1.DE file"})
    wl.save("Mine", ["EXS1.DE", "AAPL"])
    saved_portfolios.save_allocation("Uses EXS1.DE", {"weights": {"EXS1.DE": 0.4, "AAPL": 0.6},
                                           "settings": {"mk_assets": ["EXS1.DE", "AAPL"]}})
    return df


def test_legacy_import_is_renamed_with_its_references():
    df = _legacy_acwi()
    assert cs.is_core("EXS1.DE") and "EXS1.DE" in cs.private_tickers()
    assert cs.migrate_core_imports() == {"EXS1.DE": "EXS1.DE-CSV"}
    assert cs.private_tickers() == ["EXS1.DE-CSV"]
    got = cs.load_cache("EXS1.DE-CSV")[0]
    pd.testing.assert_series_equal(got["Close"], df["Close"], check_names=False, check_freq=False)
    assert ws.labels("EXS1.DE-CSV") == {"name": "My EXS1.DE file"} and not ws.labels("EXS1.DE")
    assert wl.load("Mine")["tickers"] == ["EXS1.DE-CSV", "AAPL"]
    saved = saved_portfolios.load_allocation(saved_portfolios.find("Uses EXS1.DE"))
    assert saved["weights"] == {"EXS1.DE-CSV": 0.4, "AAPL": 0.6}
    assert saved["settings"]["mk_assets"] == ["EXS1.DE-CSV", "AAPL"]
    assert cs.migrate_core_imports() == {}                      # idempotent


def test_interrupted_migration_completes_on_rerun():
    _legacy_acwi()
    real = os.replace
    calls = []

    def crash(src, dst):
        calls.append(src)
        if str(src).endswith(".parquet"):
            raise OSError("crash before the data file moved")
        real(src, dst)
    import pytest
    with pytest.MonkeyPatch.context() as m:
        m.setattr(os, "replace", crash)
        with pytest.raises(OSError):
            cs.migrate_core_imports()
    assert cs.migrate_core_imports() == {"EXS1.DE": "EXS1.DE-CSV"}
    assert cs.private_tickers() == ["EXS1.DE-CSV"] and cs._private_paths("EXS1.DE-CSV")[1].exists()
    assert wl.load("Mine")["tickers"] == ["EXS1.DE-CSV", "AAPL"]


def test_backup_with_legacy_import_restores_it_under_the_alias(monkeypatch):
    df = _legacy_acwi()
    raw = backup.export_zip({})
    monkeypatch.setenv("OHLCV_USER_SPACE", "other")
    rep = backup.restore(*backup.parse(raw, "w.zip"))
    assert rep["imported"] == ["EXS1.DE-CSV"] and any("EXS1.DE-CSV" in r for r in rep["renamed"])
    assert cs.private_tickers() == ["EXS1.DE-CSV"]
    got = cs.load_cache("EXS1.DE-CSV")[0]
    pd.testing.assert_series_equal(got["Close"], df["Close"], check_names=False, check_freq=False)
    assert wl.load("Mine")["tickers"] == ["EXS1.DE-CSV", "AAPL"]
    saved = saved_portfolios.load_allocation(saved_portfolios.find("Uses EXS1.DE"))
    assert saved["weights"] == {"EXS1.DE-CSV": 0.4, "AAPL": 0.6}
