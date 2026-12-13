"""A private import named like a symbol that later became a core series (IUSQ.DE):
renamed "<T>-CSV" with its references, never hidden or lost."""
import os

import pandas as pd
from conftest import make_history

import analyses
import backup
import cache_store as cs
import watchlists as wl
import workspace as ws


def _legacy_acwi():
    """A user's CSV import "IUSQ.DE" saved before IUSQ.DE was a core series."""
    df = make_history("2020-01-01", "2024-12-31", base=77.0)
    cs.save_imported("LEGACY", df)
    for src, dst in zip(cs._private_paths("LEGACY"), cs._private_paths("IUSQ.DE"), strict=True):
        os.replace(src, dst)
    cs._LAYER_MEMO.clear()
    ws.set_labels("IUSQ.DE", {"name": "My IUSQ.DE file"})
    wl.save("Mine", ["IUSQ.DE", "AAPL"])
    analyses.save_allocation("Uses IUSQ.DE", {"weights": {"IUSQ.DE": 0.4, "AAPL": 0.6},
                                           "settings": {"mk_assets": ["IUSQ.DE", "AAPL"]}})
    return df


def test_legacy_import_is_renamed_with_its_references():
    df = _legacy_acwi()
    assert cs.is_core("IUSQ.DE") and "IUSQ.DE" in cs.private_tickers()
    assert cs.migrate_core_imports() == {"IUSQ.DE": "IUSQ.DE-CSV"}
    assert cs.private_tickers() == ["IUSQ.DE-CSV"]
    got = cs.load_cache("IUSQ.DE-CSV")[0]
    pd.testing.assert_series_equal(got["Close"], df["Close"], check_names=False, check_freq=False)
    assert ws.labels("IUSQ.DE-CSV") == {"name": "My IUSQ.DE file"} and not ws.labels("IUSQ.DE")
    assert wl.load("Mine")["tickers"] == ["IUSQ.DE-CSV", "AAPL"]
    saved = analyses.load_allocation(analyses.find("Uses IUSQ.DE"))
    assert saved["weights"] == {"IUSQ.DE-CSV": 0.4, "AAPL": 0.6}
    assert saved["settings"]["mk_assets"] == ["IUSQ.DE-CSV", "AAPL"]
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
    assert cs.migrate_core_imports() == {"IUSQ.DE": "IUSQ.DE-CSV"}
    assert cs.private_tickers() == ["IUSQ.DE-CSV"] and cs._private_paths("IUSQ.DE-CSV")[1].exists()
    assert wl.load("Mine")["tickers"] == ["IUSQ.DE-CSV", "AAPL"]


def test_backup_with_legacy_import_restores_it_under_the_alias(monkeypatch):
    df = _legacy_acwi()
    raw = backup.export_zip({})
    monkeypatch.setenv("OHLCV_USER_SPACE", "other")
    rep = backup.restore(*backup.parse(raw, "w.zip"))
    assert rep["imported"] == ["IUSQ.DE-CSV"] and any("IUSQ.DE-CSV" in r for r in rep["renamed"])
    assert cs.private_tickers() == ["IUSQ.DE-CSV"]
    got = cs.load_cache("IUSQ.DE-CSV")[0]
    pd.testing.assert_series_equal(got["Close"], df["Close"], check_names=False, check_freq=False)
    assert wl.load("Mine")["tickers"] == ["IUSQ.DE-CSV", "AAPL"]
    saved = analyses.load_allocation(analyses.find("Uses IUSQ.DE"))
    assert saved["weights"] == {"IUSQ.DE-CSV": 0.4, "AAPL": 0.6}
