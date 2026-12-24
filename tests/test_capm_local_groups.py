"""Local CAPM benchmark resolution (self-assignment, priorities, conflicts),
the index registry with stable ids and the legacy key migration, my own index
groups and memberships (workspace, filters, backup), and the Cache-tab export
(no silent Close fallback, Repair Adj Close, invalidation)."""
import io
import json
import zipfile

import pandas as pd
import pytest
from conftest import make_history
from test_tab_markowitz import app, calculate, ready  # noqa: F401  (fixture)

from data import cache_store as cs
from data import index_groups as ig
from data import indices
from data import workspace as ws
from engine import capm
from engine import capm_settings as cfg

NO_CUSTOM = {}


def resolve(tickers, overrides=None, groups=None, custom=NO_CUSTOM, local=None):
    groups_of = (lambda t: groups.get(t, [])) if groups is not None else indices.official_ids
    return capm.resolve_benchmarks(tickers, "Local", cfg.GLOBAL, local or cfg.LOCAL,
                                   overrides, groups_of=groups_of, custom=custom)


# --- resolver -----------------------------------------------------------------------------
def test_configured_benchmarks_are_their_own_benchmark():
    r = resolve(["MIBA.MI", "ENI.MI", "ACWI", "OEF", "AAPL"])
    assert r.ok
    assert r.mapping == {"MIBA.MI": "MIBA.MI", "ENI.MI": "MIBA.MI", "ACWI": "ACWI",
                         "OEF": "OEF", "AAPL": "OEF"}
    assert r.source == {"MIBA.MI": "self", "ENI.MI": "index", "ACWI": "self",
                        "OEF": "self", "AAPL": "index"}


def test_the_mib_benchmark_alone_needs_no_manual_input():
    """The reported bug: Local mode with MIBA.MI asked for 'Benchmark for MIBA.MI'."""
    assert capm.benchmark_map(["MIBA.MI"], "Local", cfg.GLOBAL, cfg.LOCAL,
                              groups_of=indices.official_ids, custom={}) == {"MIBA.MI": "MIBA.MI"}


def test_priority_override_then_self_then_index():
    r = resolve(["MIBA.MI", "ENI.MI"], overrides={"MIBA.MI": "EXS1.DE", "ENI.MI": " "})
    assert r.mapping["MIBA.MI"] == "EXS1.DE" and r.source["MIBA.MI"] == "override"
    assert r.source["ENI.MI"] == "index"                 # an empty override is ignored
    # a changed local benchmark is the configured one: the old one is no longer "self"
    r = resolve(["MIBA.MI"], local={**cfg.LOCAL, "FTSE MIB": "FTSEMIB.MI"})
    assert not r.mapping and "explicitly" in r.unresolved["MIBA.MI"]   # an ETF: no index
    r = resolve(["CSPX.L"], local={**cfg.LOCAL, "S&P 100": "CSPX.L"})
    assert r.mapping == {"CSPX.L": "CSPX.L"} and r.source["CSPX.L"] == "self"


def test_custom_benchmark_and_override_targets_are_self_assigned():
    r = resolve(["CUSTOMB", "X"], groups={"X": ["my_x"]}, custom={"my_x": "CUSTOMB"})
    assert r.mapping == {"CUSTOMB": "CUSTOMB", "X": "CUSTOMB"}
    r = resolve(["A", "M"], overrides={"A": "M"}, groups={})
    assert r.mapping == {"A": "M", "M": "M"} and r.source["M"] == "self"


def test_groups_with_one_benchmark_conflicts_and_missing_benchmarks():
    same = resolve(["X"], groups={"X": ["ftsemib", "my_it"]}, custom={"my_it": "MIBA.MI"})
    assert same.mapping == {"X": "MIBA.MI"} and same.groups["X"] == ["ftsemib", "my_it"]
    clash = resolve(["X"], groups={"X": ["ftsemib", "dax40"]})
    assert not clash.ok and clash.candidates["X"] == ["EXS1.DE", "MIBA.MI"]
    assert "choose one" in clash.unresolved["X"]
    chosen = resolve(["X"], overrides={"X": "EXS1.DE"}, groups={"X": ["ftsemib", "dax40"]})
    assert chosen.mapping == {"X": "EXS1.DE"}
    none = resolve(["X"], groups={"X": ["my_empty"]}, custom={"my_empty": ""})
    assert not none.ok and "has no benchmark" in none.unresolved["X"]
    lone = resolve(["CUSTOM"], groups={})
    assert "explicitly" in lone.unresolved["CUSTOM"] and not lone.candidates
    with pytest.raises(ValueError, match="explicitly"):
        capm.benchmark_map(["CUSTOM"], "Local", cfg.GLOBAL, cfg.LOCAL, groups_of=lambda t: [],
                           custom={})


def test_global_mode_maps_everything_to_the_global_benchmark():
    r = capm.resolve_benchmarks(["MIBA.MI", "X"], "Global", "ACWI", cfg.LOCAL, custom={})
    assert r.mapping == {"MIBA.MI": "ACWI", "X": "ACWI"} and r.ok


def test_self_benchmark_beta_is_one():
    idx = pd.bdate_range("2020-01-01", periods=400)
    p = pd.DataFrame({"M": 100 * (1.0003 ** pd.Series(range(400), index=idx))
                      * (1 + 0.01 * pd.Series(range(400), index=idx).map(lambda i: (-1) ** i))})
    r = capm.pair_estimate(p, "M", "M", "Weekly", .03, .06)
    assert r["beta"] == pytest.approx(1.0)


# --- registry and stable keys -------------------------------------------------------------
def test_registry_derives_every_public_table():
    assert list(indices.REGISTRY) == ["sp100", "dax40", "ftsemib", "ftse100"]
    assert indices.INDICES == {d.name: list(d.constituents) for d in indices.REGISTRY.values()}
    assert indices.LOCAL_BENCHMARKS == {"S&P 100": "OEF", "DAX 40": "EXS1.DE",
                                        "FTSE MIB": "MIBA.MI", "FTSE 100": "CUKX.L"}
    assert indices.LOCAL_BY_ID["ftsemib"] == "MIBA.MI"
    assert set(indices.BENCHMARK_MARKETS) == {"ACWI", *indices.LOCAL_BENCHMARKS.values()}
    assert len(indices.core_tickers()) == 13
    assert indices.id_of("FTSE MIB 40") == indices.id_of("FTSE MIB") == "ftsemib"
    assert indices.id_of("FTSE 100 (top 50)") == "ftse100" and indices.id_of("Nope") is None
    assert indices.official_ids("ENI.MI") == ["ftsemib"]


def test_capm_defaults_use_stable_ids():
    keys = [k for k in cfg.DEFAULTS if k.startswith("mk_capm_local_")]
    assert keys == [f"mk_capm_local_{g}" for g in indices.REGISTRY]
    assert not any(k.rsplit("_", 1)[1].isdigit() for k in keys)     # never a position


def test_legacy_positional_keys_are_migrated_everywhere():
    from data import backup, saved_portfolios
    old = {"mk_estimator": "CAPM", "mk_capm_mode": "Local", "mk_capm_local_2": "FTSEMIB.MI",
           "mk_capm_local_0": "CSPX.L"}
    s = dict(old)
    cfg.validate_settings(s, cs.is_valid_ticker)                      # saved / backup check
    assert s["mk_capm_local_ftsemib"] == "FTSEMIB.MI" and s["mk_capm_local_sp100"] == "CSPX.L"
    assert "mk_capm_local_2" not in s
    both = cfg.migrate_settings({"mk_capm_local_2": "OLD.MI", "mk_capm_local_ftsemib": "NEW.MI"})
    assert both == {"mk_capm_local_ftsemib": "NEW.MI"}                # the new key wins
    state = {backup.PENDING: dict(old)}                               # backup restore
    backup.apply_pending(state)
    assert state["mk_capm_local_ftsemib"] == "FTSEMIB.MI" and "mk_capm_local_2" not in state
    pf = {"name": "legacy", "kind": "frontier", "weights": {"ENI.MI": 1.0},
          "settings": {**old, "mk_assets": ["ENI.MI"]}}
    parsed = saved_portfolios.parse_import(json.dumps(pf).encode())[0]       # saved portfolio file
    assert parsed["settings"]["mk_capm_local_ftsemib"] == "FTSEMIB.MI"


# --- my index groups ----------------------------------------------------------------------
def test_my_groups_and_memberships_are_private_and_marked(monkeypatch):
    gid = ig.save_group("Italian banks", "FTSEMIB.MI")
    assert gid.startswith("my_") and ig.custom_groups()[gid]["benchmark"] == "FTSEMIB.MI"
    ig.set_members("ISP.MI", [gid, "ftsemib"])          # official one: implicit, not stored
    assert ws.load()["members"] == {"ISP.MI": [gid]}
    ig.set_members("BBVA.MC", [gid])
    assert ig.label("ISP.MI") == "FTSE MIB, Italian banks (mine)"
    assert ig.groups_of("BBVA.MC") == [(gid, "user")]
    with pytest.raises(ValueError, match="shipped index"):
        ig.save_group("FTSE MIB")
    with pytest.raises(ValueError, match="already"):
        ig.save_group("italian BANKS")
    with pytest.raises(ValueError, match="valid public"):
        ig.save_group("Bad", "../x")
    monkeypatch.setenv("OHLCV_USER_SPACE", "someone-else")
    assert ig.custom_groups() == {} and ig.label("ISP.MI") == "FTSE MIB"
    monkeypatch.setenv("OHLCV_USER_SPACE", "test")
    ig.delete_group(gid)
    assert ws.load()["members"] == {} and ig.label("ISP.MI") == "FTSE MIB"


def test_the_index_filter_reads_official_and_my_groups():
    from data import catalog
    gid = ig.save_group("Banks")
    ig.set_members("ISP.MI", [gid])
    ig.set_members("AAPL", ["ftsemib"])                 # a user-assigned shipped index
    s = pd.Series([ig.label(t) for t in ("ISP.MI", "AAPL", "ENI.MI", "SAP.DE")],
                  index=["ISP.MI", "AAPL", "ENI.MI", "SAP.DE"])
    assert s["AAPL"] == "S&P 100, FTSE MIB (mine)"
    assert list(s[catalog.in_groups(s, ["Banks"])].index) == ["ISP.MI"]
    assert list(s[catalog.in_groups(s, ["FTSE MIB"])].index) == ["ISP.MI", "AAPL", "ENI.MI"]
    assert "Banks" in catalog.group_options(s)
    cat = catalog.with_status()
    assert cat.set_index("Ticker").loc["ISP.MI", "Index"] == "FTSE MIB, Banks (mine)"


def test_custom_group_benchmark_drives_the_local_capm():
    gid = ig.save_group("Nordics", "XDN0.DE")
    ig.set_members("NOVO-B.CO", [gid])
    r = capm.resolve_benchmarks(["NOVO-B.CO", "XDN0.DE"], "Local", cfg.GLOBAL, cfg.LOCAL)
    assert r.mapping == {"NOVO-B.CO": "XDN0.DE", "XDN0.DE": "XDN0.DE"}
    ig.save_group("Nordics", "", gid=gid)               # no benchmark: a clear message
    r = capm.resolve_benchmarks(["NOVO-B.CO"], "Local", cfg.GLOBAL, cfg.LOCAL)
    assert "Nordics" in r.unresolved["NOVO-B.CO"] and "no benchmark" in r.unresolved["NOVO-B.CO"]


def test_groups_and_memberships_round_trip_through_the_backup(monkeypatch):
    from data import backup
    gid = ig.save_group("Banks", "FTSEMIB.MI")
    ig.set_members("ISP.MI", [gid])
    cfg_out = json.loads(backup.export_json())
    assert cfg_out["groups"] == {gid: {"name": "Banks", "benchmark": "FTSEMIB.MI"}}
    assert cfg_out["members"] == {"ISP.MI": [gid]}
    monkeypatch.setenv("OHLCV_USER_SPACE", "restored")
    backup.restore(backup._check_config(cfg_out), {})
    assert ig.custom_groups() == {gid: {"name": "Banks", "benchmark": "FTSEMIB.MI"}}
    assert ig.label("ISP.MI") == "FTSE MIB, Banks (mine)"
    for bad in ({"groups": {"x": {"name": "A"}}}, {"members": {"ISP.MI": ["nope"]}},
                {"groups": {"my_a": {"name": "A", "benchmark": "../b"}}}):
        with pytest.raises(ValueError):
            backup._check_config({**cfg_out, **bad})


def test_old_backups_without_groups_still_restore():
    from data import backup
    c = json.loads(backup.export_json())
    for k in ("groups", "members"):
        c.pop(k)
    backup.restore(backup._check_config(c), {})
    assert ig.custom_groups() == {}


# --- Local CAPM in the app (the MIBA.MI report) -------------------------------------------
def test_local_capm_with_the_mib_benchmark_as_an_asset(app, yahoo):  # noqa: F811
    yahoo.data["MIBA.MI"] = make_history("2010-01-04", cs.expected_last_session("MIBA.MI"),
                                         base=25.0, dividends={"2021-05-20": 0.3})
    ready(app, ("ENI.MI", "MIBA.MI"))
    app.selectbox(key="mk_estimator").set_value("CAPM").run()
    app.radio(key="mk_capm_mode").set_value("Local").run()
    assert not app.exception and not app.warning, [w.value for w in app.warning]
    mapping = next(d.value for d in app.dataframe if "Assignment" in d.value.columns)
    rows = mapping.set_index("Asset")
    assert rows.loc["MIBA.MI", "Benchmark"] == "MIBA.MI"
    assert rows.loc["MIBA.MI", "Assignment"].startswith("Itself")
    assert rows.loc["ENI.MI", "Benchmark"] == "MIBA.MI"
    app.session_state["mk_overrides_open"] = True
    app.run()
    picker = app.selectbox(key="mk_benchmark_asset")
    picker.set_value("ENI.MI").run()
    app.text_input(key="mk_capm_override_ENI.MI").set_value("ACWI").run()
    app.selectbox(key="mk_benchmark_asset").set_value("MIBA.MI").run()
    app.text_input(key="mk_capm_override_MIBA.MI").set_value("MIBA.MI").run()
    app.session_state["mk_overrides_open"] = False
    app.run()
    assert app.session_state["mk_capm_override_ENI.MI"] == "ACWI"
    assert app.session_state["mk_capm_override_MIBA.MI"] == "MIBA.MI"
    app.session_state["mk_overrides_open"] = True
    app.run()
    app.selectbox(key="mk_benchmark_asset").set_value("ENI.MI").run()
    assert app.text_input(key="mk_capm_override_ENI.MI").value == "ACWI"
    app.text_input(key="mk_capm_override_ENI.MI").set_value("").run()
    app.selectbox(key="mk_benchmark_asset").set_value("MIBA.MI").run()
    app.text_input(key="mk_capm_override_MIBA.MI").set_value("").run()
    assert app.text_input(key="mk_capm_override_MIBA.MI").value in ("", None)   # optional
    app.button(key="btn_mk_capm_fetch").click().run()
    assert not app.exception and not app.error, [e.value for e in app.error]
    res = calculate(app).session_state["mk_frontier"]
    assert res["capm_rows"]["MIBA.MI"]["benchmark"] == "MIBA.MI"
    assert res["capm_rows"]["MIBA.MI"]["beta"] == pytest.approx(1.0)
    assert app.session_state["mk_capm_mapping"] == {"ENI.MI": "MIBA.MI", "MIBA.MI": "MIBA.MI"}


# --- Cache export -------------------------------------------------------------------------
def _store(yahoo, *tickers, extras=True):
    for t in tickers:
        cs.get_data(t, extras=extras)


def test_adj_close_export_never_falls_back_to_close(yahoo):
    from app import tab_cache
    _store(yahoo, "AAPL")
    _store(yahoo, "MSFT", extras=False)                  # no Adj Close stored
    p = tab_cache.export_payload(["AAPL", "MSFT"], "adj", tab_cache.EXPORT_FORMATS[0],
                                 today="2026-12-07")
    assert p["included"] == ["AAPL"] and p["missing"] == ["MSFT"]
    one = pd.read_csv(io.BytesIO(p["data"]), index_col="Date")
    assert list(one.columns) == ["Adj Close"]            # one ticker left: its own file
    stored = cs.load_cache("AAPL")[0]
    assert one["Adj Close"].iloc[-1] == pytest.approx(stored["Adj Close"].iloc[-1])
    assert one["Adj Close"].iloc[0] != pytest.approx(stored["Close"].iloc[0])   # pre-dividend
    assert p["name"] == "AAPL_adj_close_20261207.csv"
    _store(yahoo, "ENI.MI")                              # two with Adj Close: wide CSV
    p = tab_cache.export_payload(["AAPL", "MSFT", "ENI.MI"], "adj",
                                 tab_cache.EXPORT_FORMATS[0], today="2026-12-07")
    wide = pd.read_csv(io.BytesIO(p["data"]), index_col="Date")
    assert list(wide.columns) == ["AAPL", "ENI.MI"] and p["missing"] == ["MSFT"]
    assert p["name"] == "adj_close_2_tickers_20261207.csv"
    none = tab_cache.export_payload(["MSFT"], "adj", tab_cache.EXPORT_FORMATS[0])
    assert none["data"] is None and none["missing"] == ["MSFT"]


def test_wide_csv_zip_and_full_exports(yahoo):
    from app import tab_cache
    _store(yahoo, "AAPL", "MSFT")
    wide = tab_cache.export_payload(["AAPL", "MSFT"], "close", tab_cache.EXPORT_FORMATS[0],
                                    today="2026-12-07")
    assert wide["name"] == "close_2_tickers_20261207.csv" and wide["mime"] == "text/csv"
    df = pd.read_csv(io.BytesIO(wide["data"]), index_col="Date")
    assert list(df.columns) == ["AAPL", "MSFT"] and df.index.is_monotonic_increasing
    z = tab_cache.export_payload(["AAPL", "MSFT"], "adj", tab_cache.EXPORT_FORMATS[1],
                                 today="2026-12-07")
    names = zipfile.ZipFile(io.BytesIO(z["data"])).namelist()
    assert z["name"] == "adj_close_2_tickers_20261207.zip"
    assert names == ["AAPL_adj_close.csv", "MSFT_adj_close.csv"]
    full = tab_cache.export_payload(["AAPL", "MSFT"], "full", tab_cache.EXPORT_FORMATS[0],
                                    today="2026-12-07")
    zf = zipfile.ZipFile(io.BytesIO(full["data"]))
    one = pd.read_csv(zf.open("AAPL_ohlcv_adj_div.csv"))
    assert {"Open", "High", "Low", "Close", "Volume", "Adj Close", "Dividends"} <= set(one)


def test_repair_plan_skips_imports_and_rates(yahoo):
    from app import tab_cache
    ov = pd.DataFrame([
        {"Ticker": "AAPL", "Category": "Personal", "Source": "Yahoo", "Type": "Stock",
         "Adj Close": True},
        {"Ticker": "MSFT", "Category": "Personal", "Source": "Yahoo", "Type": "Stock",
         "Adj Close": False},
        {"Ticker": "MINE", "Category": "Imported", "Source": "CSV import", "Type": "",
         "Adj Close": False},
        {"Ticker": "EURUSD=X", "Category": "Core", "Source": "Yahoo", "Type": "Currency",
         "Adj Close": False},
        {"Ticker": "ESTR", "Category": "Core", "Source": "ECB", "Type": "Risk-free",
         "Adj Close": False}])
    plan = tab_cache.repair_plan(list(ov["Ticker"]), ov)
    assert plan == {"fetch": ["MSFT"], "present": ["AAPL"], "imported": ["MINE"],
                    "not_applicable": ["EURUSD=X", "ESTR"]}


def test_export_is_invalidated_when_the_data_change(yahoo):
    from app import tab_cache
    _store(yahoo, "AAPL")
    before = tab_cache.data_version(["AAPL"])
    df, meta = cs.load_cache("AAPL")
    cs.save_cache("AAPL", df.iloc[:-2], meta)
    assert tab_cache.data_version(["AAPL"]) != before


def test_cache_tab_export_buttons_and_repair(yahoo):
    from conftest import open_tab
    from streamlit.testing.v1 import AppTest
    from test_app_ui import APP
    _store(yahoo, "AAPL")
    _store(yahoo, "MSFT", extras=False)
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    open_tab(at, "Cache")
    for kind in ("close", "adj", "full"):
        assert at.button(key=f"btn_cache_dl_{kind}").disabled       # nothing selected yet
    at.button(key="btn_cache_all").click().run()
    assert {"AAPL", "MSFT"} <= at.session_state["cache_sel"]
    at.button(key="btn_cache_dl_adj").click().run()
    assert not at.exception
    assert any("Left out" in w.value and "MSFT" in w.value for w in at.warning)
    assert at.session_state["_cache_export"][2]["included"] == ["AAPL"]
    repair = at.button(key="btn_cache_repair_adj")
    assert repair.label.startswith(":material/build: Fetch / repair Adj Close (1)")
    repair.click().run()
    assert not at.exception
    assert "_cache_export" not in at.session_state                  # data changed
    assert any("Adj Close fetched: MSFT" in m.value for m in at.success)
    assert "Adj Close" in cs.load_cache("MSFT")[0].columns
    at.button(key="btn_cache_dl_adj").click().run()
    assert not [w for w in at.warning if "Left out" in w.value]
    assert at.session_state["_cache_export"][2]["included"] == ["AAPL", "MSFT"]


def test_override_section_opens_by_itself_when_an_asset_has_no_benchmark(app, yahoo):  # noqa: F811
    """An asset with no index (so no local benchmark) opens *Override
    benchmarks* on that asset, without a Streamlit warning; once it is fixed,
    the user can close the section and it stays closed."""
    yahoo.data["ZZZ"] = make_history("2010-01-04", cs.expected_last_session("ZZZ"))
    ready(app, ("AAPL", "ZZZ"))
    app.selectbox(key="mk_estimator").set_value("CAPM").run()
    app.radio(key="mk_capm_mode").set_value("Local").run()
    assert not app.exception
    assert [w.value for w in app.warning] == [
        "ZZZ: not in any index group — assign a local benchmark explicitly."]
    assert app.session_state["mk_overrides_open"] is True
    assert app.selectbox(key="mk_benchmark_asset").value == "ZZZ"
    app.text_input(key="mk_capm_override_ZZZ").set_value("OEF").run()
    app.session_state["mk_overrides_open"] = False
    app.run()
    assert not app.exception and not app.warning, [w.value for w in app.warning]
    assert app.session_state["mk_overrides_open"] is False       # stays closed
    assert app.session_state["mk_capm_override_ZZZ"] == "OEF"
