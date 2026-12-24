"""
UI tests of the Markowitz optimization tab, headless (streamlit.testing)
against the fake Yahoo of conftest.py: no network. Synthetic data.
"""
import datetime as dt
import json
import re
from pathlib import Path

import pandas as pd
import pytest
from conftest import open_tab
from streamlit.testing.v1 import AppTest

from data import cache_store as cs
from data import saved_portfolios
from engine import frontier as fr

APP = str(Path(__file__).resolve().parents[1] / "ohlcv_app.py")


@pytest.fixture
def app(yahoo, tmp_path, monkeypatch):
    cs.get_data("ESTR")                       # €STR and ^IRX in the cache, as shipped in seed/
    cs.get_data("^IRX")
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception
    return open_tab(at, "Markowitz")


def load(at, tickers):
    """Load tickers in the Download tab, then come back to the Markowitz tab."""
    open_tab(at, "Download")
    at.text_area(key="multi_text").set_value(tickers)
    at.button(key="btn_single").click().run()
    assert not at.exception
    return open_tab(at, "Markowitz")


def choose(at, titles):
    """Select titles in the Investment Universe table (as ticking them)."""
    at.session_state["mk_assets"] = list(titles)
    at.run()
    assert not at.exception, at.exception
    return at


def ready(at, titles=("AAPL", "MSFT", "ENI.MI"), fx=True):
    load(at, ", ".join(titles) + (", USDEUR=X" if fx else ""))
    choose(at, titles)
    assert not at.exception
    return at


def calculate(at):
    at.button(key="btn_frontier").click().run()
    assert not at.exception, at.exception
    return at


def metric(at, label):
    return next(m.value for m in at.metric if m.label == label)


def table(at, column):
    return next(d.value for d in at.dataframe if column in d.value.columns)


def frontier_chart_data(at) -> dict:
    """The frontier chart: its spec and its datasets decoded from Arrow."""
    import pyarrow as pa
    c = next(c for c in at.get("vega_lite_chart")
             if "Estimated annual volatility" in c.proto.spec)
    frames = [pa.ipc.open_stream(bytes(d.data.data)).read_pandas() for d in c.proto.datasets]
    return {"spec": json.loads(c.proto.spec), "frames": frames}


def charts_sent(at) -> list:
    """What the browser receives of every chart: (drawing, {table: its bytes})."""
    return [(c.proto.spec, {d.name: bytes(d.data.data) for d in c.proto.datasets})
            for c in at.get("vega_lite_chart")]


def chart_markers(at) -> list:
    """Labels of the GMV / selected markers drawn in the frontier chart."""
    data = frontier_chart_data(at)
    out = []
    for f in data["frames"]:
        if "Label" in f.columns:
            out = list(f["Label"])
    return out


def typed(at, key, pct):
    """Type an exact target (in %) into one of the two number inputs."""
    at.number_input(key=key).set_value(pct).run()
    assert not at.exception, at.exception
    return at


def selected(at):
    """The selected portfolio as the page computes it."""
    from app import tab_markowitz as ot
    f = at.session_state["mk_frontier"]["frontier"]
    return ot._point(f, ot._space(f), at.session_state["mk_sel"]["x"])


def check_point(at, p):
    """Metrics, weights table and chart all show the point p (full-precision weights)."""
    rf = at.session_state["mk_frontier"]["frontier"].rf
    assert metric(at, "Estimated annual return") == f"{p.ret:.2%}"
    assert metric(at, "Estimated annual volatility") == f"{p.vol:.2%}"
    sr = p.sharpe(rf)
    assert metric(at, "Sharpe ratio") == (f"{sr:.2f}" if sr == sr else "—")
    t = table(at, "Weight")                     # weights shown in percentage points
    t = t[t["Asset"] != "Cash left over (whole shares)"]
    w = [v for v in p.weights.to_numpy() if v > 1e-12]                 # zero weights dropped
    cash = getattr(p, "cash", 0.0)
    if cash:
        w.append(cash)                                  # the risk-free part (CML)
    assert sorted(t["Weight"].iloc[:-1] / 100) == pytest.approx(sorted(w))  # same numbers
    assert list(t["Weight"].iloc[:-1]) == sorted(t["Weight"].iloc[:-1], reverse=True)
    assert t["Asset"].iloc[-1] == "Total" and t["Weight"].iloc[-1] == pytest.approx(100.0)


# --- before the calculation -------------------------------------------------------------------
def test_before_calculation_only_inputs_assumptions_and_button(app):
    ready(app)
    assert app.selectbox(key="mk_base").value == "EUR"
    assert app.date_input(key="mk_end").value == dt.date.today()
    from app import tab_markowitz as ot
    assert "USDEUR=X" not in ot.cached_titles()                       # not a title
    cap = " ".join(c.value for c in app.caption)
    assert "Long-only, fully invested" in cap and "converted to EUR" in cap
    assert app.selectbox(key="mk_rf_sel").value == "ESTR"          # default: EUR rate
    assert "€STR, latest value up to the end date" in cap
    assert app.button(key="btn_frontier")
    with pytest.raises(KeyError):
        app.number_input(key="mk_ret_num")
    assert not any(m.label == "Estimated annual return" for m in app.metric)
    assert not any(e.label == "Data and method" for e in app.expander)

def test_risk_free_selection_follows_the_currency_and_never_falls_back(app, yahoo):
    ready(app)
    sb = app.selectbox(key="mk_rf_sel")
    assert "€STR" in sb.options[0] and "| EUR |" in sb.options[0] and "Default" in sb.options[0]
    assert sb.options[-1] == "Custom Risk-Free Rate"
    yahoo.calls.clear()
    app.selectbox(key="mk_base").set_value("USD").run()          # default follows: ^IRX
    assert app.selectbox(key="mk_rf_sel").value == "^IRX"
    app.selectbox(key="mk_base").set_value("GBP").run()          # no GBP series
    assert app.selectbox(key="mk_rf_sel").value is None
    assert any("No GBP risk-free series" in w.value for w in app.warning)
    assert app.button(key="btn_frontier").disabled                # no silent fallback
    app.selectbox(key="mk_rf_sel").set_value("ESTR").run()        # another currency: flagged
    assert any("mix currencies" in w.value for w in app.warning)
    assert not yahoo.calls                                        # no HTTP on selection
    app.selectbox(key="mk_base").set_value("EUR").run()           # back: default again
    assert app.selectbox(key="mk_rf_sel").value == "ESTR"


# --- after the calculation --------------------------------------------------------------------
def test_calculation_selects_the_optimal_max_sharpe_portfolio(app):
    calculate(ready(app))
    res = app.session_state["mk_frontier"]
    f = res["frontier"]
    assert len(f.ok_points) > 1 and not f.failed
    ti = f.tangency_index
    assert ti not in (None, 0) and f.ok_points[ti] is f.tangency
    p = selected(app)
    assert p.alpha == 1.0 and (p.weights == f.tangency.weights).all() and p.cash == 0
    assert app.number_input(key="mk_ret_num").value == pytest.approx(f.tangency.ret * 100,
                                                                      abs=1e-6)
    assert app.slider(key="mk_vol_bar").value == pytest.approx(round(f.tangency.vol * 100, 2))
    check_point(app, p)
    best = max(q.sharpe(f.rf) for q in f.ok_points)
    assert f.tangency.sharpe(f.rf) >= best - 1e-12
    assert chart_markers(app) == ["Risk-free rate", "Global minimum variance",
                                  "Max Sharpe (optimal) (selected)"]
    assert any("Optimal portfolio: the maximum Sharpe ratio" in c.value for c in app.caption)
    typed(app, "mk_vol_num", 0.0)                                         # only r_f
    p = selected(app)
    check_point(app, p)
    assert p.ret == pytest.approx(f.rf) and p.vol == 0 and p.cash == pytest.approx(1)
    assert chart_markers(app) == ["Risk-free rate (selected)", "Global minimum variance",
                                  "Max Sharpe (optimal)"]
    assert metric(app, "Sharpe ratio") == "—"
    app.button(key="btn_to_optimal").click().run()                        # back to max Sharpe
    assert selected(app).alpha == 1.0
    spec = json.dumps(frontier_chart_data(app)["spec"])
    assert "Estimated annual return" in spec and '"format": ".0%"' in spec
    assert "daily returns" not in " ".join(m.value for m in app.markdown)   # closed: not built
    app.session_state["mk_method_open"] = True                    # lazy expander: open it
    app.run()
    md = " ".join(m.value for m in app.markdown)
    assert f"T = {res['panel'].T:,} daily returns" in md
    assert any(e.label == "Data and method" for e in app.expander)


def test_typed_targets_are_exact_on_the_capital_market_line(app):
    calculate(ready(app))
    f = app.session_state["mk_frontier"]["frontier"]
    t, rf = f.tangency, f.rf
    sr = t.sharpe(rf)
    target = round((rf + 0.37 * (t.ret - rf)) * 100, 4)                  # a lending point
    typed(app, "mk_ret_num", target)
    p = selected(app)
    assert p.ret * 100 == pytest.approx(target, abs=1e-9)                # exactly the target
    assert 0 < p.alpha < 1 and p.ret == pytest.approx(rf + sr * p.vol, abs=1e-12)
    assert app.number_input(key="mk_vol_num").value == pytest.approx(p.vol * 100, abs=1e-6)
    assert app.slider(key="mk_ret_bar").value == pytest.approx(round(target, 2))
    check_point(app, p)
    rows = table(app, "Weight")["Asset"].tolist()
    assert "Risk-free asset (lent at r_f)" in rows
    assert any("lent at r_f" in c.value for c in app.caption)
    a_max = fr.cml_bounds(f)[0]
    assert a_max > 1
    vol = round(t.vol * (1 + a_max) / 2 * 100, 4)                        # a borrowing point
    typed(app, "mk_vol_num", vol)
    p = selected(app)
    assert p.vol * 100 == pytest.approx(vol, abs=1e-9) and p.alpha > 1
    assert app.number_input(key="mk_ret_num").value == pytest.approx(p.ret * 100, abs=1e-6)
    assert "Borrowing at r_f" in table(app, "Weight")["Asset"].tolist()
    assert (p.weights / p.alpha - t.weights).abs().max() < 1e-12        # same mix of titles
    assert metric(app, "Sharpe ratio") == f"{sr:.2f}"
    assert chart_markers(app) == ["Risk-free rate", "Global minimum variance",
                                  "Max Sharpe (optimal)", "Selected portfolio"]
    marks = next(m for m in frontier_chart_data(app)["frames"] if "Label" in m.columns)
    assert marks["Volatility"].iloc[-1] == p.vol and marks["Return"].iloc[-1] == p.ret
    bar = round((rf + 0.5 * (t.ret - rf)) * 100, 2)
    app.slider(key="mk_ret_bar").set_value(bar).run()                    # dragging the bar
    assert app.number_input(key="mk_ret_num").value == pytest.approx(bar, abs=1e-6)
    assert selected(app).ret == pytest.approx(bar / 100, abs=1e-12)


def test_typed_targets_on_the_frontier_without_a_risk_free_portfolio(app):
    ready(app)
    app.selectbox(key="mk_rf_sel").set_value("custom").run()
    app.number_input(key="mk_rf").set_value(99.0).run()                  # no title beats r_f
    calculate(app)
    f = app.session_state["mk_frontier"]["frontier"]
    assert f.tangency is None
    assert any("No optimal (max-Sharpe) portfolio" in w.value for w in app.warning)
    p = selected(app)
    assert p.ret == pytest.approx(f.gmv.ret)                              # starts at the GMV
    mid = round((f.gmv.ret + f.ok_points[-1].ret) / 2 * 100, 4)
    typed(app, "mk_ret_num", mid)
    p = selected(app)
    assert p.ret * 100 == pytest.approx(mid, abs=1e-7)                    # solved for it
    vol = round((f.gmv.vol + (f.ok_points[-1].vol - f.gmv.vol) / 3) * 100, 4)
    typed(app, "mk_vol_num", vol)
    p = selected(app)
    assert p.vol * 100 == pytest.approx(vol, abs=1e-6)
    check_point(app, p)


def test_zoom_changes_the_axes_only(app):
    calculate(ready(app))
    zx = next(s_ for s_ in app.slider if s_.key.startswith("mk_zoom_x_"))
    assert zx.value[0] == 0.0 and zx.min == 0.0                          # σ never below 0
    hi = zx.value[1]
    zx.set_value((1.0, round(hi / 2, 1))).run()
    assert not app.exception
    doms = json.dumps(frontier_chart_data(app)["spec"])
    assert f'"domain": [0.01, {round(hi / 2, 1) / 100}]' in doms               # zoomed x axis
    assert '"clip": true' in doms                                              # marks clipped
    assert "mk_frontier" in app.session_state


def test_changing_the_risk_free_rate_discards_the_result(app):
    calculate(ready(app))
    app.selectbox(key="mk_rf_sel").set_value("custom").run()     # custom 2% rate
    assert "mk_frontier" not in app.session_state or \
        app.session_state["mk_frontier"]["frontier"].rf is not None
    calculate(app)
    rf0 = app.session_state["mk_frontier"]["frontier"].rf
    app.number_input(key="mk_rf").set_value(1.0).run()
    assert "mk_frontier" not in app.session_state
    assert any("risk-free rate changed" in i.value for i in app.info)
    calculate(app)
    assert app.session_state["mk_frontier"]["frontier"].rf < rf0


def test_risk_free_rate_from_the_cached_series(app, yahoo):
    from engine import rates
    cs.get_data("ESTR")                                              # ESTR in the cache
    calculate(ready(app))
    f = app.session_state["mk_frontier"]["frontier"]
    q = yahoo.estr[yahoo.estr.index <= cs.expected_last_session("ESTR")]   # published T-1
    expect = rates.effective_to_arithmetic(rates.to_effective(q.iloc[-1], "overnight_act360"))
    assert f.rf == pytest.approx(expect)
    cap = " ".join(c.value for c in app.caption)
    assert "€STR, latest value up to the end date" in cap


def test_changing_titles_period_or_currency_discards_the_result(app):
    calculate(ready(app))
    choose(app, ["AAPL", "MSFT"])
    assert "mk_frontier" not in app.session_state
    with pytest.raises(KeyError):
        app.number_input(key="mk_ret_num")
    assert any("previous frontier was discarded" in i.value for i in app.info)
    calculate(app)
    assert app.session_state["mk_frontier"]["frontier"].mu.index.tolist() == ["AAPL", "MSFT"]
    app.selectbox(key="mk_base").set_value("USD").run()
    assert "mk_frontier" not in app.session_state
    calculate(app)
    app.date_input(key="mk_start").set_value(dt.date.today() - dt.timedelta(days=800)).run()
    assert "mk_frontier" not in app.session_state


def test_a_failed_calculation_shows_the_reason_next_to_the_inputs(app):
    ready(app, titles=("AAPL", "MSFT"), fx=False)              # no USD→EUR rate cached
    assert app.button(key="btn_frontier").disabled             # both excluded, reason shown
    elig = next(d.value for d in app.dataframe if "Status" in d.value.columns)
    assert set(elig["Status"]) == {"Excluded"}
    assert all("Missing FX conversion USD→EUR" in r and "USDEUR=X" in r for r in elig["Reason"])
    assert any("Eligible: **0**" in c.value for c in app.caption)
    app.selectbox(key="mk_base").set_value("USD").run()       # in USD: both eligible
    calculate(app)
    assert "mk_frontier" in app.session_state
    app.date_input(key="mk_start").set_value(dt.date.today()).run()
    assert any("start date must be before the end date" in e.value for e in app.error)
    assert app.button(key="btn_frontier").disabled


@pytest.mark.parametrize("titles,remaining", [
    (("AAPL", "MSFT", "ENI.MI"), ["ENI.MI"]),
    (("AAPL", "MSFT"), []),
])
def test_remove_ineligible_assets_updates_selection(app, titles, remaining):
    ready(app, titles=titles, fx=False)
    app.button(key="btn_mk_remove_ineligible").click().run()
    assert not app.exception
    assert app.session_state["mk_assets"] == remaining
    assert app.session_state["mk_uni_sel"] == set(remaining)
    assert all(button.key != "btn_mk_remove_ineligible" for button in app.button)
    assert app.button(key="btn_frontier").disabled


def test_remove_ineligible_keeps_hidden_eligible_titles_and_user_data(app):
    from data import watchlists as wl
    from data import workspace as ws
    titles = ("AAPL", "MSFT", "ENI.MI", "UNI.MI")
    ready(app, titles=titles, fx=False)                 # USD titles: no USD→EUR rate
    wl.save("Mixed", list(titles))
    app.session_state["mk_missing"] = {"source": "watchlist 'Mixed'", "tickers": ["GONE"]}
    app.session_state["mk_uni_f_Currency"] = ["USD"]    # hides both eligible titles
    app.run()
    assert not app.exception, app.exception
    button = app.button(key="btn_mk_remove_ineligible")
    assert button.label == "Remove ineligible assets from selection (2)"
    before = (cs.cached_tickers(), ws.assets(), app.session_state["mk_missing"])
    button.click().run()
    assert not app.exception
    assert sorted(app.session_state["mk_assets"]) == ["ENI.MI", "UNI.MI"]
    assert app.session_state["mk_uni_sel"] == {"ENI.MI", "UNI.MI"}
    assert any("Selected: **2** · Eligible: **2** · Excluded: **0**" in c.value
               for c in app.caption)
    assert all(b.key != "btn_mk_remove_ineligible" for b in app.button)
    assert wl.load("Mixed")["tickers"] == list(titles)   # only the selection changed
    assert (cs.cached_tickers(), ws.assets(), app.session_state["mk_missing"]) == before
    app.session_state["mk_missing"] = None
    app.session_state["mk_uni_f_Currency"] = []
    app.run()
    calculate(app)
    assert app.session_state["mk_frontier"]["panel"].titles == ["ENI.MI", "UNI.MI"]


def test_every_table_is_autofitted(app):
    calculate(ready(app))
    for d in app.dataframe:
        cfg = json.loads(d.proto.columns or "{}")
        for c in map(str, d.value.columns):
            key = next((k for k in cfg if k == c or k.endswith(c)), None)
            assert key is not None and "width" in cfg[key], (c, list(cfg))


# --- saved analyses stay readable ---------------------------------------------------------------
def test_saved_analyses_load_titles_and_period(app, private_space):
    load(app, "AAPL, MSFT, USDEUR=X")
    open_tab(app, "Saved")
    folder = private_space / "portfolios"
    folder.mkdir(exist_ok=True)
    (folder / "old_run.json").write_text(json.dumps({
        "weights": {"AAPL": 0.6, "MSFT": 0.4}, "objective": "Max Sharpe ratio",
        "name": "old run", "saved_at": "2026-11-20 10:00:00",
        "settings": {"mk_assets": ["AAPL", "MSFT", "GONE"], "mk_start": "2023-01-02",
                     "mk_end": "2025-06-30", "mk_base": "USD", "mk_obj": "Max Sharpe ratio"}}))
    (folder / "try_1.json").write_text(json.dumps({                    # the oldest format
        "weights": {"ENI.MI": 0.2, "KO": 0.8}, "expected_return": 0.32, "volatility": 0.16,
        "sharpe": 1.7, "objective": "Max Sharpe ratio", "risk_free_rate": 0.04,
        "name": "try_1", "saved_at": "2026-11-29 21:43:33"}))
    app.run()
    labels = [e.label for e in app.expander]
    assert any("try_1" in lb for lb in labels) and any("old run" in lb for lb in labels)
    app.session_state["pf_open_try_1"] = app.session_state["pf_open_old_run"] = True
    app.run()                                                  # panels read when opened
    assert app.button(key="btn_load_try_1").disabled
    assert any("Original saved results" in m.value for m in app.markdown)
    app.button(key="btn_load_old_run").click().run()
    assert not app.exception
    assert app.session_state["mk_assets"] == ["AAPL", "MSFT"]
    assert app.date_input(key="mk_start").value == dt.date(2023, 1, 2)
    assert app.selectbox(key="mk_base").value == "USD"
    assert any("old run" in i.value for i in app.info)
    assert any("GONE" in w.value for w in app.warning)        # missing: listed, not dropped
    app.button(key="btn_mk_missing_skip").click().run()
    calculate(app)
    p = app.session_state["mk_frontier"]["panel"]
    assert p.R.index[0] >= fr.pd.Timestamp("2023-01-02") and p.base == "USD"


def test_almost_riskless_title_is_explained():
    import numpy as np
    mu = pd.Series([0.02, 0.08, 0.12], index=["CASH", "A", "B"])
    sigma = pd.DataFrame(np.diag([0.004 ** 2, 0.04, 0.09]), index=mu.index, columns=mu.index)
    assert [t for t, _, _ in fr.near_riskless(mu, sigma)] == ["CASH"]


def test_selected_table_amounts_shares_csv_and_save(app, private_space):
    import numpy as np
    calculate(ready(app))
    res = app.session_state["mk_frontier"]
    f = res["frontier"]
    t = table(app, "Weight")
    body = t.iloc[:-1]
    assert (body["Weight"] > 0).all() or (body["Asset"] == "Cash left over (whole shares)").any()
    held = f.tangency.weights[f.tangency.weights > 1e-12]
    assert len(body[body["Asset"] != "Cash left over (whole shares)"]) == len(held)
    assert app.number_input(key="mk_capital").value == 10_000.0
    amt, act = "Amount (EUR)", "Actual amount (EUR)"
    assert np.allclose(body[amt], body["Weight"] / 100 * 10_000)            # target amounts (% shown)
    shares = body["Shares"].dropna()
    assert (shares == np.floor(shares)).all()                                # whole shares
    px = body["Price (EUR)"].dropna()
    assert np.allclose(body.loc[px.index, act], shares * px)
    total = t.iloc[-1]
    assert total["Asset"] == "Total" and total[amt] == pytest.approx(10_000)
    assert total[act] == pytest.approx(10_000) and total["Actual weight"] == pytest.approx(100.0)
    dl = [d for d in app.get("download_button") if "Download this table" in str(d.proto)]
    assert dl                                                                # CSV button
    # fractional shares on a lending point: actual = target
    app.toggle(key="mk_whole").set_value(False).run()
    typed(app, "mk_vol_num", round(f.tangency.vol * 0.25 * 100, 4))     # a lending point
    t = table(app, "Weight").iloc[:-1]
    assert "Risk-free asset (lent at r_f)" in t["Asset"].tolist()
    assert np.allclose(t["Amount (EUR)"], t["Actual amount (EUR)"])
    # save, then the Saved tab lists it and can load its inputs
    app.text_input(key="mk_save_name").set_value("cml point").run()
    app.button(key="btn_save_portfolio").click().run()
    assert not app.exception
    saved = json.loads((private_space / "portfolios" / f"{saved_portfolios.find('cml point')}.json")
                       .read_text())
    p = selected(app)
    assert saved["kind"] == "frontier" and saved["cash_share"] == pytest.approx(p.cash)
    assert sum(saved["weights"].values()) == pytest.approx(1.0)
    assert sum(saved["combined_weights"].values()) == pytest.approx(1.0)
    assert saved["expected_return"] == pytest.approx(p.ret)
    assert saved["allocation"]["capital"] == 10_000.0 and saved["settings"]["mk_base"] == "EUR"
    assert all(v > 0 for v in saved["weights"].values())                   # no zero weights
    mk_table = table(app, "Actual amount (EUR)")
    open_tab(app, "Saved")
    assert any("cml point" in e.label for e in app.expander)
    app.session_state[f"pf_open_{saved_portfolios.find('cml point')}"] = True
    app.run()
    same = [d.value for d in app.dataframe if "Actual amount (EUR)" in d.value.columns]
    assert len(same) == 1                     # the Saved tab table (only the open tab runs)
    pd.testing.assert_frame_equal(mk_table.reset_index(drop=True),
                                  same[0].reset_index(drop=True), check_dtype=False)
    assert not [b for b in app.get("download_button") if "Report (JSON)" in str(b.proto)]
    assert any("Original saved results** — CML α = " in m.value for m in app.markdown)
    assert any("*Recalculate* opens the Markowitz tab" in c.value for c in app.caption)
    assert saved["alpha"] == pytest.approx(p.alpha)
    # load it back from a different state: other titles and another point
    open_tab(app, "Markowitz")
    choose(app, ["AAPL", "MSFT"])
    assert "mk_frontier" not in app.session_state
    open_tab(app, "Saved")
    app.button(key=f"btn_load_{saved_portfolios.find('cml point')}").click().run()
    assert not app.exception
    assert app.session_state["main_tab"] == ":material/show_chart: Markowitz"   # tab switched
    assert sorted(app.session_state["mk_assets"]) == sorted(saved["settings"]["mk_assets"])
    assert "mk_frontier" in app.session_state                             # recalculated
    assert selected(app).alpha == pytest.approx(saved["alpha"], abs=1e-12)  # same point
    assert metric(app, "Estimated annual return") == f"{saved['expected_return']:.2%}"
    assert any("saved point is selected again" in i.value for i in app.info)


def test_var_and_cvar_of_the_selected_portfolio(app):
    import numpy as np

    import risk as pf_
    from app import tab_markowitz as ot
    calculate(ready(app))
    res = app.session_state["mk_frontier"]
    p = selected(app)
    r = ot.portfolio_daily_returns(res["panel"].R, p, res["frontier"].rf)
    assert np.allclose(r, res["panel"].R.to_numpy() @ p.weights.to_numpy())   # max Sharpe
    v = pf_.var_report(r, 0.95, 1, "historical")
    assert metric(app, "VaR (95%, 1-day)") == f"{v.var:.2%}"
    assert metric(app, "CVaR (95%, 1-day)") == f"{v.cvar:.2%}"
    assert metric(app, "VaR amount (EUR)") == f"{v.var * 10_000:,.2f}"
    assert v.cvar >= v.var > 0
    typed(app, "mk_vol_num", round(p.vol * 50, 4))                       # half on the CML
    q = selected(app)
    assert q.alpha == pytest.approx(0.5, abs=1e-4)
    r2 = ot.portfolio_daily_returns(res["panel"].R, q, res["frontier"].rf)
    v2 = pf_.var_report(r2, 0.95, 1, "historical")
    assert metric(app, "VaR (95%, 1-day)") == f"{v2.var:.2%}" and v2.var < v.var
    app.selectbox(key="mk_var_conf").set_value("99%").run()
    app.number_input(key="mk_var_h").set_value(10).run()
    assert any(m.label == "VaR (99%, 10-day)" for m in app.metric)
    typed(app, "mk_vol_num", 0.0)                                            # only r_f
    assert any("no risk" in i.value for i in app.info)


def test_out_of_sample_var_reestimates_on_the_first_part(app):
    import numpy as np

    import risk as pf_
    from app import tab_markowitz as ot
    from engine import frontier as fr
    calculate(ready(app))
    assert any("In-sample" in c.value for c in app.caption)
    app.checkbox(key="mk_var_oos").check().run()
    res = app.session_state["mk_frontier"]
    p = selected(app)
    train, test = fr.split_panel(res["panel"])
    r, desc = ot.oos_returns(res, p, "ms", False)
    assert r.index.equals(test.index) and "never seen" in desc
    est = fr.estimate_panel(train, res["inputs"].get("mk_cov_frequency", "Automatic"),
                            res.get("covariance_method"))
    rf_cut = ot._rf_at_split(res["rf"], train.prices.index[-1], res["panel"].base)
    tf = fr.compute_frontier(est.mu, est.sigma, rf=rf_cut.rate, limits=res.get("limits"))
    assert np.allclose(r, test.to_numpy() @ tf.tangency.weights.reindex(test.columns).to_numpy()
                       + 0.0)
    v = pf_.var_report(r, 0.95, 1, "historical")
    assert metric(app, "Out-of-sample VaR (95%, 1-day)") == f"{v.var:.2%}"


def test_out_of_sample_uses_the_risk_free_rate_known_at_the_split(app, monkeypatch):
    """€STR at 1% up to the split; changing only the rates AFTER it (1% or 6% on
    the last day) leaves the estimation untouched: same max-Sharpe weights, same
    returns; cash earns the rate known at the start of each day."""
    import numpy as np
    import pandas as pd

    from app import tab_markowitz as ot
    from engine import frontier as fr
    calculate(ready(app))
    res = app.session_state["mk_frontier"]
    assert res["rf"].source == "ESTR"
    train, test = fr.split_panel(res["panel"])
    cut = train.prices.index[-1]
    days = pd.bdate_range("2019-01-01", test.index[-1])
    real = cs.load_column

    def with_estr(after_cut, last=None):
        q = pd.Series(np.where(days <= cut, 1.0, after_cut), index=days, dtype=float)
        if last is not None:
            q.iloc[-1] = last
        monkeypatch.setattr(cs, "load_column",
                            lambda t, c="Close", **k: q.copy() if t == "ESTR" else real(t, c, **k))
    with_estr(1.0)
    rf_a = ot._rf_at_split(res["rf"], cut, "EUR")
    r_a, desc = ot.oos_returns(res, app.session_state["mk_frontier"]["frontier"].tangency,
                               "ms", False)
    with_estr(1.0, last=6.0)                                     # 6% only on the last day
    rf_b = ot._rf_at_split(res["rf"], cut, "EUR")
    r_b, _ = ot.oos_returns(res, res["frontier"].tangency, "ms", False)
    assert rf_a.rate == pytest.approx(rf_b.rate) and rf_a.rate == pytest.approx(0.010050, abs=2e-4)
    assert np.allclose(r_a, r_b)                                 # same training weights
    assert f"{rf_a.rate:.2%}" in desc and "known at the split" in desc
    # half in cash: the cash leg earns the rate known at the START of each day
    q_cml, _ = fr.same_rule_weights(res["frontier"], "cml", alpha=0.5)
    with_estr(1.0)
    c_a, d_a = ot.oos_returns(res, q_cml, "other", True)
    with_estr(6.0)                                               # every rate after the split
    c_b, _ = ot.oos_returns(res, q_cml, "other", True)
    diff = (c_b - c_a).to_numpy()
    cash = float(q_cml.cash)
    assert diff[0] == pytest.approx(0.0, abs=1e-12)              # known at the split: 1%
    hist = fr.rf_history(res["rf"])
    starts = pd.DatetimeIndex([cut]).append(test.index[:-1])
    before = hist.loc[:cut].iloc[-1]
    expected = (hist.reindex(starts, method="ffill") - before).to_numpy() * cash / 252
    assert np.allclose(diff, expected)
    assert diff[1] == pytest.approx(0.0, abs=1e-12)
    assert diff[-1] != pytest.approx(0.0)
    assert "Limitation" in d_a and "share α" in d_a
    # no usable value at the split date: explained
    monkeypatch.setattr(cs, "load_column", lambda t, c="Close", **k: (
        pd.Series(2.0, index=days[days > cut]) if t == "ESTR" else real(t, c, **k)))
    with pytest.raises(ValueError, match="split date"):
        ot.oos_returns(res, res["frontier"].tangency, "ms", False)


def test_out_of_sample_keeps_a_custom_rate(app):
    from app import tab_markowitz as ot
    from engine import frontier as fr
    from engine import rates
    calculate(ready(app))
    res = dict(app.session_state["mk_frontier"])
    res["rf"] = rates.manual(0.03)
    train, test = fr.split_panel(res["panel"])
    assert ot._rf_at_split(res["rf"], train.prices.index[-1], "EUR") is res["rf"]
    assert (ot._rf_by_period(res["rf"], res["rf"], test.index, train.prices.index[-1])
            == res["rf"].rate).all()


def test_weight_limits_and_short_selling_in_the_tab(app, tmp_path):
    ready(app, titles=("AAPL", "MSFT", "ENI.MI", "UNI.MI"))
    assert app.toggle(key="mk_cons_on").value is False and app.toggle(key="mk_short").value is False
    app.toggle(key="mk_cons_on").set_value(True).run()
    app.number_input(key="mk_hi").set_value(40.0).run()
    calculate(app)
    f = app.session_state["mk_frontier"]["frontier"]
    for p in f.ok_points:
        assert p.weights.max() <= 0.40 + 1e-7 and p.weights.min() >= -1e-7
    assert any("weight limits" in c.value for c in app.caption)
    app.toggle(key="mk_short").set_value(True).run()
    assert "mk_frontier" not in app.session_state             # limits changed: discarded
    calculate(app)
    f = app.session_state["mk_frontier"]["frontier"]
    w = f.tangency.weights
    assert w.min() >= -0.20 - 1e-7 and w.abs().sum() <= 1.5 + 1e-7
    cap = " ".join(c.value for c in app.caption)
    if (w < -1e-9).any():
        assert "Exposure of the risky assets" in cap and "theoretical" in cap
    app.number_input(key="mk_hi").set_value(10.0).run()       # 4 x 10% < 100%: infeasible
    assert any("No portfolio meets these limits" in e.value for e in app.error)


def test_saved_limits_are_restored_and_kept_across_tabs(app, private_space):
    ready(app, titles=("AAPL", "MSFT", "ENI.MI", "UNI.MI"))
    app.toggle(key="mk_cons_on").set_value(True).run()
    app.session_state["mk_limits_per"] = {"AAPL": (None, 30.0)}
    app.number_input(key="mk_hi").set_value(45.0).run()
    open_tab(app, "README")                                    # per-title limits survive
    open_tab(app, "Markowitz")
    assert app.session_state["mk_limits_per"] == {"AAPL": (None, 30.0)}
    calculate(app)
    lim = app.session_state["mk_frontier"]["limits"]
    assert lim.hi[list(app.session_state["mk_frontier"]["frontier"].mu.index).index("AAPL")] == 0.30
    app.text_input(key="mk_save_name").set_value("capped").run()
    app.button(key="btn_save_portfolio").click().run()
    saved = json.loads((private_space / "portfolios" / f"{saved_portfolios.find('capped')}.json")
                       .read_text())
    assert saved["settings"]["mk_cons_on"] is True and saved["settings"]["mk_hi"] == 45.0
    app.toggle(key="mk_cons_on").set_value(False).run()
    app.session_state["mk_limits_per"] = {}
    app.session_state[f"pf_open_{saved_portfolios.find('capped')}"] = True
    open_tab(app, "Saved")
    app.button(key=f"btn_load_{saved_portfolios.find('capped')}").click().run()
    assert not app.exception
    assert app.toggle(key="mk_cons_on").value is True and app.number_input(key="mk_hi").value == 45.0
    assert app.session_state["mk_limits_per"] == {"AAPL": (None, 30.0)}
    assert app.session_state["mk_frontier"]["limits"] == lim                 # same constraints


@pytest.mark.parametrize(("method", "mapping"), [
    ("Index model (global)", {"AAPL": "ACWI", "ENI.MI": "ACWI"}),
    ("Index model (local)", {"AAPL": "OEF", "ENI.MI": "MIBA.MI"}),
])
def test_index_model_frontier_and_out_of_sample(app, yahoo, method, mapping):

    for benchmark, source in [("OEF", "ACWI"), ("MIBA.MI", "MSFT")]:
        yahoo.data[benchmark] = yahoo.data[source].copy()
    for benchmark in set(mapping.values()):
        cs.get_data(benchmark, extras=True)
    ready(app, tuple(mapping))
    app.selectbox(key="mk_cov_estimator").set_value(method)
    app.selectbox(key="mk_cov_frequency").set_value("Daily").run()
    calculate(app)
    assert not app.error
    result = app.session_state["mk_frontier"]
    assert result["frontier"].ok_points
    est = result["estimates"]
    assert est.method == method and est.index_map == mapping
    from engine import frontier as fr
    indices = sorted(set(mapping.values()))                # in the analysis currency
    prices = result["panel"].prices.join(fr.index_prices(result["panel"], indices))
    returns = prices.dropna().pct_change().dropna()
    expected = {asset: returns[asset].cov(returns[index]) / returns[index].var()
                for asset, index in mapping.items()}
    assert est.betas == pytest.approx(expected)

    app.checkbox(key="mk_var_oos").check().run()
    assert not app.exception and not app.error
    assert metric(app, "Out-of-sample VaR (95%, 1-day)").endswith("%")


def test_index_model_missing_benchmark_explained(app):
    ready(app, ("AAPL", "ENI.MI"))
    app.selectbox(key="mk_cov_estimator").set_value("Index model (global)").run()
    calculate(app)
    assert "mk_frontier" not in app.session_state
    assert any("Index history unavailable" in e.value and "cache" in e.value for e in app.error)
    assert any("ACWI" in m.value for m in app.markdown)


def test_a_new_result_shows_nothing_remembered_of_the_previous_one(app, monkeypatch):
    """The remembered charts and points were tied to id() of the result, an address
    Python gives again once the old result is gone: now and then a calculation
    showed the correlation map of the previous universe."""
    import pyarrow as pa

    from app import tab_markowitz as mk
    monkeypatch.setattr(mk, "id", lambda result: 1, raising=False)        # the address given again
    load(app, "AAPL, MSFT, ENI.MI, UNI.MI, USDEUR=X")
    app.session_state["mk_analytics_open"] = True
    for titles in (("AAPL", "MSFT", "ENI.MI"), ("AAPL", "MSFT", "UNI.MI")):
        calculate(choose(app, titles))
        heat = next(c.proto for c in app.get("vega_lite_chart") if '"rho"' in c.proto.spec)
        cells = pa.ipc.open_stream(bytes(heat.datasets[0].data.data)).read_pandas()
        assert set(cells["row"]) == set(cells["col"]) == set(titles)
        assert selected(app).alpha == 1.0                       # its own optimum
        check_point(app, selected(app))


def test_another_target_sends_the_same_drawings_with_new_tables(app):
    """Each chart is drawn once per result, the slow part. Another portfolio only
    replaces its tables, and they must be those of a page that remembers nothing."""
    calculate(ready(app))
    app.session_state["mk_analytics_open"] = True
    app.run()
    optimum = charts_sent(app)
    assert len(optimum) == 6                 # frontier, the 4 of the analytics, VaR
    for drawing, tables in optimum:          # a table without its data is an empty chart
        assert set(re.findall(r'"data": *{ *"name": *"([^"]+)"', drawing)) == set(tables)
    front = app.session_state["mk_frontier"]["frontier"]
    lent, most = front.tangency.vol / 2, app.number_input(key="mk_vol_num").max / 100
    for vol in (lent, (front.tangency.vol + most) / 2):                 # then with a debt
        typed(app, "mk_vol_num", round(vol * 100, 4))
        moved = charts_sent(app)
        assert [drawing for drawing, _ in moved] == [drawing for drawing, _ in optimum]
        same = [i for i, (a, b) in enumerate(zip(moved, optimum)) if a[1] == b[1]]
        assert len(same) == 1 and '"rho"' in moved[same[0]][0]          # the correlations
        for chart in ("frontier", "risk_split", "corr", "track", "drawdown", "var"):
            del app.session_state[f"_chart_spec_mk_{chart}"]
        app.run()
        assert charts_sent(app) == moved


def test_eligibility_reused_until_inputs_or_stored_data_change(yahoo, monkeypatch):
    from unittest.mock import Mock

    from app import tab_markowitz as tab

    # Keep the minute boundary out of this check, retaining the actual storage revisions.
    stamp = cs.storage_stamp
    monkeypatch.setattr(cs, "storage_stamp", lambda: stamp()[:2] + stamp()[3:])
    cs.get_data("AAPL", extras=True)
    build = Mock(wraps=fr._universe_status)
    monkeypatch.setattr(fr, "_universe_status", build)
    start, end = "2021-01-01", "2024-01-01"

    def status(base):
        return tab._universe_status(["AAPL"], start, end, base, True).iloc[0]["Status"]

    assert status("EUR") == status("EUR") == "Excluded"
    assert build.call_count == 1
    assert status("USD") == "Eligible"
    assert build.call_count == 2
    cs.get_data("USDEUR=X", extras=True)
    assert status("EUR") == "Eligible"
    assert build.call_count == 3


def test_portfolios_saved_with_a_title_column_show_the_asset_header():
    from app import tab_markowitz as ot
    t = ot.saved_table({"table": [{"Title": "OEF", "Weight": 1.0}]})
    assert list(t.columns) == ["Asset", "Weight"] and t["Asset"].tolist() == ["OEF"]
