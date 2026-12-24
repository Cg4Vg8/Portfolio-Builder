"""UI tests of the Black-Litterman tab (AppTest, fake Yahoo: no network)."""
import datetime as dt
import json

import numpy as np
import pytest
from conftest import open_tab
from streamlit.testing.v1 import AppTest
from test_tab_markowitz import APP, chart_markers, load

from data import backup, saved_portfolios
from data import cache_store as cs
from engine import black_litterman as bl
from engine import black_litterman_settings as bs

TITLES = ["AAPL", "MSFT", "ENI.MI"]


@pytest.fixture
def bl_app(yahoo):
    cs.get_data("ESTR")
    cs.get_data("^IRX")
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    load(at, ", ".join(TITLES) + ", USDEUR=X")
    for ticker, count in zip(TITLES, (1.5e10, 7.4e9, 3.2e9)):
        set_shares(ticker, count)
    at.session_state["_bl_load_assets"] = TITLES
    open_tab(at, "Black-Litterman")
    assert not at.exception, at.exception
    return at


def set_shares(ticker, count, days_old=90):
    info = dict(cs._read_meta_ro(ticker).get("info") or {}, type="Stock", name=f"{ticker} Corp")
    cs._update_meta(ticker, {"info": info, "shares": {
        "history": [[str(dt.date.today() - dt.timedelta(days=days_old)), count]], "splits": [],
        "checked": str(dt.date.today())}})


def _prior(at):
    at.button(key="btn_bl_prior").click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    return at


def test_prior_portfolio_and_save(bl_app):
    at = _prior(bl_app)


    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert any(m.label == "Expected return" for m in at.metric)
    # no views: the adjusted returns are the prior, mu0 = rf + lambda * S w
    prior = at.session_state["bl_prior"]
    mu = at.session_state["bl_result"]["front"].mu.to_numpy()
    assert np.allclose(mu, prior["prior"], atol=1e-12)
    rf = at.session_state["bl_result"]["front"].rf
    assert np.allclose(prior["prior"], bl.prior(prior["S"], prior["w"], 2.5, rf), atol=1e-12)
    assert np.isclose(prior["w"].sum(), 1) and np.all(prior["w"] > 0)
    at.text_input(key="bl_save_name").set_value("BL one").run()
    at.button(key="btn_bl_save").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    stem = saved_portfolios.find("BL one")
    data = saved_portfolios.load_allocation(stem)
    assert data["optimization_model"] == "Black-Litterman"
    assert data["settings"]["bl_model"] == bs.BAYESIAN
    assert data["covariance_estimator"] == "Ledoit–Wolf"
    assert data["covariance_observations"] == prior["estimates"].observations
    assert data["price_columns"] == dict.fromkeys(TITLES, "Adj Close")
    json.dumps(data, allow_nan=False)
    # same name again: refused, the first one kept
    at.button(key="btn_bl_save").click().run()
    assert at.error and len([s for s in saved_portfolios.list_allocations()
                             if saved_portfolios.summary(s)["name"] == "BL one"]) == 1


def test_the_frontier_chart_marks_the_portfolio_of_the_objective(bl_app):
    """It always wrote "(selected)" next to the minimum-variance portfolio."""
    at = _prior(bl_app)
    at.session_state["bl_chart_open"] = True
    for objective, marked in (("Maximum Sharpe Ratio", "Max Sharpe (optimal) (selected)"),
                              ("Global Minimum Variance", "Global minimum variance (selected)"),
                              ("Capital Market Line", "Max Sharpe (optimal) (selected)")):
        at.selectbox(key="bl_objective").set_value(objective).run()
        assert not at.exception, at.exception
        assert [m for m in chart_markers(at) if "elected" in m] == [marked], objective
    alpha = next(n for n in at.number_input if n.key.startswith("bl_alpha_"))
    alpha.set_value(50.0).run()                                         # half lent at r_f
    assert [m for m in chart_markers(at) if "elected" in m] == ["Selected portfolio"]


def _view(asset, value, error, versus=None):
    return {"Type": "Relative" if versus else "Absolute", "Asset": asset, "Versus": versus,
            bs.VIEW_VALUE: value, bs.VIEW_ERROR: error}


def _table(at, column):
    return next(d.value for d in at.dataframe if column in d.value.columns)


def test_the_portfolio_follows_the_views_without_another_button(bl_app):
    """A second button had to be pressed after every change of a view."""
    at = _prior(bl_app)
    assert not any(b.key == "btn_bl_calc" for b in at.button)
    w = at.session_state["bl_prior"]["w"]
    weights = lambda: at.session_state["bl_result"]["front"].tangency.weights  # noqa: E731
    assert weights()[TITLES].to_numpy() == pytest.approx(
        [dict(zip(at.session_state["bl_prior"]["S"].index, w))[t] for t in TITLES], abs=1e-9)
    assert any("best portfolio is the market itself" in i.value for i in at.info)
    kept = at.session_state["bl_result"]["front"]
    at.run()
    assert at.session_state["bl_result"]["front"] is kept             # a plain rerun computes nothing
    before = weights()["ENI.MI"]
    implied = dict(zip(kept.mu.index, at.session_state["bl_prior"]["prior"]))["ENI.MI"]
    at.session_state["bl_seed_rows"] = [_view("ENI.MI", 100 * implied + 5, 3.)]
    at.run()
    assert not at.exception and not at.error
    assert weights()["ENI.MI"] > before + .01
    assert not any("market itself" in i.value for i in at.info)


def test_each_view_says_what_it_changes(bl_app):
    """The views were numbered 1, 2, 3 in a closed section, with no word on how much
    an uncertainty of 3 points counts."""
    at = _prior(bl_app)
    prior = at.session_state["bl_prior"]
    mu = dict(zip(prior["S"].index, prior["prior"]))
    var = .05 * prior["S"].loc["AAPL", "AAPL"]
    at.session_state["bl_seed_rows"] = [_view("AAPL", 12., 3.)]
    at.run()
    row = _table(at, "Strength").iloc[0]                              # shown x100
    strength = var / (var + .03 ** 2)
    assert row["View"] == "AAPL" and row["Strength"] == pytest.approx(100 * strength)
    assert row["Market-implied"] == pytest.approx(100 * mu["AAPL"]) and row["Your view"] == pytest.approx(12.)
    # one view alone: the result is that share of the way from the market to the view
    assert row["Result"] == pytest.approx(100 * mu["AAPL"] + strength * (12. - 100 * mu["AAPL"]))
    at.session_state["bl_form_revision"] = 7                          # new tables, as after a saved portfolio
    at.session_state["bl_seed_rows"] = [_view("AAPL", 12., 3.), _view("MSFT", 2., 4., "ENI.MI")]
    at.run()
    two = _table(at, "Strength")
    assert list(two["View"]) == ["AAPL", "MSFT vs ENI.MI"]
    assert two["Market-implied"].iloc[1] == pytest.approx(100 * (mu["MSFT"] - mu["ENI.MI"]))
    assert two["Your view"].iloc[1] == pytest.approx(2.)              # a difference: no risk-free rate in it


def test_the_result_table_starts_from_what_changes(bl_app):
    at = _prior(bl_app)
    table = _table(at, "Change")
    assert (table["Change"] == 0).all() and not np.signbit(table["Change"]).any()     # it wrote "-0.00%"
    assert table["Market weight"].is_monotonic_decreasing
    assert "_chart_spec_bl_weights" not in at.session_state             # nothing moves: no chart
    at.session_state["bl_seed_rows"] = [_view("ENI.MI", 20., 2.)]
    at.run()
    table = _table(at, "Change")
    assert "_chart_spec_bl_weights" in at.session_state
    assert table["Change"].abs().is_monotonic_decreasing and table["Change"].iloc[0] != 0
    assert (table["Your weight"] - table["Market weight"]).to_numpy() == pytest.approx(table["Change"].to_numpy(), abs=1e-3)
    assert table["Your weight"].sum() == pytest.approx(100)
    at.selectbox(key="bl_objective").set_value("Global Minimum Variance").run()
    assert any("your views do not change them" in i.value for i in at.info)


def test_impossible_limits_and_the_way_back(bl_app):
    """With no button to disable, limits that no portfolio meets show their reason and no result."""
    at = _prior(bl_app)
    at.session_state["bl_cons_on"] = True
    at.run()
    at.number_input(key="bl_hi").set_value(20.).run()                 # three assets: 60% at most
    assert not at.exception and any("No portfolio meets these limits" in e.value for e in at.error)
    assert not at.metric
    at.number_input(key="bl_hi").set_value(50.).run()
    assert not at.error and at.session_state["bl_result"]["front"].tangency.weights.max() <= .5 + 1e-8


def test_saved_result_reopens_with_its_settings(bl_app):
    at = _prior(bl_app)
    at.number_input(key="bl_tau").set_value(0.1).run()
    at.text_input(key="bl_save_name").set_value("BL keep").run()
    at.button(key="btn_bl_save").click().run()
    stem = saved_portfolios.find("BL keep")
    saved = saved_portfolios.load_allocation(stem)["settings"]
    assert saved["bl_inputs"]["bl_tau"] == pytest.approx(0.1)
    # change the form, then reopen the saved portfolio
    at.number_input(key="bl_lambda").set_value(4.).run()
    at.session_state["_bl_load_assets"] = ["AAPL", "MSFT"]
    at.run()
    open_tab(at, "Saved")
    at.session_state[f"pf_open_{stem}"] = True
    at.run()
    assert any("Black-Litterman" in m.value for m in at.markdown)
    at.button(key=f"btn_load_{stem}").click().run()
    assert not at.exception, at.exception
    ss = at.session_state
    assert ss["bl_lambda"] == pytest.approx(2.5) and ss["bl_tau"] == pytest.approx(0.1)
    assert sorted(ss["bl_uni_sel"]) == sorted(TITLES)
    at.button(key="btn_bl_prior").click().run()                     # same inputs: same prior
    assert np.allclose(at.session_state["bl_prior"]["prior"], saved["bl_prior"], atol=1e-12)


def test_saved_bl_portfolio_survives_backup_and_restore(bl_app):
    at = _prior(bl_app)
    at.text_input(key="bl_save_name").set_value("BL backup").run()
    at.button(key="btn_bl_save").click().run()
    raw = backup.export_zip({})
    before = saved_portfolios.load_allocation(saved_portfolios.find("BL backup"))
    rep = backup.restore(*backup.parse(raw, "w.zip"))
    assert rep["portfolios"] == ["BL backup (2)"]
    after = saved_portfolios.load_allocation(saved_portfolios.find("BL backup (2)"))
    assert after["settings"] == before["settings"] and after["weights"] == before["weights"]


def test_markowitz_tab_is_unaffected(bl_app):
    open_tab(bl_app, "Markowitz")
    assert not bl_app.exception
    assert "mk_frontier" not in bl_app.session_state


@pytest.mark.parametrize("objective,prefix", [("Target expected return","bl_target_"),
    ("Target volatility","bl_vol_"), ("Capital Market Line","bl_alpha_")])
def test_requested_objective_restored_in_the_widget(bl_app,objective,prefix):
    at=_prior(bl_app)
    selector=at.selectbox(key="bl_objective")
    assert objective in selector.options
    selector.set_value(objective).run()
    widget=next(x for x in at.number_input if x.key and x.key.startswith(prefix))
    from engine import frontier as fr
    front=at.session_state["bl_result"]["front"]
    if objective=="Target expected return":
        target=(front.ok_points[0].ret+front.ok_points[-1].ret)*50
    elif objective=="Target volatility":
        target=(front.ok_points[0].vol+front.ok_points[-1].vol)*50
    else:
        target=fr.cml_bounds(front)[0]*50
    widget.set_value(target).run()
    at.text_input(key="bl_save_name").set_value("Target BL").run()
    at.button(key="btn_bl_save").click().run()
    assert not at.exception and not at.error
    saved=saved_portfolios.load_allocation(saved_portfolios.find("Target BL"))["settings"]
    assert saved["bl_objective_parameters"]["value"]==pytest.approx(target/100)
    at.session_state["_bl_load_settings"]=saved
    at.run()
    at.button(key="btn_bl_prior").click().run()
    assert not at.exception and not at.error
    restored=next(x for x in at.number_input if x.key and x.key.startswith(prefix))
    assert restored.value==pytest.approx(target)


def _outdated(at):
    return any("Prior is outdated" in w.value for w in at.warning)


def test_prior_invalidated_when_a_cached_fx_rate_changes(bl_app):
    import os

    from data import cache_store as cs
    at = _prior(bl_app)
    deps = at.session_state["bl_prior"]["deps"]
    assert "USDEUR=X" in deps                        # USD titles in a EUR analysis
    path = cs._read_paths("USDEUR=X")[0]
    at.run()
    assert not _outdated(at)
    st_ = path.stat()
    os.utime(path, ns=(st_.st_atime_ns, st_.st_mtime_ns + 10**9))   # the rate file is rewritten
    at.run()
    assert _outdated(at) and not at.metric                        # no result on old data


def test_prior_invalidated_when_capitalization_changes(bl_app):
    at = _prior(bl_app)
    assert not _outdated(at)
    set_shares("AAPL", 1.6e10)
    at.run()
    assert _outdated(at)


def test_missing_capitalization_disables_prior(bl_app):
    set_shares("AAPL", 1.5e10, days_old=600)
    bl_app.run()
    assert "AAPL" in next(w.value for w in bl_app.warning if "Missing capitalization" in w.value)
    assert bl_app.button(key="btn_bl_prior").disabled
    assert "bl_prior" not in bl_app.session_state


def test_market_cap_reference_is_filled_from_cached_shares(bl_app):
    at = bl_app
    assert not any(w.key in {"bl_ref", "bl_cal", "bl_method", "bl_cov"}
                   for w in [*at.selectbox, *at.radio])
    assert at.number_input(key="bl_lambda").value == pytest.approx(2.5)
    assert not at.exception, at.exception
    assert any("3 of 3 capitalizations available" in c.value for c in at.caption)


    at.button(key="btn_bl_prior").click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    w = at.session_state["bl_prior"]["w"]
    assert np.all(w > 0) and w.sum() == pytest.approx(1.0)
    i = TITLES.index("AAPL")
    assert w[i] == max(w)                                   # the largest capitalization

    no_views = at.session_state["bl_result"]["front"]
    assert no_views.mu.to_numpy() == pytest.approx(at.session_state["bl_prior"]["prior"])
    assert no_views.tangency.weights.reindex(no_views.mu.index).to_numpy() == pytest.approx(w, abs=1e-7)

    at.session_state["bl_seed_rows"] = [
        {"Type": "Absolute", "Asset": "AAPL", "Versus": None, bs.VIEW_VALUE: 12., bs.VIEW_ERROR: 3.},
        {"Type": "Relative", "Asset": "MSFT", "Versus": "ENI.MI", bs.VIEW_VALUE: 2., bs.VIEW_ERROR: 4.},
    ]
    at.run()
    result = at.session_state["bl_result"]["result"]
    positions = {t: no_views.mu.index.get_loc(t) for t in TITLES}
    expected_P = np.zeros((2, len(TITLES)))
    expected_P[0, positions["AAPL"]] = 1.
    expected_P[1, positions["MSFT"]] = 1.
    expected_P[1, positions["ENI.MI"]] = -1.
    np.testing.assert_allclose(result.P, expected_P)
    np.testing.assert_allclose(result.Q, [.12 - no_views.rf, .02])
    np.testing.assert_allclose(result.omega, np.diag([.03**2, .04**2]))

    at.number_input(key="bl_tau").set_value(.2).run()
    updated = at.session_state["bl_result"]["result"]
    assert not np.allclose(updated.adjusted, result.adjusted)
    np.testing.assert_allclose(updated.omega, result.omega)

    at.text_input(key="bl_save_name").set_value("Market outlook").run()
    at.button(key="btn_bl_save").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    saved = saved_portfolios.load_allocation(saved_portfolios.find("Market outlook"))
    restored = saved_portfolios.parse_import(json.dumps(saved).encode())[0]
    at.session_state["_bl_load_settings"] = restored["settings"]
    at.run()
    at.button(key="btn_bl_prior").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    np.testing.assert_allclose(at.session_state["bl_result"]["result"].adjusted, updated.adjusted)


def test_legacy_record_opens_in_the_single_workflow(bl_app):
    from test_regressions_black_litterman import _saved

    record = _saved(bs.METHODS[1])
    record["settings"]["bl_start"] = "2021-01-01"
    record["settings"]["bl_end"] = str(dt.date.today())
    bl_app.session_state["_bl_load_settings"] = record["settings"]
    bl_app.run()
    assert not bl_app.exception, bl_app.exception
    assert any("different confidence convention" in msg.value for msg in bl_app.info)
    assert any("uses market-cap weights" in msg.value for msg in bl_app.info)
    assert not any(w.key in {"bl_method", "bl_ref", "bl_cal"} for w in [*bl_app.radio, *bl_app.selectbox])
    assert record["settings"]["bl_views"]["confidence"] == [0.7]


def test_dual_listing_uses_one_asset_through_calculation_and_save(bl_app):
    at = bl_app
    end = at.date_input(key="bl_end").value
    rows = {
        ticker: {"Ticker": ticker, "Amount": amount, "Currency": "EUR",
                 "Issuer": issuer, "Source": "Manual entry"}
        for ticker, amount, issuer in [
            ("AAPL", 100., "Same company"), ("MSFT", 150., "Same company"), ("ENI.MI", 50., "Other company")
        ]
    }
    at.session_state["bl_seed_caps"] = (end, rows)
    at.run()
    assert any("AAPL → MSFT" in note.value for note in at.info)
    _prior(at)
    prior = at.session_state["bl_prior"]
    assert sorted(at.session_state["bl_uni_sel"]) == sorted(TITLES)
    assert set(prior["panel"].titles) == {"MSFT", "ENI.MI"}
    assert dict(zip(prior["panel"].titles, prior["w"])) == pytest.approx({"MSFT": .75, "ENI.MI": .25})

    at.text_input(key="bl_save_name").set_value("One listing per issuer").run()
    at.button(key="btn_bl_save").click().run()
    assert not at.exception and not at.error, [error.value for error in at.error]
    saved = saved_portfolios.load_allocation(saved_portfolios.find("One listing per issuer"))
    assert set(saved["assets"]) == {"MSFT", "ENI.MI"}
    assert [row["Ticker"] for row in saved["settings"]["bl_market_capitalizations"]] == saved["assets"]


def test_index_model_covariance_and_view_tables(bl_app):
    """The covariance estimator is offered in Black-Litterman too: the global
    index model regresses every title on MSCI ACWI. Absolute views have no
    comparison column."""
    from engine import covariance as cv
    cs.get_data("ACWI", extras=True)
    at = bl_app
    at.selectbox(key="bl_cov_estimator").set_value(cv.INDEX_GLOBAL).run()
    assert not at.exception, at.exception
    _prior(at)
    est = at.session_state["bl_prior"]["estimates"]
    assert est.method == cv.INDEX_GLOBAL and set(est.betas) == set(TITLES)
    assert set(est.index_map.values()) == {"ACWI"}
    assert any("Index model betas" in c.value for c in at.caption)
    text = [m.value for m in at.markdown]
    assert any(t.startswith("**Absolute views**") for t in text)
    assert any(t.startswith("**Relative views**") for t in text)
