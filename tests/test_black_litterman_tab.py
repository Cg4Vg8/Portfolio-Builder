"""UI tests of the Black-Litterman tab (AppTest, fake Yahoo: no network)."""
import json

import numpy as np
import pytest
from conftest import open_tab
from streamlit.testing.v1 import AppTest
from test_optimizer_tab import APP, load

import analyses
import backup
import black_litterman as bl

TITLES = ["AAPL", "MSFT", "ENI.MI"]


@pytest.fixture
def bl_app(yahoo):
    import cache_store as cs
    cs.get_data("ESTR")
    cs.get_data("^IRX")
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    load(at, ", ".join(TITLES) + ", USDEUR=X")
    at.session_state["_bl_load_assets"] = TITLES
    open_tab(at, "Black-Litterman")
    assert not at.exception, at.exception
    return at


def _prior(at, method="Textbook — Benninga–Mofkadi"):
    at.radio(key="bl_method").set_value(method).run()
    at.selectbox(key="bl_ref").set_value("Equal weighted").run()
    at.selectbox(key="bl_cal").set_value("Manual market risk aversion").run()
    at.button(key="btn_bl_prior").click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    return at


@pytest.mark.parametrize("method", ["Textbook — Benninga–Mofkadi",
                                    "Bayesian — individual confidence"])
def test_prior_portfolio_and_save(bl_app, method):
    at = _prior(bl_app, method)
    at.button(key="btn_bl_calc").click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert any(m.label == "Expected return" for m in at.metric)
    # no views: the adjusted returns are the prior, mu0 = rf + lambda * S w
    prior = at.session_state["bl_prior"]
    mu = at.session_state["bl_result"]["front"].mu.to_numpy()
    assert np.allclose(mu, prior["prior"], atol=1e-12)
    rf = at.session_state["bl_result"]["front"].rf
    assert np.allclose(prior["prior"], bl.prior(prior["S"], prior["w"], 2.5, rf), atol=1e-12)
    assert np.allclose(prior["w"], 1 / 3)
    at.text_input(key="bl_save_name").set_value("BL one").run()
    at.button(key="btn_bl_save").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    stem = analyses.find("BL one")
    data = analyses.load_allocation(stem)
    assert data["optimization_model"] == "Black-Litterman"
    assert data["settings"]["bl_model"] == method
    json.dumps(data, allow_nan=False)
    # same name again: refused, the first one kept
    at.button(key="btn_bl_save").click().run()
    assert at.error and len([s for s in analyses.list_allocations()
                             if analyses.summary(s)["name"] == "BL one"]) == 1


def test_saved_result_reopens_with_its_settings(bl_app):
    at = _prior(bl_app, "Bayesian — individual confidence")
    at.number_input(key="bl_tau").set_value(0.1).run()
    at.button(key="btn_bl_calc").click().run()
    at.text_input(key="bl_save_name").set_value("BL keep").run()
    at.button(key="btn_bl_save").click().run()
    stem = analyses.find("BL keep")
    saved = analyses.load_allocation(stem)["settings"]
    assert saved["bl_inputs"]["bl_tau"] == pytest.approx(0.1)
    # change the form, then reopen the saved portfolio
    at.radio(key="bl_method").set_value("Textbook — Benninga–Mofkadi").run()
    at.selectbox(key="bl_ref").set_value("Custom weights").run()
    at.session_state["_bl_load_assets"] = ["AAPL", "MSFT"]
    at.run()
    open_tab(at, "Saved")
    at.session_state[f"pf_open_{stem}"] = True
    at.run()
    assert any("Black-Litterman" in m.value for m in at.markdown)
    at.button(key=f"btn_load_{stem}").click().run()
    assert not at.exception, at.exception
    ss = at.session_state
    assert ss["bl_method"] == "Bayesian — individual confidence"
    assert ss["bl_ref"] == "Equal weighted" and ss["bl_cal"] == "Manual market risk aversion"
    assert ss["bl_lambda"] == pytest.approx(2.5) and ss["bl_tau"] == pytest.approx(0.1)
    assert sorted(ss["bl_uni_sel"]) == sorted(TITLES)
    at.button(key="btn_bl_prior").click().run()                     # same inputs: same prior
    assert np.allclose(at.session_state["bl_prior"]["prior"], saved["bl_prior"], atol=1e-12)


def test_saved_bl_portfolio_survives_backup_and_restore(bl_app):
    at = _prior(bl_app)
    at.button(key="btn_bl_calc").click().run()
    at.text_input(key="bl_save_name").set_value("BL backup").run()
    at.button(key="btn_bl_save").click().run()
    raw = backup.export_zip({})
    before = analyses.load_allocation(analyses.find("BL backup"))
    rep = backup.restore(*backup.parse(raw, "w.zip"))
    assert rep["portfolios"] == ["BL backup (2)"]
    after = analyses.load_allocation(analyses.find("BL backup (2)"))
    assert after["settings"] == before["settings"] and after["weights"] == before["weights"]


def test_markowitz_tab_is_unaffected(bl_app):
    open_tab(bl_app, "Markowitz")
    assert not bl_app.exception
    assert "mk_frontier" not in bl_app.session_state


@pytest.mark.parametrize("objective,prefix", [("Target expected return","bl_target_"),
    ("Target volatility","bl_vol_"), ("Capital Market Line","bl_alpha_")])
def test_requested_objective_restored_in_the_widget(bl_app,objective,prefix):
    at=_prior(bl_app)
    at.button(key="btn_bl_calc").click().run()
    selector=at.selectbox(key="bl_objective")
    assert objective in selector.options
    selector.set_value(objective).run()
    widget=next(x for x in at.number_input if x.key and x.key.startswith(prefix))
    import frontier as fr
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
    saved=analyses.load_allocation(analyses.find("Target BL"))["settings"]
    assert saved["bl_objective_parameters"]["value"]==pytest.approx(target/100)
    at.session_state["_bl_load_settings"]=saved
    at.run()
    at.button(key="btn_bl_prior").click().run()
    at.button(key="btn_bl_calc").click().run()
    assert not at.exception and not at.error
    restored=next(x for x in at.number_input if x.key and x.key.startswith(prefix))
    assert restored.value==pytest.approx(target)


def _outdated(at):
    return any("Prior is outdated" in w.value for w in at.warning)


def test_prior_invalidated_when_a_cached_fx_rate_changes(bl_app):
    import os

    import cache_store as cs
    at = _prior(bl_app)
    deps = at.session_state["bl_prior"]["deps"]
    assert "USDEUR=X" in deps                        # USD titles in a EUR analysis
    path = cs._read_paths("USDEUR=X")[0]
    at.run()
    assert not _outdated(at)
    st_ = path.stat()
    os.utime(path, ns=(st_.st_atime_ns, st_.st_mtime_ns + 10**9))   # the rate file is rewritten
    at.run()
    assert _outdated(at) and "bl_result" not in at.session_state


def test_prior_invalidated_when_saved_reference_weights_change(bl_app):
    at = _prior(bl_app)
    at.button(key="btn_bl_calc").click().run()
    at.text_input(key="bl_save_name").set_value("BL ref").run()
    at.button(key="btn_bl_save").click().run()
    stem = analyses.find("BL ref")
    import bl_settings as bs
    at.selectbox(key="bl_ref").set_value(bs.REFS[4]).run()
    at.selectbox(key="bl_saved_ref").set_value(stem).run()
    at.button(key="btn_bl_prior").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    assert not _outdated(at)
    data = analyses.load_allocation(stem)
    w = data["weights"]
    a, b = list(w)[:2]
    w[a], w[b] = w[a] + 0.1, w[b] - 0.1                 # edited elsewhere, same id
    analyses.save_allocation("BL ref", data, keep_date=True, _stem=stem)
    at.run()
    assert _outdated(at)


def test_missing_expected_return_is_a_warning_not_an_error(bl_app):
    at = bl_app
    at.selectbox(key="bl_ref").set_value("Equal weighted").run()
    at.selectbox(key="bl_cal").set_value("Expected reference portfolio return").run()
    at.checkbox(key="bl_historical").uncheck().run()
    at.button(key="btn_bl_prior").click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert any("Enter the expected annual arithmetic return" in w.value for w in at.warning)
    assert "bl_prior" not in at.session_state


def test_market_cap_reference_is_filled_from_cached_shares(bl_app):
    import datetime as dt

    import bl_settings as bs
    import cache_store as cs
    at = bl_app
    shares = {"AAPL": 1.5e10, "MSFT": 7.4e9, "ENI.MI": 3.2e9}
    for t, n in shares.items():
        info = dict(cs._read_meta_ro(t).get("info") or {}, type="Stock", name=f"{t} Corp")
        cs._update_meta(t, {"info": info, "shares": {
            "history": [[str(dt.date.today() - dt.timedelta(days=90)), n]], "splits": [],
            "checked": str(dt.date.today())}})
    at.run()
    assert at.selectbox(key="bl_ref").value == bs.REFS[0]
    assert at.selectbox(key="bl_cal").value == bs.CAL[1]
    assert at.radio(key="bl_method").value == bs.BAYESIAN
    assert at.number_input(key="bl_lambda").value == pytest.approx(2.5)
    assert not at.exception, at.exception
    assert any("shares outstanding of the last report" in c.value for c in at.caption)
    at.button(key="btn_bl_prior").click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    w = at.session_state["bl_prior"]["w"]
    assert np.all(w > 0) and w.sum() == pytest.approx(1.0)
    i = TITLES.index("AAPL")
    assert w[i] == max(w)                                   # the largest capitalization

    at.button(key="btn_bl_calc").click().run()
    no_views = at.session_state["bl_result"]["front"]
    assert no_views.mu.to_numpy() == pytest.approx(at.session_state["bl_prior"]["prior"])
    assert no_views.tangency.weights.reindex(no_views.mu.index).to_numpy() == pytest.approx(w, abs=1e-7)

    at.session_state["bl_seed_rows"] = [
        {"Type": "Absolute", "Asset": "AAPL", "Versus": None, bs.VIEW_VALUE: 12., bs.VIEW_ERROR: 3.},
        {"Type": "Relative", "Asset": "MSFT", "Versus": "ENI.MI", bs.VIEW_VALUE: 2., bs.VIEW_ERROR: 4.},
    ]
    at.run()
    at.button(key="btn_bl_calc").click().run()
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
    at.button(key="btn_bl_calc").click().run()
    updated = at.session_state["bl_result"]["result"]
    assert not np.allclose(updated.adjusted, result.adjusted)
    np.testing.assert_allclose(updated.omega, result.omega)

    at.text_input(key="bl_save_name").set_value("Market outlook").run()
    at.button(key="btn_bl_save").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    saved = analyses.load_allocation(analyses.find("Market outlook"))
    restored = analyses.parse_import(json.dumps(saved).encode())[0]
    at.session_state["_bl_load_settings"] = restored["settings"]
    at.run()
    at.button(key="btn_bl_prior").click().run()
    at.button(key="btn_bl_calc").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    np.testing.assert_allclose(at.session_state["bl_result"]["result"].adjusted, updated.adjusted)


def test_a_bl1_analysis_without_its_model_reopens_with_the_confidence_method(bl_app):
    import bl_settings as bs
    at = _prior(bl_app, bs.METHODS[1])
    at.session_state["bl_seed_rows"] = [{"Type": "Absolute", "Long group": "AAPL",
                                         "Short group": "", "Value (%) / pp": 10.0,
                                         "Confidence (%)": 50.0, "Weighting": "Equal"}]
    at.run()
    at.button(key="btn_bl_calc").click().run()
    at.text_input(key="bl_save_name").set_value("BL legacy").run()
    at.button(key="btn_bl_save").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    settings = analyses.load_allocation(analyses.find("BL legacy"))["settings"]
    settings.pop("bl_model")
    (settings.get("bl_inputs") or {}).pop("bl_method", None)
    at.session_state["_bl_load_settings"] = settings
    at.run()
    assert at.radio(key="bl_method").value == bs.METHODS[1]
    at.button(key="btn_bl_prior").click().run()
    at.button(key="btn_bl_calc").click().run()
    assert not at.exception and not at.warning, [w.value for w in at.warning]
    assert len(at.session_state["bl_result"]["result"].P) == 1


@pytest.mark.parametrize("first, second", [
    ("Bayesian — view uncertainty", "Bayesian — individual confidence"),
    ("Bayesian — individual confidence", "Bayesian — view uncertainty")])
def test_view_rows_of_one_method_are_not_carried_into_the_other(bl_app, first, second):
    import bl_settings as bs
    at = _prior(bl_app, first)
    at.session_state["bl_seed_rows"] = (
        [{"Type": "Absolute", "Asset": "AAPL", "Versus": None, bs.VIEW_VALUE: 12.,
          bs.VIEW_ERROR: 3.}] if first == bs.BAYESIAN else
        [{"Type": "Absolute", "Long group": "AAPL", "Short group": "", "Value (%) / pp": 10.,
          "Confidence (%)": 50., "Weighting": "Equal"}])
    at.run()
    _prior(at, second)
    assert not at.warning, [w.value for w in at.warning]
    at.button(key="btn_bl_calc").click().run()
    assert not at.exception and not at.error
    assert len(at.session_state["bl_result"]["result"].P) == 0       # no views carried over
