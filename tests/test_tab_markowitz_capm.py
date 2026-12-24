"""CAPM / Hybrid estimators in the Markowitz tab (AppTest, fake Yahoo: no network)."""
import numpy as np
import pytest
from test_tab_markowitz import app, calculate, ready  # noqa: F401  (fixture)

from data import saved_portfolios

TITLES = ("AAPL", "MSFT", "ENI.MI")


def _benchmark_calls(yahoo):
    return [c for c in yahoo.calls if c[0] == "ACWI"]


def _capm(at, yahoo, estimator="CAPM"):
    ready(at, TITLES)
    yahoo.calls.clear()
    at.selectbox(key="mk_estimator").set_value(estimator).run()
    assert not at.exception, at.exception
    assert not _benchmark_calls(yahoo)                   # nothing downloaded on selection
    at.button(key="btn_mk_capm_fetch").click().run()     # explicit fetch
    assert not at.exception and not at.error, [e.value for e in at.error]
    assert _benchmark_calls(yahoo)
    return at


def test_historical_default_never_requests_a_benchmark(app, yahoo):
    ready(app, TITLES)
    yahoo.calls.clear()
    assert app.selectbox(key="mk_estimator").value == "Historical"
    calculate(app)
    assert not _benchmark_calls(yahoo) and not app.session_state["mk_frontier"]["capm_rows"]


def test_capm_expected_returns_and_frontier(app, yahoo):
    at = _capm(app, yahoo)
    assert at.selectbox(key="mk_capm_frequency").value == "Weekly"
    at.radio(key="mk_capm_premium_mode").set_value("Manual").run()
    at = calculate(at)
    res = at.session_state["mk_frontier"]
    rows, rf = res["capm_rows"], res["rf"].rate
    assert set(rows) == set(TITLES) and {r["benchmark"] for r in rows.values()} == {"ACWI"}
    mu = res["frontier"].mu
    for t, r in rows.items():                            # manual 5% premium
        assert r["premium"] == pytest.approx(0.05)
        assert mu[t] == pytest.approx(rf + r["beta"] * 0.05, abs=1e-12)
    assert "ACWI" in res["deps"]                         # benchmark changes invalidate it
    at.text_input(key="mk_save_name").set_value("capm run").run()
    at.button(key="btn_save_portfolio").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    saved = saved_portfolios.load_allocation(saved_portfolios.find("capm run"))
    assert saved["settings"]["mk_estimator"] == "CAPM"
    assert saved["settings"]["mk_capm_frequency"] == "Weekly"
    assert saved["settings"]["mk_capm_mapping"] == {t: "ACWI" for t in TITLES}


@pytest.mark.parametrize("alpha", [0.0, 100.0])
def test_hybrid_endpoints(app, yahoo, alpha):
    at = _capm(app, yahoo, "Hybrid")
    at.slider(key="mk_capm_alpha").set_value(alpha).run()
    res = calculate(at).session_state["mk_frontier"]
    mu, hist = res["frontier"].mu, res["historical_mu"]
    capm_mu = np.array([res["capm_rows"][t]["expected_return"] for t in mu.index])
    assert np.allclose(mu.to_numpy(), hist.to_numpy() if alpha == 0 else capm_mu, atol=1e-12)


def test_optional_shrinkage_ui(app, yahoo):
    from engine.covariance import LEDOIT_WOLF, ledoit_wolf
    at = _capm(app, yahoo)
    at.selectbox(key='mk_cov_estimator').set_value(LEDOIT_WOLF).run()
    at.checkbox(key='mk_capm_beta_adjusted').check().run()
    at.number_input(key='mk_capm_beta_shrinkage').set_value(25.).run()
    res = calculate(at).session_state['mk_frontier']
    from engine import frontier as fr
    assert res['estimates'].frequency == 'Weekly'           # US + Milan close apart
    weekly = fr.period_returns(res['panel'].prices, end=res['panel'].requested[1])
    expected, a = ledoit_wolf(weekly, 52)
    np.testing.assert_allclose(res['frontier'].sigma, expected)
    assert res['covariance_shrinkage'] == pytest.approx(a)
    for row in res['capm_rows'].values():
        assert row['beta_used'] == pytest.approx(.75*row['beta']+.25)
    at.text_input(key='mk_save_name').set_value('shrinkage run').run()
    at.button(key='btn_save_portfolio').click().run()
    assert not at.exception and not at.error
    saved = saved_portfolios.load_allocation(saved_portfolios.find('shrinkage run'))
    assert saved['settings']['mk_cov_estimator'] == LEDOIT_WOLF
    assert saved['settings']['mk_capm_beta_shrinkage'] == 25.
    at.checkbox(key='mk_capm_beta_adjusted').uncheck().run()
    assert 'mk_frontier' not in at.session_state


def test_historical_ledoit_wolf_save_invalidate_and_reopen(app, yahoo):
    from conftest import open_tab

    from engine.covariance import LEDOIT_WOLF, SAMPLE, ledoit_wolf
    at = ready(app, TITLES)
    yahoo.calls.clear()
    at.selectbox(key="mk_cov_estimator").set_value(LEDOIT_WOLF).run()
    res = calculate(at).session_state["mk_frontier"]
    assert not _benchmark_calls(yahoo) and not res["capm_rows"]
    from engine import frontier as fr
    weekly = fr.period_returns(res["panel"].prices, end=res["panel"].requested[1])
    sigma, a = ledoit_wolf(weekly, 52)
    np.testing.assert_allclose(res["frontier"].sigma, sigma)
    assert 0 < res["covariance_shrinkage"] == pytest.approx(a)
    assert np.allclose(res["frontier"].mu, res["panel"].R.mean() * 252)   # μ unchanged
    at.text_input(key="mk_save_name").set_value("lw run").run()
    at.button(key="btn_save_portfolio").click().run()
    assert not at.exception and not at.error
    stem = saved_portfolios.find("lw run")
    assert saved_portfolios.load_allocation(stem)["settings"]["mk_cov_estimator"] == LEDOIT_WOLF
    at.selectbox(key="mk_cov_estimator").set_value(SAMPLE).run()       # other input: discarded
    assert "mk_frontier" not in at.session_state
    open_tab(at, "Saved")
    at.session_state[f"pf_open_{stem}"] = True
    at.run()
    at.button(key=f"btn_load_{stem}").click().run()
    assert not at.exception, at.exception
    assert at.session_state["mk_cov_estimator"] == LEDOIT_WOLF
    again = at.session_state["mk_frontier"]                              # recalculated on load
    np.testing.assert_allclose(again["frontier"].sigma, res["frontier"].sigma)


@pytest.mark.parametrize("estimator", ["CAPM", "Hybrid"])
def test_weekly_is_the_default_beta_frequency(app, yahoo, estimator):
    at = _capm(app, yahoo, estimator)
    box = at.selectbox(key="mk_capm_frequency")
    assert box.value == "Weekly" and set(box.options) == {"Daily", "Weekly", "Monthly"}


@pytest.mark.parametrize("frequency", ["Daily", "Weekly", "Monthly"])
def test_saved_beta_frequency_is_restored(app, yahoo, frequency):
    from conftest import open_tab
    at = _capm(app, yahoo)
    at.selectbox(key="mk_capm_frequency").set_value(frequency).run()
    res = calculate(at).session_state["mk_frontier"]
    assert res["inputs"]["mk_capm_frequency"] == frequency
    at.text_input(key="mk_save_name").set_value(f"freq {frequency}").run()
    at.button(key="btn_save_portfolio").click().run()
    stem = saved_portfolios.find(f"freq {frequency}")
    assert saved_portfolios.load_allocation(stem)["settings"]["mk_capm_frequency"] == frequency
    other = "Monthly" if frequency != "Monthly" else "Daily"
    at.selectbox(key="mk_capm_frequency").set_value(other).run()
    open_tab(at, "Saved")
    at.session_state[f"pf_open_{stem}"] = True
    at.run()
    at.button(key=f"btn_load_{stem}").click().run()
    assert not at.exception, at.exception
    assert at.selectbox(key="mk_capm_frequency").value == frequency
    again = at.session_state["mk_frontier"]                 # recalculated on load
    assert {r["observations"] for r in again["capm_rows"].values()} == \
        {r["observations"] for r in res["capm_rows"].values()}


@pytest.mark.parametrize("estimator", ["CAPM", "Hybrid"])
def test_historical_is_the_default_market_premium(app, yahoo, estimator):
    from engine import capm
    at = _capm(app, yahoo, estimator)
    radio = at.radio(key="mk_capm_premium_mode")
    assert radio.value == "Historical" and list(radio.options) == ["Manual", "Historical"]
    assert not [n for n in at.number_input if str(n.key).startswith("mk_capm_erp_")]
    res = calculate(at).session_state["mk_frontier"]
    rows = res["capm_rows"]
    premium = {r["premium"] for r in rows.values()}
    assert len(premium) == 1 and premium != {0.05}      # one estimated value for ACWI
    assert res["inputs"]["mk_capm_premium_mode"] == "Historical"
    assert capm.DEFAULTS["mk_capm_premium_mode"] == "Historical"


def test_an_earlier_benchmark_is_a_custom_one_fetched_on_request(app, yahoo):
    """IUSQ.DE, SXR8.DE, SXRW.DE, IMIB.MI and ISF.L are no longer shipped: an analysis that uses
    one (e.g. saved before) downloads it only with Fetch benchmark histories,
    then computes as before; nothing is silently swapped for another ETF."""
    from data import cache_store as cs
    yahoo.data["IUSQ.DE"] = yahoo.data["ACWI"].copy()
    assert not cs.is_core("IUSQ.DE") and "IUSQ.DE" not in cs.cached_tickers()
    ready(app, TITLES)
    app.selectbox(key="mk_estimator").set_value("CAPM").run()
    app.text_input(key="mk_capm_global").set_value("IUSQ.DE").run()
    yahoo.calls.clear()
    app.button(key="btn_mk_capm_fetch").click().run()
    assert not app.exception and not app.error, [e.value for e in app.error]
    assert [c for c in yahoo.calls if c[0] == "IUSQ.DE"]
    rows = calculate(app).session_state["mk_frontier"]["capm_rows"]
    assert {r["benchmark"] for r in rows.values()} == {"IUSQ.DE"}
