"""CAPM / Hybrid estimators in the Markowitz tab (AppTest, fake Yahoo: no network)."""
import numpy as np
import pytest
from test_optimizer_tab import app, calculate, ready  # noqa: F401  (fixture)

import analyses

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
    at = calculate(_capm(app, yahoo))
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
    saved = analyses.load_allocation(analyses.find("capm run"))
    assert saved["settings"]["mk_estimator"] == "CAPM"
    assert saved["settings"]["mk_capm_mapping"] == {t: "ACWI" for t in TITLES}


@pytest.mark.parametrize("alpha", [0.0, 100.0])
def test_hybrid_endpoints(app, yahoo, alpha):
    at = _capm(app, yahoo, "Hybrid")
    at.slider(key="mk_capm_alpha").set_value(alpha).run()
    res = calculate(at).session_state["mk_frontier"]
    mu, hist = res["frontier"].mu, res["historical_mu"]
    capm_mu = np.array([res["capm_rows"][t]["expected_return"] for t in mu.index])
    assert np.allclose(mu.to_numpy(), hist.to_numpy() if alpha == 0 else capm_mu, atol=1e-12)
