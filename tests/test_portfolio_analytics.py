"""Analytics of the selected portfolio: exact identities of the risk split,
the implied correlations and the track record, and the lazy UI section in the
Markowitz and Black-Litterman tabs (AppTest, fake Yahoo: no network)."""
import numpy as np
import pandas as pd
import pytest
from test_tab_markowitz import app, calculate, ready  # noqa: F401  (fixture)
from test_tab_black_litterman import _prior, bl_app  # noqa: F401  (fixture)

import charts
import portfolio_analytics as pa


@pytest.fixture
def cov():
    rng = np.random.default_rng(7)
    a = rng.normal(size=(6, 6))
    names = ["A", "B", "C", "D", "E", "F"]                    # "A" is a real ticker
    return pd.DataFrame(a @ a.T / 20 + np.eye(6) * 0.01, index=names, columns=names)


def test_risk_contributions_add_up_to_the_volatility(cov):
    w = pd.Series([0.5, 0.3, -0.2, 0.4, 0.0, 0.0], index=cov.index)
    rc = pa.risk_contributions(w, cov)
    vol = float(np.sqrt(w @ cov @ w))
    assert rc["Risk contribution"].sum() == pytest.approx(vol, rel=1e-12)     # Euler
    assert rc["Share of risk"].sum() == pytest.approx(1.0, rel=1e-12)
    assert set(rc["Ticker"]) == {"A", "B", "C", "D"}                          # zero weights out
    assert list(rc["Share of risk"]) == sorted(rc["Share of risk"], reverse=True)
    # a CML point (α w*, rest in cash): the same shares, the volatility scaled by α
    rc2 = pa.risk_contributions(w * 0.6, cov)
    assert np.allclose(rc2["Share of risk"], rc["Share of risk"])
    assert rc2["Risk contribution"].sum() == pytest.approx(0.6 * vol)
    assert pa.risk_contributions(w * 0, cov).empty                           # only r_f


def test_implied_correlation_and_diversification(cov):
    rho = pa.implied_correlation(cov)
    d = np.sqrt(np.diag(cov))
    assert np.allclose(rho.to_numpy() * np.outer(d, d), cov.to_numpy())
    assert np.allclose(np.diag(rho), 1) and np.allclose(rho, rho.T)
    one = pd.Series([1.0, 0, 0, 0, 0, 0], index=cov.index)
    assert pa.diversification_ratio(one, cov) == pytest.approx(1.0)          # a single title
    ew = pd.Series(1 / 6, index=cov.index)
    assert pa.diversification_ratio(ew, cov) > 1
    assert pa.effective_titles(ew) == pytest.approx(6) and pa.effective_titles(one[:1]) == 1


def test_track_record_figures():
    d = pd.bdate_range("2021-01-04", periods=4)
    r = pd.Series([0.10, -0.20, 0.05, 0.10], index=d)
    t = pa.track_record({"P": r}, pd.Timestamp("2020-12-31"))
    g = t.curves["Growth"].to_numpy()
    assert np.allclose(g, [1, 1.1, 0.88, 0.924, 1.0164])
    s = t.stats.iloc[0]
    assert s["Total return"] == pytest.approx(0.0164)
    assert s["Max drawdown"] == pytest.approx(0.88 / 1.1 - 1)
    assert s["Peak"] == d[0].date() and s["Trough"] == d[1].date()
    assert s["Worst day"] == pytest.approx(-0.2)
    years = (d[-1] - pd.Timestamp("2020-12-31")).days / 365.25
    assert s["Annualised return"] == pytest.approx(1.0164 ** (1 / years) - 1)


def test_charts_build_for_any_ticker_names(cov):
    w = pd.Series(1 / 6, index=cov.index)
    rc = pa.risk_contributions(w, cov)
    d = pd.bdate_range("2021-01-04", periods=50)
    t = pa.track_record({"P": pd.Series(0.001, index=d), "1/n": pd.Series(0.0, index=d)},
                        d[0] - pd.Timedelta(days=1))
    series = list(t.stats["Series"])
    for c in (charts.risk_split_chart(list(rc["Ticker"])),
              charts.correlation_heatmap(pa.implied_correlation(cov), {}),
              charts.track_chart(series, log=True), charts.track_chart(series, drawdown=True)):
        assert c.to_dict()
    split = charts.risk_split_data(rc, {"A": "Agilent"})["split"]
    assert set(split["Ticker"]) == set(cov.index)
    assert set(split.loc[split["Ticker"] == "A", "Asset"]) == {"Agilent"}


def test_long_tracks_are_thinned_but_keep_the_worst_fall():
    d = pd.bdate_range("2000-01-03", periods=6000)
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(3e-4, 0.01, len(d)), index=d)
    r.iloc[4321] = -0.30                                                     # a crash
    t = pa.track_record({"P": r, "1/n": r * 0.5}, d[0] - pd.Timedelta(days=1))
    thin = charts.thin_track(t.curves)
    assert len(thin) < 5000 and thin["Date"].nunique() <= charts.TRACK_POINTS + 5
    for label, s in t.stats.set_index("Series").iterrows():
        c = thin[thin["Series"] == label]
        assert c["Drawdown"].min() == pytest.approx(s["Max drawdown"])        # drawn exactly
        assert pd.Timestamp(s["Peak"]) in set(c["Date"])
    assert thin["Date"].iloc[-1] == d[-1]
    drawn = charts.track_data(t.curves)["curves"]
    assert len(drawn) == len(thin) and drawn["Date"].iloc[-1] == f"{d[-1]:%Y-%m-%d}T00:00:00"


def _analytics_charts(at):
    return [c for c in at.get("vega_lite_chart")
            if any(k in c.proto.spec for k in ("Share of risk", '"rho"', "Growth of 1",
                                                "Drawdown"))]


def test_markowitz_analytics_built_only_when_opened(app):  # noqa: F811
    calculate(ready(app))
    assert not _analytics_charts(app)                                         # closed: nothing
    app.session_state["mk_analytics_open"] = True
    app.run()
    assert not app.exception, app.exception
    assert len(_analytics_charts(app)) == 4
    labels = {m.label for m in app.metric}
    assert {"Effective number of assets", "Diversification ratio",
            "Largest share of risk"} <= labels
    stats = next(d.value for d in app.dataframe if "Max drawdown" in d.value.columns)
    assert list(stats["Series"]) == ["Selected portfolio", "Equal weight (1/n)"]
    # the default selection is the max-Sharpe portfolio: its track is the one VaR measures
    import tab_markowitz as mk
    res = app.session_state["mk_frontier"]
    r = mk.portfolio_daily_returns(res["panel"].R, res["frontier"].tangency, res["frontier"].rf)
    vol = stats["Annualised volatility"] / 100                    # shown ×100 (ui.PCT)
    assert vol.iloc[0] == pytest.approx(r.std() * np.sqrt(252))
    assert vol.iloc[1] == pytest.approx(
        res["panel"].R.mean(axis=1).std() * np.sqrt(252))
    app.toggle(key="mk_track_log").set_value(True).run()
    assert not app.exception


def test_black_litterman_analytics(bl_app):  # noqa: F811
    at = _prior(bl_app)
    at.button(key="btn_bl_calc").click().run()
    assert not at.exception, at.exception
    assert not _analytics_charts(at)
    at.session_state["bl_analytics_open"] = True
    at.run()
    assert not at.exception, at.exception
    assert len(_analytics_charts(at)) == 4
