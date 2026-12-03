"""Risk-free rates table in the Cache tab (rates.overview)."""
import pytest

import cache_store as cs
import rates


def test_overview_before_and_after_download(yahoo):
    ov = rates.overview().set_index("Currency")
    assert list(ov.index) == ["EUR", "USD"]
    assert ov.loc["EUR", "In cache"].startswith("✗")            # nothing downloaded yet
    rates.load_estr()
    yahoo.data["^IRX"] = yahoo.data["AAPL"].assign(Close=4.0)
    cs.get_data("^IRX")
    ov = rates.overview().set_index("Currency")
    assert (ov["In cache"] == "✓").all()
    assert ov.loc["EUR", "Latest quote (% p.a.)"] == pytest.approx(float(yahoo.estr.iloc[-1]))
    eff = rates.to_effective(4.0, "discount_91d")
    assert ov.loc["USD", "Effective (% p.a.)"] == pytest.approx(eff * 100)
    assert ov.loc["USD", "r_f (% p.a., scale of μ)"] == pytest.approx(
        rates.effective_to_arithmetic(eff) * 100)
