"""
Charts of the portfolio optimizer (Altair): the VaR histogram and the white
background with visible axes shared by every chart, independent of the
Streamlit theme (show them with theme=None).
"""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

AXIS_COLOR = "#222222"


def var_histogram(returns: pd.Series, threshold: float, label: str, height: int = 320):
    """Histogram of portfolio returns (%) with the VaR threshold and the loss tail
    used for the CVaR highlighted."""
    df = pd.DataFrame({"Return (%)": returns.to_numpy(float) * 100})
    df["Part"] = np.where(df["Return (%)"] <= threshold * 100, "Tail (CVaR)", "Other")
    bars = alt.Chart(df).mark_bar(opacity=0.85).encode(
        x=alt.X("Return (%):Q", bin=alt.Bin(maxbins=60), title=f"{label} return (%)"),
        y=alt.Y("count():Q", title="Days"),
        color=alt.Color("Part:N", scale=alt.Scale(domain=["Other", "Tail (CVaR)"],
                                                  range=["#9ecae1", "#d62728"]),
                        legend=alt.Legend(title=None, orient="bottom")))
    rule = alt.Chart(pd.DataFrame({"x": [threshold * 100]})).mark_rule(
        color="#d62728", strokeDash=[6, 4], strokeWidth=2).encode(x="x:Q")
    return _white(alt.layer(bars, rule).properties(height=height))


def _white(chart):
    return (chart.properties(background="white",
                             padding={"left": 12, "right": 12, "top": 12, "bottom": 12})
            .configure_view(fill="white", stroke=None)
            # readable at any width: overlapping tick labels are thinned out,
            # the first and last stay inside the chart, fixed font sizes
            .configure_axis(domain=True, domainColor=AXIS_COLOR, labelColor=AXIS_COLOR,
                            titleColor=AXIS_COLOR, tickColor=AXIS_COLOR, gridColor="#e9e9e9",
                            labelOverlap="greedy", labelSeparation=6, labelFlush=True,
                            labelFontSize=12, titleFontSize=13)
            .configure_legend(labelColor=AXIS_COLOR, titleColor=AXIS_COLOR,
                              labelFontSize=12, labelLimit=0))


def halo_text(chart, **text):
    """A text layer readable over lines and points: the same text drawn first
    as a thick white outline, then in colour."""
    return [chart.mark_text(stroke="white", strokeWidth=4, strokeJoin="round",
                            **text).encode(color=alt.value("white")),
            chart.mark_text(**text)]


def show(chart):
    st.altair_chart(chart, width="stretch", theme=None)
