"""
Charts of the portfolio optimizer (Altair). White background with visible
axes, independent of the Streamlit theme: show them with theme=None.
"""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# 5-point star as an SVG path (the named "star" shape breaks some Vega versions)
STAR = ("M0,-1L0.2245,-0.309L0.9511,-0.309L0.3633,0.118L0.5878,0.809L0,0.382"
        "L-0.5878,0.809L-0.3633,0.118L-0.9511,-0.309L-0.2245,-0.309Z")

# colour of each asset type (points coloured by type) and of the portfolios
TYPE_COLORS = {
    "Stock": "#1f77b4", "ETF": "#2ca02c", "Fund": "#9467bd", "Index": "#d62728",
    "Bond": "#8c564b", "Crypto": "#e377c2", "Future": "#7f7f7f", "Currency": "#17becf",
    "Other": "#bcbd22",
    "Selected portfolio": "#ff7f0e", "Actual portfolio": "#e6550d",
    "Max Sharpe": "#fdae6b", "Min volatility": "#000000", "Equal weight": "#7f3b08",
    "Comparison": "#e6550d", "Risk-free": "#000000",
}
KIND_STYLE = {   # kind -> (shape, size)
    "Asset": ("circle", 90),
    "Benchmark": ("diamond", 240),
    "Selected portfolio": (STAR, 520),
    "Actual portfolio": ("triangle-down", 260),
    "Max Sharpe": (STAR, 380),
    "Min volatility": ("square", 200),
    "Equal weight": ("triangle-up", 240),
    "Comparison": ("triangle-up", 240),
    "Risk-free": ("cross", 220),
}
LINE_STYLE = {   # line -> (colour, dash)
    "Efficient frontier (your constraints)": ("#1f4e9c", [1, 0]),
    "Unconstrained frontier (only Σw = 1)": ("#17becf", [4, 3]),
    "Capital allocation line (r_f → max Sharpe)": ("#555555", [8, 4]),
}
AXIS_COLOR = "#222222"


def _padded(lo: float, hi: float, pad: float = 0.08) -> list:
    """Axis domain [lo, hi] widened by `pad` of the range on both sides."""
    span = (hi - lo) or max(abs(hi), 1.0)
    return [lo - pad * span, hi + pad * span]


def risk_return_chart(points: pd.DataFrame, frontier: pd.DataFrame | None = None,
                      rf: float | None = None, cml_sharpe: float | None = None,
                      frontier_free: pd.DataFrame | None = None, show_labels: bool = True,
                      height: int = 540, x_range=None, y_range=None):
    """Risk-return plane: x = volatility σ ≥ 0, y = expected return μ (both in %).

    points: Name, Kind, "Volatility (%)", "Return (%)", optional Ticker (label)
    and Type (asset type = colour). The risk-free rate is drawn at σ = 0;
    optional constrained / unconstrained efficient frontier and capital market
    line. White background with visible axes: show it with show_rr_chart.
    x_range / y_range: zoomed axis ranges (σ never below 0)."""
    points = points.copy()
    if "Ticker" not in points:
        points["Ticker"] = points["Name"]
    points["Ticker"] = points["Ticker"].fillna(points["Name"])
    if "Type" not in points:
        points["Type"] = None
    # assets coloured by type; portfolios by their own colour
    points["Type"] = [
        (t if isinstance(t, str) and t else "Other") if k in ("Asset", "Benchmark") else k
        for t, k in zip(points["Type"], points["Kind"])]
    if rf is not None:
        points = pd.concat([points, pd.DataFrame([{
            "Name": "Risk-free rate", "Ticker": f"r_f = {rf:.2%}", "Kind": "Risk-free",
            "Type": "Risk-free", "Volatility (%)": 0.0, "Return (%)": rf * 100}])],
            ignore_index=True)

    lines = []
    if frontier is not None and not frontier.empty:
        lines.append(pd.DataFrame({"Volatility (%)": frontier["Volatility"] * 100,
                                   "Return (%)": frontier["Return"] * 100,
                                   "Line": "Efficient frontier (your constraints)"}))
    if frontier_free is not None and not frontier_free.empty:
        lines.append(pd.DataFrame({"Volatility (%)": frontier_free["Volatility"] * 100,
                                   "Return (%)": frontier_free["Return"] * 100,
                                   "Line": "Unconstrained frontier (only Σw = 1)"}))

    # axes: σ from 0; μ fitted to the points, the constrained frontier and r_f
    xs = list(points["Volatility (%)"])
    ys = list(points["Return (%)"])
    if frontier is not None and not frontier.empty:
        xs += list(frontier["Volatility"] * 100)
        ys += list(frontier["Return"] * 100)
    x_dom = [0.0, max(xs) * 1.08 if max(xs) > 0 else 1.0]
    y_dom = _padded(min(ys), max(ys))
    cml_x_end = x_dom[1]
    if x_range is not None:
        x_dom = [max(0.0, float(x_range[0])), float(x_range[1])]
    if y_range is not None:
        y_dom = [float(y_range[0]), float(y_range[1])]
    if rf is not None and cml_sharpe is not None and np.isfinite(cml_sharpe):
        lines.append(pd.DataFrame({"Volatility (%)": [0.0, cml_x_end],
                                   "Return (%)": [rf * 100, rf * 100 + cml_sharpe * cml_x_end],
                                   "Line": "Capital allocation line (r_f → max Sharpe)"}))

    x = alt.X("Volatility (%):Q", title="Volatility σ (% p.a.)",
              scale=alt.Scale(domain=x_dom, nice=False, zero=False))   # zero=True would block x zoom
    y = alt.Y("Return (%):Q", title="Expected return μ (% p.a.)",
              scale=alt.Scale(domain=y_dom, nice=False, zero=False))
    tip = [alt.Tooltip("Name:N"), alt.Tooltip("Ticker:N"), alt.Tooltip("Type:N"),
           alt.Tooltip("Volatility (%):Q", format=".2f"),
           alt.Tooltip("Return (%):Q", format=".2f")]
    layers = []
    # the axes through the origin: μ = 0 (horizontal) and σ = 0 (vertical)
    if y_dom[0] < 0 < y_dom[1]:
        layers.append(alt.Chart(pd.DataFrame({"Return (%)": [0.0]})).mark_rule(
            color=AXIS_COLOR, strokeWidth=1.5).encode(y=y))
    if x_dom[0] <= 0:
        layers.append(alt.Chart(pd.DataFrame({"Volatility (%)": [0.0]})).mark_rule(
            color=AXIS_COLOR, strokeWidth=2.5).encode(x=x))
    if lines:
        ld = pd.concat(lines, ignore_index=True)
        ld["order"] = range(len(ld))
        names = [n for n in LINE_STYLE if n in set(ld["Line"])]
        leg = alt.Legend(title="Lines", orient="bottom", direction="vertical",
                         symbolType="stroke", symbolStrokeWidth=3, symbolSize=500,
                         labelLimit=400)
        layers.append(alt.Chart(ld).mark_line(clip=True, strokeWidth=2.5).encode(
            x=x, y=y, order="order:Q", detail="Line:N",
            color=alt.Color("Line:N", scale=alt.Scale(
                domain=names, range=[LINE_STYLE[n][0] for n in names]), legend=leg),
            strokeDash=alt.StrokeDash("Line:N", scale=alt.Scale(
                domain=names, range=[LINE_STYLE[n][1] for n in names]), legend=leg),
            tooltip=["Line:N"]))

    types = [t for t in TYPE_COLORS if t in set(points["Type"])]
    kinds = [k for k in KIND_STYLE if k in set(points["Kind"])]
    points["SizeKey"] = points["Kind"]
    pts = alt.Chart(points).mark_point(filled=True, opacity=0.95, strokeWidth=2,
                                       clip=True).encode(
        x=x, y=y,
        color=alt.Color("Type:N", scale=alt.Scale(
            domain=types, range=[TYPE_COLORS[t] for t in types]),
            legend=alt.Legend(title="Colour = asset type", orient="bottom",
                              direction="vertical", symbolSize=150, symbolType="circle")),
        shape=alt.Shape("Kind:N", scale=alt.Scale(
            domain=kinds, range=[KIND_STYLE[k][0] for k in kinds]),
            legend=alt.Legend(title="Marker", orient="bottom", direction="vertical",
                              symbolSize=150, symbolFillColor="#555555",
                              symbolStrokeColor="#555555")),
        size=alt.Size("SizeKey:N", legend=None, scale=alt.Scale(   # own field: no legend merge
            domain=kinds, range=[KIND_STYLE[k][1] for k in kinds])),
        tooltip=tip)
    layers.append(pts)
    if show_labels:
        layers.append(alt.Chart(points[points["Kind"] == "Asset"]).mark_text(
            align="left", dx=9, dy=-7, fontSize=12, color="#333333", clip=True).encode(
            x=x, y=y, text="Ticker:N", tooltip=tip))
    # portfolios, benchmark and r_f are always labelled
    layers.append(alt.Chart(points[points["Kind"] != "Asset"]).mark_text(
        align="left", dx=12, dy=-10, fontSize=13, fontWeight="bold",
        color="#111111", clip=True).encode(x=x, y=y, text="Ticker:N", tooltip=tip))
    chart = alt.layer(*layers).resolve_scale(
        color="independent", strokeDash="independent", shape="independent").properties(
        height=height, background="white",
        padding={"left": 12, "right": 12, "top": 12, "bottom": 12})
    return (chart.configure_view(fill="white", stroke=None)
            .configure_axis(domain=True, domainColor=AXIS_COLOR, domainWidth=2.5,
                            ticks=True, tickColor=AXIS_COLOR, labelColor=AXIS_COLOR,
                            titleColor=AXIS_COLOR, gridColor="#e9e9e9", labelFontSize=12,
                            titleFontSize=13, titleFontWeight="bold")
            .configure_legend(labelColor=AXIS_COLOR, titleColor=AXIS_COLOR,
                              labelFontSize=12, titleFontSize=12, padding=8,
                              columnPadding=24))


def show_rr_chart(points: pd.DataFrame, key: str, frontier=None, rf=None, **kw):
    """Risk-return chart (own white style, not the Streamlit theme) with two
    zoom sliders: σ range (never below 0) and μ range."""
    xs = list(points["Volatility (%)"]) + [0.0]
    ys = list(points["Return (%)"]) + ([rf * 100] if rf is not None else [])
    if frontier is not None and not frontier.empty:
        xs += list(frontier["Volatility"] * 100)
        ys += list(frontier["Return"] * 100)
    x_max = float(np.ceil(max(xs) * 1.08 + 1e-9))
    y_lo, y_hi = _padded(min(ys), max(ys))
    y_lo, y_hi = float(np.floor(y_lo)), float(np.ceil(y_hi))
    z1, z2, z3 = st.columns([4, 4, 1], vertical_alignment="bottom")
    # the extent is in the key: new data -> sliders back to the full view
    x_rng = z1.slider("Zoom σ (% p.a.)", 0.0, x_max, (0.0, x_max), step=0.5,
                      key=f"{key}_zx_{x_max}", help="Volatility range shown (σ ≥ 0).")
    y_rng = z2.slider("Zoom μ (% p.a.)", y_lo, y_hi, (y_lo, y_hi), step=0.5,
                      key=f"{key}_zy_{y_lo}_{y_hi}", help="Expected-return range shown.")
    if z3.button("Reset", key=f"{key}_zreset", help="Show the whole chart."):
        st.session_state.pop(f"{key}_zx_{x_max}", None)
        st.session_state.pop(f"{key}_zy_{y_lo}_{y_hi}", None)
        st.rerun()
    if x_rng[1] <= x_rng[0]:
        x_rng = (x_rng[0], x_rng[0] + 0.5)
    if y_rng[1] <= y_rng[0]:
        y_rng = (y_rng[0], y_rng[0] + 0.5)
    chart = risk_return_chart(points, frontier=frontier, rf=rf, x_range=x_rng,
                              y_range=y_rng, **kw)
    st.altair_chart(chart, use_container_width=True, theme=None)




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


def lines_chart(df: pd.DataFrame, y_title: str, height: int = 340, fmt: str = ".0f"):
    """Line chart of the columns of `df` (index = dates)."""
    long = df.reset_index(names="Date").melt("Date", var_name="Series", value_name="Value")
    ch = alt.Chart(long.dropna()).mark_line(strokeWidth=2).encode(
        x=alt.X("Date:T", title=None), y=alt.Y("Value:Q", title=y_title),
        color=alt.Color("Series:N", legend=alt.Legend(title=None, orient="bottom")),
        tooltip=["Date:T", "Series:N", alt.Tooltip("Value:Q", format=fmt)])
    return _white(ch.properties(height=height))


def _white(chart):
    return (chart.properties(background="white",
                             padding={"left": 12, "right": 12, "top": 12, "bottom": 12})
            .configure_view(fill="white", stroke=None)
            .configure_axis(domain=True, domainColor=AXIS_COLOR, labelColor=AXIS_COLOR,
                            titleColor=AXIS_COLOR, tickColor=AXIS_COLOR, gridColor="#e9e9e9")
            .configure_legend(labelColor=AXIS_COLOR, titleColor=AXIS_COLOR))


def show(chart):
    st.altair_chart(chart, use_container_width=True, theme=None)
