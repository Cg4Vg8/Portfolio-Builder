"""
Charts of the portfolio optimizer (Altair): the VaR histogram, the analytics and
the background with visible axes shared by every chart. They are drawn for the light
theme; on the dark one the same drawing changes its colours (dark_spec).

A chart whose values follow the selected portfolio is made of two functions:
*_chart draws it on tables it only knows by name (alt.NamedData) and *_data gives
those tables. The first is slow (Altair builds and validates the drawing) and runs
again only when the drawing changes, the second is fast and runs at every move of
the target (show_remembered).
"""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

AXIS_COLOR = "#222222"
# colour on the light theme -> on the dark one, where "white" is the page
DARK = {"white": "#171614", AXIS_COLOR: "#d9d9d6", "#e9e9e9": "#383836", "#1f5fbf": "#5b8def",
        "#264653": "#8fb8c9", "#2a9d8f": "#3dbdac", "#d1495b": "#ee7485", "#7b2cbf": "#bd93f5",
        "#d62728": "#f2605f"}


def dark_spec(part):
    """A Vega-Lite spec (or a part of it) in the colours of the dark theme."""
    if isinstance(part, dict):
        return {k: v if k == "datasets" else dark_spec(v) for k, v in part.items()}
    if isinstance(part, list):
        return [dark_spec(v) for v in part]
    return DARK.get(part, part) if isinstance(part, str) else part


def var_chart(label: str, height: int = 320):
    """Histogram of portfolio returns (%) with the VaR threshold and the loss tail
    used for the CVaR highlighted (var_data)."""
    bars = alt.Chart(alt.NamedData("returns")).mark_bar(opacity=0.85).encode(
        x=alt.X("Return (%):Q", bin=alt.Bin(maxbins=60), title=f"{label} return (%)"),
        y=alt.Y("count():Q", title="Days"),
        color=alt.Color("Part:N", scale=alt.Scale(domain=["Other", "Tail (CVaR)"],
                                                  range=["#9ecae1", "#d62728"]),
                        legend=alt.Legend(title=None, orient="bottom")))
    rule = alt.Chart(alt.NamedData("threshold")).mark_rule(
        color="#d62728", strokeDash=[6, 4], strokeWidth=2).encode(x="x:Q")
    return _white(alt.layer(bars, rule).properties(height=height))


def var_data(returns: pd.Series, threshold: float) -> dict:
    df = pd.DataFrame({"Return (%)": returns.to_numpy(float) * 100})
    df["Part"] = np.where(df["Return (%)"] <= threshold * 100, "Tail (CVaR)", "Other")
    return {"returns": df, "threshold": pd.DataFrame({"x": [threshold * 100]})}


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


def show_remembered(key: str, inputs: tuple, build, data: dict | None = None):
    """Show the Altair chart `build()` and remember its Vega-Lite spec in the
    session for these `inputs`: it is not built and validated again, which takes a
    few hundred milliseconds for the frontier chart. `inputs` must identify
    everything the chart shows, except `data`: the tables {name: DataFrame} it
    takes by name, sent as they are now."""
    slot, dark = f"_chart_spec_{key}", st.context.theme.type == "dark"
    kept = st.session_state.get(slot)
    if kept is None or kept[0] != (inputs, dark):
        spec = build().to_dict()
        kept = ((inputs, dark), dark_spec(spec) if dark else spec)
        st.session_state[slot] = kept
    spec = kept[1]
    if data:
        spec = {**spec, "datasets": {**spec.get("datasets", {}), **data}}
    st.vega_lite_chart(spec, width="stretch", theme=None)


# --- analytics of the selected portfolio (portfolio_analytics) ---------------------------
WEIGHT_COLOR, RISK_COLOR = "#1f5fbf", "#d1495b"
SERIES_COLORS = ["#1f5fbf", "#8a8f98"]          # the portfolio, then 1/n


def pair_chart(size: int, pair: list, colors: list, title: str, order=None):
    """Two measures of each title side by side (horizontal bars, in %), for `size`
    titles in the order of `order`, or of the data (pair_data)."""
    bars = alt.Chart(alt.NamedData("pair")).mark_bar(
        cornerRadiusEnd=3, height={"band": 0.8}).encode(
        y=alt.Y("Ticker:N", sort=order, title=None,
                axis=alt.Axis(labelLimit=160, labelOverlap=False, labelFlush=False)),
        yOffset=alt.YOffset("Measure:N", sort=pair),
        x=alt.X("%:Q", title=title),
        color=alt.Color("Measure:N", scale=alt.Scale(domain=pair, range=colors),
                        legend=alt.Legend(title=None, orient="bottom")),
        tooltip=[alt.Tooltip("Asset:N"), alt.Tooltip("Measure:N"),
                 alt.Tooltip("%:Q", format=".2f", title="%")])
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=AXIS_COLOR).encode(x="x:Q")
    # the axis, the legend and the margins take about 95 px of the height: a title
    # needs its own 28 for its two bars and its name
    return _white(alt.layer(bars, zero).properties(height=max(160, 95 + 28 * size)))


def pair_data(df: pd.DataFrame, pair: list, names: dict) -> dict:
    """`df`: a Ticker column and the two measures as decimals."""
    df = df.assign(Asset=[names.get(t, t) for t in df["Ticker"]])
    long = df.melt(id_vars=["Asset", "Ticker"], value_vars=pair,
                   var_name="Measure", value_name="v")
    long["%"] = long["v"] * 100
    return {"pair": long}


RISK_PAIR = ["Weight", "Share of risk"]
MARKET_PAIR = ["Market weight", "Your weight"]


def risk_split_chart(tickers: list):
    """Weight and share of risk of each title: one whose red bar is longer than its
    blue one adds more risk than capital (portfolio_analytics.risk_contributions)."""
    return pair_chart(len(tickers), RISK_PAIR, [WEIGHT_COLOR, RISK_COLOR],
                      "% of the capital / % of the portfolio volatility", tickers)


def market_weights_chart(size: int):
    """Black-Litterman: the weights of the market and those of the portfolio."""
    return pair_chart(size, MARKET_PAIR, SERIES_COLORS[::-1], "% of the capital")


def correlation_heatmap(corr: pd.DataFrame, names: dict):
    """Correlation matrix as a heat map (blue −1 … white 0 … red +1), with the
    values written in the cells when they fit. Every row has its name; the
    columns, in the same order, up to 14 titles (then as many as fit)."""
    n = len(corr)
    tickers = list(corr.index)
    # long form without the matrix labels as column names (a ticker may be "A")
    df = pd.DataFrame({"row": np.repeat(tickers, n), "col": np.tile(tickers, n),
                       "rho": corr.to_numpy(float).ravel()})
    df["Pair"] = [f"{names.get(a, a)} ↔ {names.get(b, b)}" for a, b in zip(df["row"], df["col"])]
    base = alt.Chart(df).encode(
        x=alt.X("col:N", sort=tickers, title=None, axis=alt.Axis(
            labelAngle=-45, labelLimit=120, labelFlush=False,
            labelOverlap=False if n <= 14 else "greedy")),
        y=alt.Y("row:N", sort=tickers, title=None, axis=alt.Axis(
            labelLimit=120, labelFlush=False, labelOverlap=False,
            labelFontSize=12 if n <= 34 else 10)))
    cells = base.mark_rect(stroke="white", strokeWidth=1).encode(
        color=alt.Color("rho:Q", scale=alt.Scale(scheme="redblue", domain=[-1, 1], reverse=True),
                        legend=alt.Legend(title="ρ", orient="right", gradientLength=180)),
        tooltip=[alt.Tooltip("Pair:N"), alt.Tooltip("rho:Q", format=".2f", title="ρ")])
    layers = [cells]
    if n <= 14:
        layers.append(base.mark_text(fontSize=11 if n <= 9 else 9).encode(
            text=alt.Text("rho:Q", format=".2f"),
            color=alt.condition("abs(datum.rho) > 0.6", alt.value("#ffffff"),   # on the colour
                                alt.value("#1f1f1f"))))                         # of the cell
    # the names of the columns and the margins take about 95 px: 13 or more for a row
    side = max(220, min(36 * n, 640), 95 + 13 * n)
    return _white(alt.layer(*layers).properties(height=side))


TRACK_POINTS = 2000          # dates drawn at most: the browser stays fast on long samples


def thin_track(curves: pd.DataFrame, most: int = TRACK_POINTS) -> pd.DataFrame:
    """The curves on at most ~`most` evenly spaced dates (all of them when
    fewer), always keeping the first and last date and, for each series, the
    peak and the trough of its maximum drawdown, so the deepest fall is drawn
    exactly. Only the chart is thinned: the figures use every day."""
    dates = pd.Index(curves["Date"].unique())
    if len(dates) <= most:
        return curves
    keep = set(dates[::-(-len(dates) // most)]) | {dates[0], dates[-1]}
    for _, c in curves.groupby("Series", sort=False):
        trough = c.loc[c["Drawdown"].idxmin(), "Date"]
        before = c[c["Date"] <= trough]
        keep |= {trough, before.loc[before["Growth"].idxmax(), "Date"]}
    return curves[curves["Date"].isin(keep)].reset_index(drop=True)


def track_data(curves: pd.DataFrame) -> dict:
    """The thinned curves, with the dates as text: midnight in the time zone of the
    browser, whatever it is."""
    df = thin_track(curves)
    days = np.datetime_as_string(df["Date"].to_numpy("datetime64[s]"))
    return {"curves": df.assign(Date=days)}


def track_chart(labels: list, log: bool = False, drawdown: bool = False):
    """Growth of 1 of each series of `labels` (hover shows the values of the day),
    or with `drawdown` its fall from the running peak (two charts, each as wide
    as the page): track_data."""
    scale = alt.Scale(domain=labels, range=SERIES_COLORS[:len(labels)])
    color = alt.Color("Series:N", scale=scale, legend=alt.Legend(title=None, orient="bottom"))
    hover = alt.selection_point(fields=["Date"], nearest=True, on="pointerover",
                                empty=False, clear="pointerout")
    x = alt.X("Date:T", title=None)
    base = alt.Chart(alt.NamedData("curves"))
    growth = base.mark_line(strokeWidth=2).encode(
        x=x, y=alt.Y("Growth:Q", title="Growth of 1",
                     scale=alt.Scale(type="log" if log else "linear", zero=False,
                                      nice=not log)),
        color=color, strokeDash=alt.condition(alt.datum.Series == labels[0],
                                              alt.value([1, 0]), alt.value([5, 3])))
    tip = [alt.Tooltip("Date:T"), alt.Tooltip("Series:N"),
           alt.Tooltip("Growth:Q", format=".3f"), alt.Tooltip("Drawdown:Q", format=".2%")]
    rule = base.mark_rule(color="#999999").encode(
        x=x, opacity=alt.condition(hover, alt.value(0.6), alt.value(0)), tooltip=tip
    ).add_params(hover)
    dots = growth.mark_point(filled=True, size=40).encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0)))
    dd = base.mark_area(opacity=0.35, line={"strokeWidth": 1}).encode(
        x=x, y=alt.Y("Drawdown:Q", title="Drawdown", axis=alt.Axis(format="%"),
                     stack=None), color=color)
    if drawdown:
        return _white(dd.encode(color=alt.Color("Series:N", scale=scale, legend=None))
                      .properties(height=150))
    return _white(alt.layer(growth, dots, rule).properties(height=280))
