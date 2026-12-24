"""Readability helpers of ui.py: wrapped (never cut) labels, one format for
timestamps and percentages, percentages shown ×100 on a copy only."""
from pathlib import Path

import pandas as pd
from conftest import app_sources

from app import ui

ROOT = Path(__file__).resolve().parents[1]


def test_style_wraps_metrics_labels_and_buttons_instead_of_cutting_them():
    for target in ("stMetricValue", "stMetricLabel", "stWidgetLabel", "button"):
        assert target in ui.STYLE
    assert "white-space:normal" in ui.STYLE and "text-overflow:clip" in ui.STYLE
    assert "[data-testid='stCaptionContainer']{opacity:.8}" in ui.STYLE  # 7.2:1 on light
    assert '[data-testid="stMultiSelectTagsContainer"]{flex-wrap:wrap' in ui.STYLE  # chips
    assert '[data-testid="stMultiSelectTagsContainer"] span{white-space:normal' in ui.STYLE


def test_the_css_lives_only_in_ui():
    for f in app_sources():
        if f.name != "ui.py":
            assert "<style>" not in f.read_text(encoding="utf-8"), f.name


def test_fmt_time_is_minutes_without_seconds_or_offset():
    assert ui.fmt_time("2026-12-05T09:09:41.123+01:00") == "2026-12-05 09:09"
    assert ui.fmt_time(pd.Timestamp("2026-01-02 03:04:59")) == "2026-01-02 03:04"
    for missing in (None, "", pd.NaT, float("nan")):
        assert ui.fmt_time(missing) == "—"


def test_percent_view_is_a_display_copy():
    df = pd.DataFrame({"Asset": ["A", "B"], "Weight": [0.25, 0.75], "Amount": [1.0, 3.0]})
    kw = {"column_config": {"Weight": ui.pct_col(), "Amount": ui.money_col()}}
    shown = ui._percent_view(df, kw)
    assert list(shown["Weight"]) == [25.0, 75.0]            # shown as 25.00%
    assert list(shown["Amount"]) == [1.0, 3.0]              # other columns untouched
    assert list(df["Weight"]) == [0.25, 0.75]               # the caller's data unchanged
    assert ui._percent_view(df, {}) is df                   # nothing to convert


def test_cache_metrics_use_wrapping_rows_with_full_timestamps():
    src = (ROOT / "app" / "tab_cache.py").read_text(encoding="utf-8")
    assert "ui.metric_row(" in src and "st.columns(4)" not in src
    assert "ui.fmt_time(" in src and "ui.DATE_FMT" in src
