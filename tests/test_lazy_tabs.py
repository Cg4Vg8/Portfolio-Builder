"""
Lazy tabs: only the open tab runs, opening the app reads nothing from the
network, and widget values survive a visit to another tab.
"""
import socket
from pathlib import Path

from streamlit.testing.v1 import AppTest

from conftest import open_tab

APP = str(Path(__file__).resolve().parents[1] / "ohlcv_app.py")


def test_startup_reads_nothing_from_the_network(yahoo, monkeypatch):
    remote = []
    real = socket.socket.connect

    def connect(self, addr, *a, **k):
        if isinstance(addr, tuple) and addr[0] not in ("127.0.0.1", "::1", "localhost"):
            remote.append(addr)
        return real(self, addr, *a, **k)
    monkeypatch.setattr(socket.socket, "connect", connect)
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception and not remote and not yahoo.calls
    for name in ("Cache", "Markowitz", "Saved", "README"):
        open_tab(at, name)
    assert not remote and not yahoo.calls                  # no tab downloads by itself


def test_only_the_open_tab_runs(yahoo):
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert at.session_state["main_tab"].endswith("Download ticker(s)")
    assert not any(m.value.lstrip().startswith("**Contents**") for m in at.markdown)
    open_tab(at, "README")
    assert any(m.value.lstrip().startswith("**Contents**") for m in at.markdown)
    assert not [t for t in at.text_area if t.key == "multi_text"]   # Download tab not run


def test_widget_state_survives_a_tab_switch(yahoo):
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    at.text_area(key="multi_text").set_value("AAPL, MSFT")
    at.button(key="btn_single").click().run()
    open_tab(at, "Markowitz")
    at.selectbox(key="mk_base").set_value("USD").run()
    open_tab(at, "README")
    open_tab(at, "Markowitz")
    assert at.selectbox(key="mk_base").value == "USD"
    open_tab(at, "Download")
    assert at.text_area(key="multi_text").value == "AAPL, MSFT"


def test_goto_tab_opens_the_requested_tab(yahoo):
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    at.text_area(key="multi_text").set_value("AAPL, MSFT")
    at.button(key="btn_single").click().run()
    at.session_state["_goto_tab"] = next(t.label for t in at.tabs if "Markowitz" in t.label)
    at.run()
    assert "Markowitz" in at.session_state["main_tab"]
    assert at.button(key="btn_frontier")
