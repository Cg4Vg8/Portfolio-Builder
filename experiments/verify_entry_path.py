"""
End-to-end check of the Markowitz tab on a COPY of the local cache, with the
network disabled and saved analyses in a temporary folder (the original cache
and portfolios/ are only read):

  open the tab -> default titles, period, currency -> Calculate frontier ->
  the global minimum-variance portfolio is selected -> move the target ->
  chart markers, metrics and weights follow the precomputed point -> change the
  titles -> the result is discarded -> portfolios/try_1.json is still readable.

Usage (from the project folder):
  .venv-local\\Scripts\\python.exe experiments\\verify_entry_path.py
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    t0 = time.time()
    tmp = Path(tempfile.mkdtemp(prefix="po_entry_"))
    shutil.copytree(ROOT / "cache", tmp / "cache")
    (tmp / "portfolios").mkdir()
    for src in ("try_1.json", "try_1.json.recovered"):       # the oldest saved format
        if (ROOT / "portfolios" / src).exists():
            shutil.copy(ROOT / "portfolios" / src, tmp / "portfolios" / "try_1.json")
            break
    os.environ["OHLCV_PORTFOLIOS_DIR"] = str(tmp / "portfolios")
    real_connect = socket.socket.connect

    def guarded(self, address):          # loopback only (asyncio's internal socket pair)
        host = address[0] if isinstance(address, tuple) else address
        if host in ("127.0.0.1", "::1", "localhost"):
            return real_connect(self, address)
        raise RuntimeError("network access is disabled in this check")
    socket.socket.connect = guarded
    import cache_store as cs
    cs.CACHE_DIR = tmp / "cache"
    import pyarrow as pa
    from streamlit.testing.v1 import AppTest

    def step(msg):
        print(f"{time.time() - t0:6.1f}s  {msg}", flush=True)

    def markers(at):
        c = next(c for c in at.get("vega_lite_chart")
                 if "Estimated annual volatility" in c.proto.spec)
        for d in c.proto.datasets:
            f = pa.ipc.open_stream(bytes(d.data.data)).read_pandas()
            if "Label" in f.columns:
                return f
        return None

    def metric(at, label):
        return next(m.value for m in at.metric if m.label == label)

    at = AppTest.from_file(str(ROOT / "ohlcv_app.py"), default_timeout=900)
    at.run()
    assert not at.exception, at.exception
    sel = at.multiselect(key="mk_assets").value
    step(f"tab opened: {len(sel)} titles preselected, {at.date_input(key='mk_start').value} → "
         f"{at.date_input(key='mk_end').value}, currency {at.selectbox(key='mk_base').value}")
    t1 = time.time()
    at.button(key="btn_frontier").click().run()
    assert not at.exception, at.exception
    err = [e.value for e in at.error]
    assert not err, err
    res = at.session_state["mk_frontier"]
    f, panel = res["frontier"], res["panel"]
    step(f"Calculate frontier: {time.time() - t1:.1f}s (whole script run) · prices "
         f"{panel.prices.index[0].date()} → {panel.prices.index[-1].date()}, T = {panel.T} "
         f"returns · {len(f.ok_points)}/{len(f.points)} points, "
         f"{sum(p.certified for p in f.points)} certified, {len(f.failed)} failed")
    gmv = f.gmv
    top = gmv.weights.sort_values(ascending=False).head(4)
    step(f"GMV selected: return {metric(at, 'Estimated annual return')}, volatility "
         f"{metric(at, 'Estimated annual volatility')}; weights "
         + ", ".join(f"{t} {w:.2%}" for t, w in top.items())
         + f"; markers {list(markers(at)['Label'])}")
    assert metric(at, "Estimated annual return") == f"{gmv.ret:.2%}"
    sl = at.select_slider(key="mk_target")
    k = len(sl.options) // 2
    t1 = time.time()
    sl.set_value(sl.options[k]).run()
    assert not at.exception, at.exception
    p = f.ok_points[k]
    m = markers(at)
    assert at.session_state["mk_frontier"]["frontier"] is f
    assert metric(at, "Estimated annual return") == f"{p.ret:.2%}"
    assert abs(m["Volatility"].iloc[1] - p.vol) == 0 and abs(m["Return"].iloc[1] - p.ret) == 0
    w = next(d.value for d in at.dataframe if "Weight" in d.value.columns)
    assert list(w["Weight"].iloc[:-1]) == list(p.weights.sort_values(ascending=False,
                                                                     kind="mergesort"))
    step(f"target {sl.options[k]}: return {p.ret:.2%}, volatility {p.vol:.2%}, "
         f"{int((p.weights > 0).sum())} titles held, total {w['Weight'].iloc[-1]:.6f}; "
         f"markers {list(m['Label'])} ({time.time() - t1:.1f}s)")
    last = f.ok_points[-1]
    step(f"highest-return end: {last.ret:.2%} = max μ {float(f.mu.max()):.2%} "
         f"({f.mu.idxmax()}), volatility {last.vol:.2%}")
    at.multiselect(key="mk_assets").set_value(sel[:-1]).run()
    assert "mk_frontier" not in at.session_state
    step("titles changed: frontier discarded, "
         + next(i.value for i in at.info if "discarded" in i.value)[:60] + "…")
    labels = [e.label for e in at.expander]
    step("try_1.json readable in Saved portfolios: "
         + str(any("try_1" in lb for lb in labels)))
    shutil.rmtree(tmp, ignore_errors=True)
    if tmp.exists():
        print(f"note: temporary copy left at {tmp} (files still in use); safe to delete")


if __name__ == "__main__":
    main()
