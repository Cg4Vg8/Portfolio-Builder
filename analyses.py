"""
Saved analyses (JSON files in the portfolios/ folder). Files from older
versions (weights + a few metrics) are read as well.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd


def portfolios_dir() -> Path:
    """Folder of the saved analyses (OHLCV_PORTFOLIOS_DIR lets the tests use a
    temporary folder; read at every call)."""
    d = Path(os.environ.get("OHLCV_PORTFOLIOS_DIR") or Path(__file__).parent / "portfolios")
    d.mkdir(exist_ok=True)
    return d


def _slug(name: str) -> str:
    """Turn an analysis name into a safe file stem."""
    keep = [c if (c.isalnum() or c in "-_ ") else "_" for c in name.strip()]
    return "".join(keep).replace(" ", "_") or "allocation"


def save_allocation(name: str, data: dict) -> str:
    """Persist an analysis (weights + metadata + report) to a JSON file; returns
    the file stem. Values that JSON cannot hold are written as strings."""
    payload = dict(data)
    payload["name"] = name
    payload["saved_at"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    stem = _slug(name)
    if "snapshot" not in payload:       # a snapshot left by an earlier save no longer applies
        (portfolios_dir() / f"{stem}.snapshot.parquet").unlink(missing_ok=True)
    (portfolios_dir() / f"{stem}.json").write_text(json.dumps(payload, indent=2, default=str))
    return stem


def stem_for(name: str) -> str:
    """File stem save_allocation uses for `name`."""
    return _slug(name)


def list_allocations() -> list:
    """File stems of the saved analyses."""
    return sorted(p.stem for p in portfolios_dir().glob("*.json"))


def load_allocation(stem: str) -> dict:
    return json.loads((portfolios_dir() / f"{stem}.json").read_text())


def delete_allocation(stem: str):
    (portfolios_dir() / f"{stem}.json").unlink(missing_ok=True)
    (portfolios_dir() / f"{stem}.snapshot.parquet").unlink(missing_ok=True)
