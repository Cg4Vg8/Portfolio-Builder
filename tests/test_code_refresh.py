"""A new version of the code on the server is loaded without a restart (code_refresh)."""
import importlib
import os
import sys
import threading

import pytest

import code_refresh


@pytest.fixture
def app_folder(tmp_path, monkeypatch):
    """A folder with one module of its own, imported, and its own state."""
    (tmp_path / "refresh_probe.py").write_text("VERSION = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(code_refresh, "ROOT", tmp_path.resolve())
    state = {"seen": code_refresh._sources(), "lock": threading.Lock()}
    monkeypatch.setattr(code_refresh, "_state", lambda: state)
    importlib.invalidate_caches()
    yield tmp_path
    sys.modules.pop("refresh_probe", None)


def probe():
    return importlib.import_module("refresh_probe")


def publish(folder, version):
    """As git does: the file is replaced by a new one, with a new date."""
    new = folder / "refresh_probe.tmp"
    new.write_text(f"VERSION = {version}\n")
    os.utime(new, (2_000_000_000 + version,) * 2)
    os.replace(new, folder / "refresh_probe.py")


def test_changed_code_is_read_again_once(app_folder):
    assert probe().VERSION == 1 and not code_refresh.check()
    publish(app_folder, 2)
    assert probe().VERSION == 1                                       # the old one, in memory
    assert code_refresh.check() and probe().VERSION == 2
    new = probe()
    assert not code_refresh.check() and probe() is new                # nothing else changed


def test_a_new_file_counts_and_other_files_do_not(app_folder):
    (app_folder / "data.csv").write_text("1")
    assert not code_refresh.check()                                   # the daily data update
    (app_folder / "refresh_other.py").write_text("")
    assert code_refresh.check()


def test_waits_for_an_import_in_progress(app_folder, monkeypatch):
    old = probe()
    publish(app_folder, 2)
    monkeypatch.setattr(old.__spec__, "_initializing", True, raising=False)
    assert not code_refresh.check() and sys.modules["refresh_probe"] is old
    monkeypatch.setattr(old.__spec__, "_initializing", False, raising=False)
    assert code_refresh.check() and probe().VERSION == 2              # at the next run


def test_libraries_and_the_entry_script_stay():
    import cache_store
    names = code_refresh._loaded()
    assert names["cache_store"] is cache_store
    assert not {"streamlit", "pandas", "__main__", "code_refresh"} & set(names)
