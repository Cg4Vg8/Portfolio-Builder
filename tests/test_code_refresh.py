"""A new version of the code on the server is loaded without a restart (code_refresh)."""
import importlib
import os
import sys
import threading

import pytest

from app import code_refresh


@pytest.fixture
def app_folder(tmp_path, monkeypatch):
    """A folder with one module and one package of its own, and its own state."""
    package = tmp_path / "refresh_pages"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "page.py").write_text("VERSION = 1\n")
    (tmp_path / "refresh_probe.py").write_text("VERSION = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(code_refresh, "FOLDERS", (tmp_path.resolve(), package.resolve()))
    state = {"seen": code_refresh._sources(), "lock": threading.Lock()}
    monkeypatch.setattr(code_refresh, "_state", lambda: state)
    importlib.invalidate_caches()
    yield tmp_path
    for name in ("refresh_probe", "refresh_pages", "refresh_pages.page"):
        sys.modules.pop(name, None)


def probe():
    return importlib.import_module("refresh_probe")


def publish(folder, version, name="refresh_probe"):
    """As git does: the file is replaced by a new one, with a new date."""
    new = folder / f"{name}.tmp"
    new.write_text(f"VERSION = {version}\n")
    os.utime(new, (2_000_000_000 + version,) * 2)
    os.replace(new, folder / f"{name}.py")


def test_changed_code_is_read_again_once(app_folder):
    assert probe().VERSION == 1 and not code_refresh.check()
    publish(app_folder, 2)
    assert probe().VERSION == 1                                       # the old one, in memory
    assert code_refresh.check() and probe().VERSION == 2
    new = probe()
    assert not code_refresh.check() and probe() is new                # nothing else changed


def test_the_modules_of_a_folder_are_read_again_too(app_folder):
    """A package in memory keeps the modules it has loaded: forgetting only the module
    left the old one in place."""
    def page():
        from refresh_pages import page
        return page
    assert page().VERSION == 1 and not code_refresh.check()
    publish(app_folder / "refresh_pages", 2, "page")
    assert code_refresh.check() and page().VERSION == 2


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
    from data import cache_store
    names = code_refresh._loaded()
    assert names["data.cache_store"] is cache_store and {"app", "data"} <= set(names)
    assert not {"streamlit", "pandas", "__main__", "app.code_refresh"} & set(names)


def test_every_folder_with_code_of_the_app_is_followed():
    """A folder left out would keep its old modules in memory until a restart."""
    root = code_refresh.ROOT
    packages = {p.parent for p in root.glob("*/__init__.py")}
    assert set(code_refresh.FOLDERS) == {root, *packages} and len(packages) == 3
