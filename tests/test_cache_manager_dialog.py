import threading
import time
import tkinter as tk
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from beamxp.hand_drive_ui import cache_manager


@pytest.fixture(scope="module")
def root():
    try:
        window = tk.Tk()
    except tk.TclError as error:
        pytest.skip(f"Tk display unavailable: {error}")
    window.withdraw()
    yield window
    window.destroy()


def until(root, ready):
    deadline = time.monotonic() + 5
    while not ready():
        root.update()
        assert time.monotonic() < deadline, "Cache dialog did not finish"
        time.sleep(.005)


def test_confirmed_multiselection_waits_for_vehicle_workers(root, monkeypatch):
    entries = [SimpleNamespace(key=k, label=k, size_bytes=n) for k, n in
               (("ardente", 1024), ("percheron", 2048), ("@shared", 4096))]
    allowed = threading.Event()
    preparing = threading.Event()
    ui_thread = threading.get_ident()
    store = Mock()
    store.scan.side_effect = [entries, entries[2:]]
    store.clear.return_value = ()

    def wait_ready(check_cancelled):
        assert threading.get_ident() != ui_thread
        preparing.set()
        while not allowed.wait(.01):
            check_cancelled()

    prepare = Mock(return_value=wait_ready)
    done = Mock()
    confirm = Mock(side_effect=[False, True])
    monkeypatch.setattr(cache_manager.messagebox, "askyesno", confirm)
    dialog = cache_manager.open_cache_manager(root, store=store, labels={"percheron": "Cherrier Percheron"},
                                              deletion_note=lambda keys: "The current vehicle will close.",
                                              prepare_clear=prepare, on_clear_done=done)
    dialog.withdraw()
    until(root, lambda: len(dialog.entries) == 3)
    assert dialog.tree.set("percheron", "vehicle") == "Cherrier Percheron"
    assert "7.00 KiB" in dialog.total.get()
    assert dialog.tree.set("ardente", "share") == "14.3%"
    dialog.tree.selection_set(("ardente", "percheron"))
    selected = dialog.tree.selection()
    root.update()
    assert "3.00 KiB" in dialog.selection_size.get()
    dialog.delete.invoke()
    assert "The current vehicle will close." in confirm.call_args.args[1]
    prepare.assert_not_called()
    done.assert_not_called()
    store.clear.assert_not_called()
    dialog.delete.invoke()
    try:
        until(root, preparing.is_set)
        prepare.assert_called_once_with(selected)
        done.assert_not_called()
        store.clear.assert_not_called()
    finally:
        allowed.set()
    until(root, lambda: list(dialog.entries) == ["@shared"])
    assert store.clear.call_args.args == (selected,)
    done.assert_called_once_with()
    assert "4.00 KiB" in dialog.total.get()
    assert dialog.delete.instate(["disabled"])
    dialog.request_close()


@pytest.mark.parametrize("launch_fails", [False, True])
def test_clear_releases_guard_before_close_even_when_cancelled(root, monkeypatch, launch_fails):
    store = Mock()
    store.scan.return_value = (SimpleNamespace(key="one", label="One", size_bytes=100),)
    events = []

    def wait_ready(check_cancelled):
        while True:
            check_cancelled()
            time.sleep(.005)

    dialog = cache_manager.open_cache_manager(root, store=store, prepare_clear=lambda _: wait_ready,
                                              on_clear_done=lambda: events.append("released"),
                                              on_close=lambda: events.append("closed"))
    dialog.withdraw()
    until(root, lambda: bool(dialog.entries))
    dialog.tree.selection_set(("one",))
    root.update()
    monkeypatch.setattr(cache_manager.messagebox, "askyesno", lambda *a, **kw: True)
    if launch_fails:
        monkeypatch.setattr(dialog.executor, "submit", Mock(side_effect=RuntimeError("worker unavailable")))
    dialog.delete.invoke()
    assert events == (["released"] if launch_fails else [])
    dialog.request_close()
    until(root, lambda: "closed" in events)
    assert events == ["released", "closed"]
    store.clear.assert_not_called()
