"""2026-11-09: Shared preparation survives cancelled and terminated writers."""

import multiprocessing
import time
from concurrent.futures import CancelledError
from threading import Event

import pytest

from beamxp.core.artifact_lock import preparation_lock


def hold_lock(directory, ready):
    with preparation_lock(directory, "shared"):
        ready.set()
        time.sleep(30)


def test_cross_process_wait_can_cancel_and_process_death_releases_lock(tmp_path):
    spawn = multiprocessing.get_context("spawn")
    ready = spawn.Event()
    process = spawn.Process(target=hold_lock, args=(tmp_path, ready), daemon=True)
    process.start()
    try:
        assert ready.wait(10)
        with preparation_lock(tmp_path, "shared", blocking=False) as acquired:
            assert not acquired
        checked = Event()

        def check():
            if checked.is_set():
                raise CancelledError()
            checked.set()

        with pytest.raises(CancelledError), preparation_lock(tmp_path, "shared", check):
            pytest.fail("adopted unfinished work")
        process.terminate()
        process.join(5)
        assert not process.is_alive()
        with preparation_lock(tmp_path, "shared", blocking=False) as acquired:
            assert acquired
    finally:
        if process.is_alive():
            process.terminate()
        process.join(5)
        process.close()
