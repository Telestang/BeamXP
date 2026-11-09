"""2026-11-08: Tk shutdown waits asynchronously for child handle cleanup."""

import gc
import weakref
from concurrent.futures import CancelledError
from queue import Queue
from threading import Event
from unittest.mock import Mock

import pytest

from beamxp import preparation_process
from beamxp.hand_drive_ui.conversion_preparation import ConversionPreparationMixin


class Harness(ConversionPreparationMixin):
    def __init__(self):
        self.context = object()
        self.conversion = {"revision": 1}
        self.worker_queue = Queue()


@pytest.mark.parametrize("adopted", [False, True])
def test_shutdown_tracks_active_and_settled_adopted_service_until_process_cleanup(monkeypatch, adopted):
    started, finish, cleanup_started, cleanup_release = Event(), Event(), Event(), Event()

    class Process:
        def __call__(self, _context, _conversion, cancelled, _progress):
            started.set()
            if adopted:
                assert finish.wait(3)
                return {"ready": True}
            assert cancelled.wait(3)
            raise CancelledError()

        def close(self):
            cleanup_started.set()
            assert cleanup_release.wait(3)

    monkeypatch.setattr(preparation_process, "ProcessPreparation", lambda _: Process())
    app = Harness()
    service = app._conversion_preparation_service()
    try:
        if adopted:
            future = app._adopt_conversion_preparation(app.context, app.conversion)
            assert started.wait(3)
            finish.set()
            assert future.result(timeout=3) == {"ready": True}
            assert cleanup_started.wait(3)
            assert not app._conversion_preparation_leases.services
            assert app._conversion_preparer is None
        else:
            future = service.submit(app.context, app.conversion)
            assert started.wait(3)
        with monkeypatch.context() as no_join:
            no_join.setattr(service._thread, "join", Mock(side_effect=AssertionError("Tk joined a worker")))
            app._close_conversion_preparation()
            assert cleanup_started.wait(3)
            assert not service.closed
            assert not app._conversion_preparation_shutdown_complete()
        cleanup_release.set()
        service._thread.join(timeout=3)
        assert service.closed
        assert app._conversion_preparation_shutdown_complete()
        if not adopted:
            with pytest.raises(CancelledError):
                future.result(timeout=3)
        reference = weakref.ref(service)
        del service, future
        gc.collect()
        assert reference() is None
        assert not app._conversion_preparation_services
    finally:
        finish.set()
        cleanup_release.set()
        app._close_conversion_preparation()
        for candidate in tuple(app._conversion_preparation_services):
            candidate._thread.join(timeout=3)
