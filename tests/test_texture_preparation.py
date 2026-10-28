"""2026-10-26: Source selection and cancellation keep preparation off the UI."""

from concurrent.futures import CancelledError
from queue import Queue
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

from beamxp.hand_drive_ui.texture_preparation import TexturePreparationMixin
from beamxp.texture_preparation import (
    LatestTexturePreparation,
    TextureSource,
    sources_from_payload,
)


def test_sources_follow_resolved_node_names_and_material_scope():
    payload = {"dae_files": [{"zip": "source.zip", "dae_path": "vehicles/car/body.dae"}], "instances": [
        {"dae": 0, "mesh": "door", "node": "replacement", "node_names": ["replacement", "replacement_alias"]},
        {"dae": 0, "mesh": "seat", "node": "seat"},
        {"dae": 8, "mesh": "bad", "node": "bad"},
    ]}
    assert sources_from_payload(payload, {"door"}) == (
        TextureSource("source.zip", "vehicles/car/body.dae", ("replacement", "replacement_alias", "seat"),
                      ("replacement", "replacement_alias")),)


def test_only_latest_request_runs_and_stale_result_is_not_published():
    started, release = Event(), Event()
    completed = Queue()
    calls = []

    def prepare(context, sources, cancelled):
        calls.append(context)
        if context == "A":
            started.set()
            assert release.wait(3)
            if cancelled.is_set():
                raise CancelledError()
        return context

    worker = LatestTexturePreparation(lambda *result: completed.put(result), prepare)
    try:
        worker.submit("A", "A", ())
        assert started.wait(3)
        worker.submit("B", "B", ())
        worker.submit("C", "C", ())
        release.set()
        assert completed.get(timeout=3) == ("C", "C", None)
        assert calls == ["A", "C"]
        assert completed.empty()
    finally:
        release.set()
        worker.close()


def test_close_cancels_running_work_without_publishing():
    started, stopped = Event(), Event()
    completed = Mock()

    def prepare(_context, _sources, cancelled):
        started.set()
        assert cancelled.wait(3)
        stopped.set()
        return "old scene"

    worker = LatestTexturePreparation(completed, prepare)
    worker.submit("A", None, ())
    assert started.wait(3)
    worker.close()
    assert stopped.wait(3)
    worker._thread.join(timeout=3)
    completed.assert_not_called()


def test_materials_can_publish_before_detection_finishes_and_cancel_drops_final():
    completed = Queue()
    release = Event()

    def prepare(_context, _sources, _cancelled, *, on_materials):
        on_materials({"pending": True})
        assert release.wait(3)
        return {"pending": False}

    worker = LatestTexturePreparation(lambda *args: completed.put(args), prepare, progressive=True)
    try:
        worker.submit("A", None, ())
        assert completed.get(timeout=3) == ("A", {"pending": True}, None)
        worker.cancel()
    finally:
        release.set()
        worker.close()
        worker._thread.join(timeout=3)
    assert completed.empty()


def test_preparation_failure_does_not_kill_worker():
    completed = Queue()

    def prepare(context, _sources, _cancelled):
        if context == "bad":
            raise ValueError("broken source")
        return "ready"

    worker = LatestTexturePreparation(lambda *args: completed.put(args), prepare)
    try:
        worker.submit("bad", "bad", ())
        assert completed.get(timeout=3) == ("bad", None, "broken source")
        worker.submit("good", "good", ())
        assert completed.get(timeout=3) == ("good", "ready", None)
    finally:
        worker.close()


class Harness(TexturePreparationMixin):
    def __init__(self):
        self.context = object()
        self.worker_running = False
        self._texture_preparer = Mock()


def test_ui_rejects_stale_results_and_deduplicates_sources():
    app = Harness()
    scene = SimpleNamespace(texture_sources=(TextureSource("source.zip", "car.dae", ("dash",)),))
    app._schedule_texture_preparation(scene)
    app._schedule_texture_preparation(scene)
    assert app._texture_preparer.submit.call_count == 1
    old_key = app._texture_preparation_key
    app._cancel_texture_preparation()
    app._handle_texture_preparation_done((old_key, {"textures": 20, "errors": ()}, None))
    assert app.texture_preparation_result is None
    app.worker_running = True
    app._schedule_texture_preparation(scene)
    assert app._texture_preparer.submit.call_count == 1


def test_cancelled_preparation_never_scans_archives(monkeypatch):
    import pytest

    from beamxp import hand_drive_core as core
    from beamxp.texture_preparation import prepare_preview_textures

    scan = Mock()
    monkeypatch.setattr(core, "texture_correction_asset_archives", scan)
    cancelled = Event()
    cancelled.set()
    with pytest.raises(CancelledError):
        prepare_preview_textures(object(), (), cancelled)
    scan.assert_not_called()


def test_ui_rejects_queued_completion_after_retrying_identical_sources():
    app = Harness()
    scene = SimpleNamespace(texture_sources=(TextureSource("source.zip", "car.dae", ("dash",)),))
    app._schedule_texture_preparation(scene)
    old_key = app._texture_preparation_key
    app._cancel_texture_preparation()
    app._schedule_texture_preparation(scene)
    new_key = app._texture_preparation_key
    app._handle_texture_preparation_done((old_key, None, "old failure"))
    assert app._texture_preparation_key == new_key
    result = {"textures": 1, "errors": ()}
    app._handle_texture_preparation_done((new_key, result, None))
    assert app.texture_preparation_result is result
    app._schedule_texture_preparation(SimpleNamespace(texture_sources=()))
    assert app.texture_preparation_result is None
    assert app._texture_preparation_key is None
