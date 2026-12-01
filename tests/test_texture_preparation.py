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


def test_binding_diagnostics_preserve_frozen_layer_sharing_without_aliasing_bindings():
    from dataclasses import asdict, replace

    from beamxp.texture_preparation import _binding_snapshot
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
    from mesh_segmentation_transform.beamxp_transform_sym_mesh_POC import (
        ArchiveMaterialPreviewLayer,
    )

    layers = (ArchiveMaterialPreviewLayer("colour", (1., .5, .25, 1.), "opacity"),)
    first = rhd.MaterialTextureLayerBinding("dash", "interior", "materials", "colour", "colour", layers)
    second = replace(first, texture_reference="normal", texture_member="normal", kind="normal")
    distinct = replace(first, preview_layers=(replace(layers[0]),))
    snapshots = {}
    a, b, c = (_binding_snapshot(binding, snapshots) for binding in (first, second, distinct))
    assert (a, b, c) == (asdict(first), asdict(second), asdict(distinct))
    assert a is not b and a is not c
    assert a["preview_layers"] is b["preview_layers"]
    assert a["preview_layers"] is not c["preview_layers"]
    assert a["preview_layers"][0] is not c["preview_layers"][0]
    a["texture_member"] = "changed diagnostic"
    a["preview_layers"][0]["base_colour_reference"] = "changed snapshot"
    assert first.texture_member == "colour" and second.texture_member == "normal"
    assert layers[0].base_colour_reference == "colour"
    assert c == asdict(distinct)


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


def test_equivalent_pending_texture_work_finishes_then_uses_latest_placement():
    started, release = Event(), Event()
    completed = Queue()
    calls, corrections = [], []
    context = object()

    def prepare(_context, scene, cancelled, *, on_materials):
        calls.append(scene)
        if scene == "old placement":
            started.set()
            assert release.wait(3)
            assert not cancelled.is_set()
            corrections.append("shared pixels")
            on_materials({"progress_only": True, "progress_fraction": .6})
        assert corrections == ["shared pixels"]
        return scene

    worker = LatestTexturePreparation(lambda *args: completed.put(args), prepare, progressive=True)
    try:
        worker.submit("A", context, "old placement", reuse_key="same inputs")
        assert started.wait(3)
        worker.submit("B", context, "intermediate placement", reuse_key="same inputs")
        worker.submit("C", context, "latest placement", reuse_key="same inputs")
        release.set()
        assert completed.get(timeout=3) == ("C", {"progress_only": True, "progress_fraction": .6}, None)
        assert completed.get(timeout=3) == ("C", "latest placement", None)
        assert calls == ["old placement", "latest placement"]
        assert completed.empty()
    finally:
        release.set()
        worker.close()


def test_changed_texture_inputs_cancel_work_even_with_same_context():
    started, release = Event(), Event()
    completed = Queue()
    context = object()

    def prepare(_context, scene, cancelled):
        if scene == "old":
            started.set()
            assert release.wait(3)
            assert cancelled.is_set()
        return scene

    worker = LatestTexturePreparation(lambda *args: completed.put(args), prepare)
    try:
        worker.submit("A", context, "old", reuse_key="old correction")
        assert started.wait(3)
        worker.submit("B", context, "new", reuse_key="changed correction")
        release.set()
        assert completed.get(timeout=3) == ("B", "new", None)
        assert completed.empty()
    finally:
        release.set()
        worker.close()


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


def test_ui_worker_publishes_only_finished_textures(monkeypatch):
    started, release = Event(), Event()
    final = {"render_materials": ["finished"], "errors": (), "pending": False}

    def prepare(_context, _scene, _cancelled, *, on_materials=None, on_correction_progress):
        if on_materials is not None:
            on_materials({"render_materials": ["partial"], "pending": True})
        on_correction_progress({"progress_only": True, "correction_progress": {
            "phase": "correct_textures", "current": 1, "total": 3}})
        started.set()
        assert release.wait(3)
        return final

    monkeypatch.setattr("beamxp.hand_drive_ui.texture_preparation.prepare_textured_scene", prepare)
    app = Harness()
    app._texture_preparer = None
    app.worker_queue, app.viewer, app.busy_progress = Queue(), Mock(), Mock()
    scene = SimpleNamespace(texture_sources=(TextureSource("source.zip", "car.dae", ("dash",)),))
    try:
        app._schedule_texture_preparation(scene)
        assert started.wait(3)
        assert app._texture_preparer.busy
        kind, payload = app.worker_queue.get(timeout=3)
        assert kind == "texture_preparation_done"
        app._handle_texture_preparation_done(payload)
        app.viewer.set_correction_status.assert_called_with("Texture correction — 1/3 groups complete")
        assert app.worker_queue.empty()
        app.viewer.set_texture_correction_pending.assert_called_once_with(None)
        app.viewer.set_texture_materials.assert_not_called()
        assert not app.busy_progress.mock_calls
        release.set()
        kind, payload = app.worker_queue.get(timeout=3)
        assert kind == "texture_preparation_done"
        app._handle_texture_preparation_done(payload)
        app.viewer.set_texture_materials.assert_called_once_with(["finished"], pending=False)
        assert not app._texture_preparer.busy
        assert app.worker_queue.empty()
    finally:
        release.set()
        app._texture_preparer.close()
        app._texture_preparer._thread.join(timeout=3)


def test_geometry_request_detaches_stale_results_without_cancelling_textures_or_touching_progress():
    app = Harness()
    app.viewer = Mock()
    app._set_texture_activity = Mock()
    app._reset_progress = Mock()
    app._advance_progress = Mock()
    app._texture_progress_running = True
    app._texture_preparation_key = old_key = (id(app.context), "old source", 1)
    app.texture_preparation_result = {"old": True}
    app._begin_preview_update("new placement")
    app._texture_preparer.cancel.assert_not_called()
    app._set_texture_activity.assert_called_once_with(True)
    app.viewer.set_texture_pending.assert_called_once_with(True)
    app._reset_progress.assert_not_called()
    app._advance_progress.assert_not_called()
    assert app._preview_geometry_pending
    assert app._texture_preparation_key is None
    app._handle_texture_preparation_done((old_key, {"scene": object(), "errors": ()}, None))
    app.viewer.show_scene.assert_not_called()
    app._begin_preview_update("new placement")
    app._reset_progress.assert_not_called()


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
