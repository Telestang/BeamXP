"""2026-11-19: Foreground completion preserves matching preview texture work."""

from queue import Queue
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from beamxp.hand_drive_ui.build_and_preview import BuildAndPreviewMixin
from beamxp.hand_drive_ui.foreground_jobs import begin
from beamxp.hand_drive_ui.texture_preparation import TexturePreparationMixin
from beamxp.hand_drive_ui.worker_handlers import WorkerHandlersMixin
from beamxp.texture_preparation import LatestTexturePreparation, TextureSource


class Harness(TexturePreparationMixin, BuildAndPreviewMixin, WorkerHandlersMixin):
    def __init__(self):
        self.context = object()
        self.snapshot = 'recipe'
        self.worker_running = False
        self.viewer_supports_scene = self.variant_detection_complete = True
        self.mesh_scene_hash, self.mesh_scene_running = self.snapshot, False
        scene = SimpleNamespace(texture_sources=(TextureSource('source.zip', 'car.dae', ('dash',)),),
                                preview_snapshot=self.snapshot)
        self.viewer = SimpleNamespace(scene=scene, set_texture_pending=Mock(), set_texture_materials=Mock(),
            set_texture_correction_pending=Mock(), set_correction_status=Mock(), show_scene=self.show_scene)
        self._preview_update_key = id(self.context), self.snapshot
        self._preview_pending_meshes = frozenset({'dash'})
        self._preview_geometry_pending = False
        self._texture_preparer = Mock()
        self.worker_queue = Queue()
        self._refresh_vehicle_control_state = Mock()
        self._refresh_preview_dependent_part_cells = Mock()
        self._refresh_viewer = Mock()
        self.status_var, self._show_error = Mock(), Mock()

    def show_scene(self, scene, **_options):
        self.viewer.scene = scene

    def _mesh_scene_snapshot(self):
        return self.snapshot

    def _refresh_all(self):
        self._schedule_mesh_scene(immediate=True)

    def start(self):
        job = begin(self, self.context)
        self._set_busy(True, preserve_preparation=True)
        return job

    def finish(self, job, kind='build_success'):
        result = SimpleNamespace(plate_summary={}, installed_plates_zip=None, installed_zip=None,
                                 package_zip='build.zip', generated_configs=['trim'])
        self._handle_worker_message('foreground_event', (job, kind, result))


def completed(scene=None):
    return {'render_materials': ['corrected'], 'errors': (), 'pending': False,
            'correction_status': 'Texture corrections ready', **({'scene': scene} if scene else {})}


@pytest.mark.parametrize('kind', ['build_success', 'build_cancelled', 'error', 'preview_success'])
def test_completed_preview_survives_foreground_finish_without_submission_or_upload(kind):
    app = Harness()
    initial = app.viewer.scene
    app._schedule_texture_preparation(initial)
    key = app._texture_preparation_key
    corrected = SimpleNamespace(texture_sources=initial.texture_sources, preview_snapshot=app.snapshot)
    result = completed(corrected)
    app._handle_texture_preparation_done((key, result, None))
    app._texture_preparer.reset_mock()
    app.viewer.set_texture_materials.reset_mock()
    for _ in range(2):
        job = app.start()
        assert app._texture_preparation_key is None
        app.finish(job, kind)
        assert app._texture_preparation_key == key
        assert app.texture_preparation_result is result
        assert app.viewer.scene is corrected
    app._texture_preparer.submit.assert_not_called()
    app._texture_preparer.cancel.assert_not_called()
    app.viewer.set_texture_materials.assert_not_called()


@pytest.mark.parametrize('during_build', [False, True])
def test_running_shared_work_finishes_once_across_foreground_build(during_build):
    app = Harness()
    started, release = Event(), Event()
    calls = []
    result = completed()

    def prepare(_context, _scene, cancelled):
        calls.append(_scene)
        started.set()
        assert release.wait(5) and not cancelled.is_set()
        return result

    app._texture_preparer = LatestTexturePreparation(
        lambda *args: app.worker_queue.put(('texture_preparation_done', args)), prepare=prepare)
    try:
        app._schedule_texture_preparation(app.viewer.scene)
        assert started.wait(3)
        key = app._texture_preparation_key
        job = app.start()
        if not during_build:
            app.finish(job)
        release.set()
        kind, payload = app.worker_queue.get(timeout=3)
        app._handle_worker_message(kind, payload)
        if during_build:
            assert app.texture_preparation_result is None
            app.viewer.set_texture_materials.assert_not_called()
            app.finish(job)
        assert app._texture_preparation_key == key
        assert app.texture_preparation_result is result
        assert len(calls) == 1
        app.viewer.set_texture_materials.assert_called_once_with(['corrected'], pending=False)
        assert app.worker_queue.empty()
    finally:
        release.set()
        app._texture_preparer.close()
        app._texture_preparer._thread.join(timeout=3)


@pytest.mark.parametrize('change', ['recipe', 'scene', 'vehicle', 'cancel'])
def test_suspended_results_are_discarded_when_the_view_changes(change):
    app = Harness()
    app._schedule_texture_preparation(app.viewer.scene)
    key = app._texture_preparation_key
    app.start()
    app._handle_texture_preparation_done((key, completed(), None))
    if change == 'recipe':
        app.snapshot = 'new recipe'
    elif change == 'scene':
        app.viewer.scene = SimpleNamespace()
    elif change == 'vehicle':
        app.context = object()
    else:
        app._cancel_texture_preparation()
    app._set_busy(False)
    assert app._suspended_texture_preparation is None
    assert app._texture_preparation_key is None
    app.viewer.set_texture_materials.assert_not_called()


def test_failed_suspended_work_reports_failure_and_allows_retry():
    app = Harness()
    app._schedule_texture_preparation(app.viewer.scene)
    key = app._texture_preparation_key
    app.start()
    app._handle_texture_preparation_done((key, None, 'failed'))
    app._set_busy(False)
    assert app._texture_preparation_key is None
    app.viewer.set_correction_status.assert_called_with('Correction failed: failed')
    app._schedule_mesh_scene(immediate=True)
    assert app._texture_preparer.submit.call_count == 2
