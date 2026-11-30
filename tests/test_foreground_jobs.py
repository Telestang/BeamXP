"""2026-11-07: Old builds finish outputs without changing a newer view/load."""

from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from beamxp.hand_drive_ui import build_and_preview
from beamxp.hand_drive_ui.build_and_preview import BuildAndPreviewMixin
from beamxp.hand_drive_ui.foreground_jobs import begin
from beamxp.hand_drive_ui.worker_handlers import WorkerHandlersMixin


class Harness(BuildAndPreviewMixin, WorkerHandlersMixin):
    def __init__(self, context=None):
        self.context = context if context is not None else object()
        self.vehicle_load_seq = 3
        self.worker_queue = Queue()
        self.status_var = Mock()
        self._set_busy = Mock()
        self._refresh_all = Mock()
        self._show_error = Mock()
        self._handle_build_progress = Mock()
        self._show_structure_concerns = Mock()
        self.callbacks = []
        self.after_idle = self.callbacks.append

    def drain(self):
        while not self.worker_queue.empty():
            self._handle_worker_message(*self.worker_queue.get_nowait())


def result(**extras):
    return SimpleNamespace(plate_summary={}, installed_plates_zip=None, installed_zip=None,
                           package_zip="build.zip", generated_configs=["trim"], **extras)


@pytest.mark.parametrize("change", ["loading", "context", "new_job"])
@pytest.mark.parametrize("kind,payload", [
    ("status", "old status"), ("build_progress", {"message": "old progress"}),
    ("build_success", result()), ("preview_success", "old preview"), ("error", RuntimeError("old error")),
])
def test_old_job_messages_cannot_touch_new_busy_state_or_view(change, kind, payload):
    app = Harness()
    job = begin(app, app.context)
    if change == "loading":
        app.vehicle_load_seq += 1
    elif change == "context":
        app.context = object()
    else:
        begin(app, app.context)
    job.publish(app.worker_queue, kind, payload)
    app.drain()
    for method in (app._set_busy, app.status_var.set, app._refresh_all, app._show_error, app._handle_build_progress):
        method.assert_not_called()


def test_current_job_updates_and_completes_once_then_ignores_late_progress():
    app = Harness()
    app._foreground_preparation_key = "preparing a preview that did not need generated output"
    job = begin(app, app.context)
    job.publish(app.worker_queue, "status", "Building")
    job.publish(app.worker_queue, "build_progress", {"stage": 3})
    job.publish(app.worker_queue, "build_success", result())
    job.publish(app.worker_queue, "status", "late")
    job.publish(app.worker_queue, "error", RuntimeError("late"))
    app.drain()
    app._handle_build_progress.assert_called_once_with({"stage": 3})
    app._set_busy.assert_called_once_with(False, complete=True)
    app._refresh_all.assert_called_once_with()
    assert app.status_var.set.call_args.args == ("Built build.zip; 1 config(s)",)
    app._show_error.assert_not_called()
    assert app._foreground_preparation_key is None


@pytest.mark.parametrize("new_load", [False, True])
def test_deferred_build_review_is_scoped_to_its_finished_job(new_load):
    app = Harness()
    job = begin(app, app.context)
    concerns = {"count": 1}
    job.publish(app.worker_queue, "build_success", result(structure_concerns=concerns))
    app.drain()
    if new_load:
        app.vehicle_load_seq += 1
    app.callbacks[0]()
    assert app._show_structure_concerns.called is not new_load


def test_build_still_finishes_original_snapshot_when_a_new_load_starts(monkeypatch):
    app = Harness()
    context, conversion = app.context, {"parts": {"mesh": {"mode": "mirror"}}}
    job = begin(app, context)

    def build(captured_context, captured_conversion, **options):
        assert captured_context is context and captured_conversion is conversion
        app.vehicle_load_seq += 1
        assert options.get("progress") is None
        options["progress_events"]({"stage": 8, "stage_total": 8, "message": "Packaging old build"})
        return result()

    work = Mock(side_effect=build)
    monkeypatch.setattr(build_and_preview.core, "build_batch", work)
    app._build_worker(context, conversion, False, None, None, job)
    work.assert_called_once()
    assert app.worker_queue.qsize() == 2
    app.drain()
    app._set_busy.assert_not_called()
    app.status_var.set.assert_not_called()


def test_blender_still_writes_and_launches_captured_preview_after_source_change(tmp_path, monkeypatch):
    context = SimpleNamespace(project_dir=tmp_path)
    app = Harness(context)
    conversion = {"parts": {}}
    job = begin(app, context)
    app.vehicle_load_seq += 1
    app.context = object()
    app._preview_needs_generated_output = lambda *_: False
    monkeypatch.setattr(build_and_preview.core, "output_config_sources", lambda *_: {"trim_rhd": "trim"})
    payload = Mock(return_value={"instances": []})
    monkeypatch.setattr(build_and_preview.core, "full_vehicle_preview_payload", payload)
    launch = Mock()
    monkeypatch.setattr(build_and_preview.subprocess, "Popen", launch)
    app._blender_preview_worker(context, conversion, "blender.exe", "trim_rhd", None, job)
    assert payload.call_args.args[:3] == (context, conversion, "trim")
    launch.assert_called_once()
    assert next((tmp_path / "blender_preview").glob("*/blender_preview_payload.json")).is_file()
    app.drain()
    app._set_busy.assert_not_called()
    app.status_var.set.assert_not_called()


def test_blender_error_is_scoped_and_only_current_error_releases_busy_state(tmp_path, monkeypatch):
    app = Harness(SimpleNamespace(project_dir=tmp_path))
    monkeypatch.setattr(build_and_preview.core, "output_config_sources", lambda *_: {})
    job = begin(app, app.context)
    app._blender_preview_worker(app.context, {}, "blender.exe", "missing", None, job)
    app.drain()
    app._set_busy.assert_called_once_with(False, complete=False)
    app._show_error.assert_called_once()
