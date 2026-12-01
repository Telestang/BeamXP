"""2026-11-07: UI edits debounce shared work; Build consumes an exact snapshot."""

from concurrent.futures import Future
from copy import deepcopy
from pathlib import Path
from queue import Queue
from threading import Event, Thread
from unittest.mock import Mock

import pytest

from beamxp.conversion_preparation import ConversionPreparer, snapshot_key
from beamxp.hand_drive_ui import build_and_preview, conversion_preparation
from beamxp.hand_drive_ui.build_and_preview import BuildAndPreviewMixin
from beamxp.hand_drive_ui.conversion_preparation import ConversionPreparationMixin
from beamxp.hand_drive_ui.foreground_jobs import begin
from beamxp.hand_drive_ui.texture_preparation import TexturePreparationMixin
from beamxp.hand_drive_ui.vehicle_workflow import VehicleWorkflowMixin
from beamxp.hand_drive_ui.windowing import WindowingMixin


class Harness(ConversionPreparationMixin, TexturePreparationMixin, BuildAndPreviewMixin):
    def __init__(self):
        self.context = object()
        self.conversion = {
            "fixJbeamStructures": True,
            "parts": {"dashboard": {"mode": "mirror", "viewerSolo": False}},
            "variants": {"manual": {"build": "converted"}, "automatic": {"build": "off"}},
        }
        self.worker_running = False
        self.variant_detection_complete = True
        self._conversion_preparer = Mock()
        self._texture_preparer = Mock()
        self._texture_preparer.busy = False
        self.callbacks, self.cancelled_callbacks = {}, []
        self.next_callback = 0
        self.worker_queue = Queue()
        self.status_var = Mock()
        self.viewer = Mock()
        self._refresh_vehicle_control_state = Mock()
        self._save_app_settings_from_ui = Mock()
        self._commit_delta_from_ui = Mock()

    def after(self, delay, callback):
        self.next_callback += 1
        self.callbacks[self.next_callback] = (delay, callback)
        return self.next_callback

    def after_cancel(self, callback):
        self.cancelled_callbacks.append(callback)
        self.callbacks.pop(callback, None)

    def flush_debounce(self):
        handle = self._conversion_preparation_after
        delay, callback = self.callbacks.pop(handle)
        assert delay == 600
        callback()


def test_jbeam_counts_advance_only_current_foreground_preparation():
    app = Harness()
    app._advance_progress = Mock()
    app._schedule_conversion_preparation()
    key = app._conversion_notification_key()
    progress = {"progress": {"phase": "prepare_jbeam", "current": 2, "total": 4, "message": "2/4"}}
    app._handle_conversion_preparation_done((key, progress, None))
    app._advance_progress.assert_not_called()
    app._foreground_preparation_key = app._conversion_preparation_key
    app._handle_conversion_preparation_done((key, progress, None))
    app._advance_progress.assert_called_once_with(.125)
    app._handle_conversion_preparation_done((key, {"configs": 4}, None))
    assert app._advance_progress.call_args.args == (.25,)
    app._handle_conversion_preparation_done((key, progress, None))
    assert app._advance_progress.call_count == 2


def test_generation_progress_uses_remaining_preparation_share_and_stays_quiet_in_background():
    app = Harness()
    app._advance_progress = Mock()
    app._schedule_conversion_preparation()
    key = app._conversion_notification_key()
    progress = {"progress": {"phase": "prepare_generated", "current": 2, "total": 4,
                             "preparation_fraction": .8, "message": "Preparing configurations 2/4"}}
    app._handle_conversion_preparation_done((key, progress, None))
    app._advance_progress.assert_not_called()
    app._foreground_preparation_key = app._conversion_preparation_key
    app._handle_conversion_preparation_done((key, progress, None))
    app._advance_progress.assert_called_once_with(.2)
    app._handle_conversion_preparation_done((key, {"configs": 4}, None))
    assert app._advance_progress.call_args.args == (.25,)


def test_texture_counts_reach_only_the_adopting_build_status():
    app = Harness()
    app._advance_progress = Mock()
    app._schedule_conversion_preparation()
    key = app._conversion_notification_key()
    progress = {"progress": {"phase": "detect_surgery_glyphs", "current": 1, "total": 2,
                             "message": "Checked glyphs for 1/2 material groups"}}
    app._handle_conversion_preparation_done((key, progress, None))
    app.status_var.set.assert_not_called()
    app._foreground_preparation_key = app._conversion_preparation_key
    begin(app, app.context, cancellable=True)
    app._handle_conversion_preparation_done((key, progress, None))
    app.status_var.set.assert_called_once_with("Stage 1/8 — Glyph detection — 1/2 material groups checked")
    app._handle_conversion_preparation_done((key, {"progress": "Reusing prepared texture correction"}, None))
    app.status_var.set.assert_called_with("Stage 1/8 — Reusing prepared texture correction")
    app._handle_conversion_preparation_done((key, {"progress": {
        "phase": "correct_textures", "completed_groups": 3, "texture_groups": 7, "remaining_corrections": 8,
        "workers": 1}}, None))
    app.status_var.set.assert_called_with("Stage 1/8 — Texture correction — 3/7 groups complete, "
                                         "8 map corrections remaining (1 worker)")
    app._advance_progress.assert_not_called()


@pytest.mark.parametrize("change", ["mesh", "config", "disable_structures", "vehicle"])
def test_latest_edit_replaces_debounce_and_cancels_obsolete_preparation(change):
    app = Harness()
    app._schedule_conversion_preparation()
    old_key, callback = app._conversion_preparation_key, app._conversion_preparation_after
    app._conversion_preparer.reset_mock()
    if change == "mesh":
        app.conversion["parts"]["dashboard"]["translateOffsetY"] = 0.02
    elif change == "config":
        app.conversion["variants"]["automatic"]["build"] = "converted"
    elif change == "disable_structures":
        app.fix_jbeam_structures_var = Mock(get=lambda: False)
        VehicleWorkflowMixin._fix_jbeam_structures_changed(app)
    else:
        app.context = object()
    app._schedule_conversion_preparation()
    assert app._conversion_preparation_key != old_key
    assert callback in app.cancelled_callbacks
    assert len(app.callbacks) == 1
    app._conversion_preparer.cancel.assert_called_once()
    app._conversion_preparer.submit.assert_not_called()
    app.flush_debounce()
    app._conversion_preparer.submit.assert_called_once_with(
        app.context, app.conversion, notification_key=app._conversion_notification_key(),
    )


def test_view_flags_and_duplicate_requests_leave_the_debounce_in_place():
    app = Harness()
    app._schedule_conversion_preparation()
    callback = app._conversion_preparation_after
    app._conversion_preparer.reset_mock()
    app.conversion["parts"]["dashboard"]["viewerSolo"] = True
    app._schedule_conversion_preparation()
    assert app._conversion_preparation_after == callback
    assert app.cancelled_callbacks == []
    app._conversion_preparer.cancel.assert_not_called()


def test_speculative_preparation_waits_for_focused_texture_worker():
    app = Harness()
    app._texture_preparer.busy = True
    app._schedule_conversion_preparation()
    app.flush_debounce()
    app._conversion_preparer.submit.assert_not_called()
    _, resume = app.callbacks.pop(app._conversion_preparation_after)
    app._texture_preparer.busy = False
    resume()
    app._conversion_preparer.submit.assert_called_once()


def test_preparation_resumes_after_detection_delays_a_queued_callback():
    app = Harness()
    app._schedule_conversion_preparation()
    app.variant_detection_complete = False
    app.flush_debounce()
    app._conversion_preparer.submit.assert_not_called()
    app.variant_detection_complete = True
    app._schedule_conversion_preparation()
    assert app._conversion_preparation_after in app.callbacks
    app.flush_debounce()
    app._conversion_preparer.submit.assert_called_once()


def test_vehicle_load_cancels_debounce_and_both_active_preparations():
    app = Harness()
    app._schedule_conversion_preparation()
    callback = app._conversion_preparation_after
    app._conversion_preparer.reset_mock()
    app._set_busy(True)
    assert callback in app.cancelled_callbacks
    assert app._conversion_preparation_key is None
    assert app._conversion_preparation_after is None
    app._conversion_preparer.cancel.assert_called_once()
    app._texture_preparer.cancel.assert_called_once()


def test_build_busy_detaches_preview_presentation_without_cancelling_shared_work():
    app = Harness()
    app._texture_preparation_key = "active texture presentation"
    app._preview_update_key = "active preview"
    app._conversion_preparation_key = snapshot_key(app.context, app.conversion)
    app._set_busy(True, determinate=True, preserve_preparation=True)
    assert app.worker_running
    assert app._texture_preparation_key is None
    assert app._preview_update_key is None
    assert app._conversion_preparation_key == snapshot_key(app.context, app.conversion)
    app.viewer.set_texture_pending.assert_called_once_with(False)
    app._texture_preparer.cancel.assert_not_called()
    app._conversion_preparer.cancel.assert_not_called()


def test_build_before_debounce_captures_exact_context_conversion_and_destination(monkeypatch):
    app = Harness()
    app._save_config_before_build = Mock()
    app._schedule_conversion_preparation()
    callback = app._conversion_preparation_after
    app._conversion_preparer.reset_mock()
    prepared = Future()
    prepared_result = {"configs": 2, "buildPreparation": {"key": "prepared-scope"}}
    prepared.set_result(prepared_result)
    app._conversion_preparer.submit.return_value = prepared
    adopted_service = app._conversion_preparer
    app._mods_folder = lambda: Path("C:/mods")
    app._folder_is_usable = Mock(return_value=True)
    app.mods_folder_var = Mock(get=lambda: "C:/mods")
    app._commit_delta_from_ui = lambda: app.conversion.setdefault("delta", {}).update(magnitude=0.58)
    launched = []

    class CapturedThread:
        def __init__(self, *, target, args, daemon):
            self.target, self.args = target, args
            assert daemon

        def start(self):
            launched.append(self)

    monkeypatch.setattr(build_and_preview.threading, "Thread", CapturedThread)
    build = Mock(return_value="built")
    monkeypatch.setattr(build_and_preview.core, "build_batch", build)
    context = app.context
    app._start_build(install=True)
    app._save_config_before_build.assert_called_once_with()
    assert callback in app.cancelled_callbacks
    assert app._conversion_preparation_after is None
    expected = deepcopy(app.conversion)
    args, options = adopted_service.submit.call_args
    assert args[0] is context
    assert args[1] == expected
    assert args[1] is not app.conversion
    assert options == {"refresh": True, "notification_key": app._conversion_notification_key()}
    adopted_service.cancel.assert_not_called()
    adopted_service.close.assert_called_once_with()
    assert app._conversion_preparer is None
    app._texture_preparer.cancel.assert_not_called()
    app.context = None
    app.conversion["parts"]["dashboard"]["mode"] = "skip"
    app.mods_folder_var.get = Mock(side_effect=AssertionError("Tk read on build worker"))
    launched[0].target(*launched[0].args)
    assert build.call_args.args == (context, expected)
    assert build.call_args.kwargs["mods_folder"] == Path("C:/mods")
    assert build.call_args.kwargs["install"] is True
    assert build.call_args.kwargs["save_project_config"] is False
    assert build.call_args.kwargs["prepared_build"] == prepared_result["buildPreparation"]
    assert app.worker_queue.get_nowait() == ("conversion_preparation_done", (
        app._conversion_notification_key(), prepared_result, None))
    assert app.worker_queue.get_nowait() == ("foreground_event", (app._foreground_job, "build_success", "built"))


@pytest.mark.parametrize("preparation_error", [False, True])
def test_build_waits_for_adopted_preparation_before_writing_outputs(monkeypatch, preparation_error):
    app = Harness()
    waiting = Event()

    class JoinedFuture(Future):
        def result(self, timeout=None):
            waiting.set()
            return super().result(timeout)

    preparation = JoinedFuture()
    build = Mock(return_value="built")
    monkeypatch.setattr(build_and_preview.core, "build_batch", build)
    job = begin(app, app.context)
    worker = Thread(target=app._build_worker,
                    args=(app.context, deepcopy(app.conversion), False, None, preparation, job), daemon=True)
    worker.start()
    try:
        assert waiting.wait(3)
        build.assert_not_called()
        if preparation_error:
            error = ValueError("preparation failed")
            preparation.set_exception(error)
            assert app.worker_queue.get(timeout=3) == ("foreground_event", (job, "error", error))
            build.assert_not_called()
        else:
            preparation.set_result({"configs": 1})
            assert app.worker_queue.get(timeout=3) == ("foreground_event", (job, "build_success", "built"))
            build.assert_called_once()
    finally:
        if not preparation.done():
            preparation.set_result(None)
        worker.join(timeout=3)


def test_stale_results_do_not_replace_current_preparation_or_foreground_progress():
    app = Harness()
    app._schedule_conversion_preparation()
    stale = app._conversion_notification_key()
    app.conversion["parts"]["dashboard"]["mode"] = "move"
    app._schedule_conversion_preparation()
    current = app._conversion_notification_key()
    app._foreground_preparation_key = app._conversion_preparation_key
    app._handle_conversion_preparation_done((stale, {"configs": 9}, None))
    app._handle_conversion_preparation_done((stale, {"progress": "old"}, None))
    assert app._conversion_preparation_result is None
    app.status_var.set.assert_not_called()
    app._handle_conversion_preparation_done((current, {"progress": "current"}, None))
    app.status_var.set.assert_called_once_with("current")
    app._handle_conversion_preparation_done((current, {"configs": 1}, None))
    assert app._conversion_preparation_result == {"configs": 1}
    assert app._foreground_preparation_key is None


def test_returning_to_same_revision_rejects_previous_attempts_queued_result():
    app = Harness()
    app._schedule_conversion_preparation()
    stale = app._conversion_notification_key()
    app.conversion["parts"]["dashboard"]["mode"] = "move"
    app._schedule_conversion_preparation()
    app.conversion["parts"]["dashboard"]["mode"] = "mirror"
    app._adopt_conversion_preparation(app.context, app.conversion)
    current = app._conversion_notification_key()
    assert stale[1] == current[1]
    assert stale[0] != current[0]
    app._handle_conversion_preparation_done((stale, {"configs": 9}, None))
    app._handle_conversion_preparation_done((stale, {"progress": "obsolete"}, None))
    assert app._conversion_preparation_result is None
    assert app._foreground_preparation_key == current[1]
    app.status_var.set.assert_not_called()
    app._handle_conversion_preparation_done((current, {"configs": 1}, None))
    assert app._conversion_preparation_result == {"configs": 1}


@pytest.mark.parametrize("pending", ["mesh_scene_running", "mesh_scene_pending", "part_table_running", "mesh_scene_after"])
def test_focused_preview_gets_priority_but_build_can_adopt_immediately(pending):
    app = Harness()
    setattr(app, pending, True)
    app._schedule_conversion_preparation()
    app.flush_debounce()
    app._conversion_preparer.submit.assert_not_called()
    callback = app._conversion_preparation_after
    assert app.callbacks[callback][0] == 150
    adopted_service = app._conversion_preparer
    app._adopt_conversion_preparation(app.context, app.conversion)
    assert callback in app.cancelled_callbacks
    adopted_service.submit.assert_called_once()
    assert app._conversion_preparer is None


def test_new_source_cancellation_does_not_cancel_adopted_build_preparation(monkeypatch):
    app = Harness()
    original_context = app.context
    started, release, fresh_started = Event(), Event(), Event()
    original_cancelled = []
    services = []

    def prepare(context, _conversion, cancelled, _progress):
        if context is original_context:
            original_cancelled.append(cancelled)
            started.set()
            assert release.wait(3)
            assert not cancelled.is_set()
            return {"configs": 1}
        fresh_started.set()
        assert cancelled.wait(3)
        return {"configs": 2}

    def service_factory(completed):
        service = ConversionPreparer(completed, prepare=prepare)
        services.append(service)
        return service

    monkeypatch.setattr(conversion_preparation, "ConversionPreparer", service_factory)
    app._conversion_preparer = None
    service = app._conversion_preparation_service()
    original_future = service.submit(original_context, app.conversion)
    build = Mock(return_value="built")
    monkeypatch.setattr(build_and_preview.core, "build_batch", build)
    build_thread = None
    try:
        assert started.wait(3)
        adopted = app._adopt_conversion_preparation(original_context, deepcopy(app.conversion))
        assert adopted is original_future
        assert app._conversion_preparer is None
        captured = deepcopy(app.conversion)
        job = begin(app, original_context)
        build_thread = Thread(target=app._build_worker,
                              args=(original_context, captured, False, None, adopted, job), daemon=True)
        build_thread.start()
        app.context = object()
        app._set_busy(True)
        fresh_service = app._conversion_preparation_service()
        assert fresh_service is not service
        fresh_service.submit(app.context, app.conversion)
        assert fresh_started.wait(3)
        app._cancel_conversion_preparation()
        assert not original_cancelled[0].is_set()
        assert not adopted.done()
        release.set()
        assert adopted.result(timeout=3) == {"configs": 1}
        build_thread.join(timeout=3)
        build.assert_called_once()
        assert build.call_args.args == (original_context, captured)
        service._thread.join(timeout=3)
        assert not service._thread.is_alive()
        assert not app._conversion_preparation_leases.services
    finally:
        release.set()
        app._close_conversion_preparation()
        if build_thread is not None:
            build_thread.join(timeout=3)
        for candidate in services:
            candidate._thread.join(timeout=3)


@pytest.mark.parametrize("fails", [False, True])
def test_adopted_service_closes_on_success_or_failure_and_publishes_once(fails):
    app = Harness()
    future = Future()
    service = app._conversion_preparer
    service.submit.return_value = future
    assert app._adopt_conversion_preparation(app.context, app.conversion) is future
    notification = app._conversion_notification_key()
    error = ValueError("preparation failed") if fails else None
    if fails:
        future.set_exception(error)
    else:
        future.set_result({"configs": 1})
    service.close.assert_called_once_with()
    kind, payload = app.worker_queue.get_nowait()
    assert kind == "conversion_preparation_done" and payload[0] == notification
    assert payload[2] is error
    app.worker_running = True
    app._handle_conversion_preparation_done(payload)
    accepted = app._conversion_preparation_result
    app._handle_conversion_preparation_done((notification, {"configs": 99}, None))
    assert app._conversion_preparation_result is accepted
    app._close_conversion_preparation()
    service.close.assert_called_once_with()


def test_app_close_owns_current_and_all_detached_services_until_they_settle():
    app = Harness()
    app._texture_preparer._thread.is_alive.return_value = False
    services = []
    for _ in range(2):
        service, future = Mock(), Future()
        service.submit.return_value = future
        service.close.side_effect = future.cancel
        services.append(service)
        app._conversion_preparer = service
        app._adopt_conversion_preparation(app.context, app.conversion)
    current = app._conversion_preparer = Mock()
    app.part_resolver, app.part_table_builder, app.variant_detector = Mock(), Mock(), Mock()
    app._close_tree_combo_editor, app.destroy = Mock(), Mock()
    WindowingMixin._on_close(app)
    current.cancel.assert_called_once_with()
    current.close.assert_called_once_with()
    for service in services:
        service.close.assert_called_once_with()
    assert not app._conversion_preparation_leases.services
    app.destroy.assert_called_once_with()
