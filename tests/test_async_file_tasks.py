"""2026-11-07: File requests snapshot on Tk, execute in order, and publish safely."""

import json
from copy import deepcopy
from pathlib import Path
from queue import Queue
from threading import Event, get_ident
from unittest.mock import Mock

import pytest

from beamxp.hand_drive_ui import build_and_preview, file_tasks, workflow_tasks
from beamxp.hand_drive_ui.build_and_preview import BuildAndPreviewMixin
from beamxp.hand_drive_ui.vehicle_workflow import VehicleWorkflowMixin
from beamxp.plates import generator as plates


class Harness(BuildAndPreviewMixin):
    _sync_texture_quality_to_ui = VehicleWorkflowMixin._sync_texture_quality_to_ui

    def __init__(self):
        self.context = object()
        self.conversion = {"parts": {"console": {"mode": "mirror"}}}
        self.settings = {"nested": {"value": 1}}
        self.worker_queue = Queue()
        self.status_var = Mock()
        self._show_error = Mock()
        self._commit_delta_from_ui = Mock()
        self._save_app_settings_from_ui = Mock()
        self._set_busy = Mock()
        self.vehicle_load_seq = 1


def import_harness(tmp_path, document):
    app = Harness()
    path = tmp_path / "import.json"
    path.write_text(json.dumps(document))
    app._ask_open_filename = Mock(return_value=str(path))
    for method in ("_sync_delta_to_ui", "_sync_plate_to_ui", "_sync_fix_jbeam_structures_to_ui",
                   "_invalidate_variant_detection", "_refresh_all", "_schedule_variant_detection",
                   "_schedule_mesh_scene"):
        setattr(app, method, Mock())
    return app, path


def test_settings_writes_are_private_ordered_and_off_the_caller_thread(monkeypatch):
    app, main_thread = Harness(), get_ident()
    started, release, calls = Event(), Event(), []

    def save(settings):
        assert get_ident() != main_thread
        if not calls:
            started.set()
            assert release.wait(5)
        calls.append(settings["nested"]["value"])

    monkeypatch.setattr(file_tasks.core, "save_app_settings", save)
    try:
        first = file_tasks.save_settings(app)
        assert started.wait(5)
        app.settings["nested"]["value"] = 2
        second = file_tasks.save_settings(app)
        app.settings["nested"]["value"] = 3
        release.set()
        first.result(timeout=5)
        second.result(timeout=5)
        assert calls == [1, 2]
    finally:
        release.set()
        file_tasks.close(app)


def test_save_config_returns_while_io_runs_and_never_saves_later_edits(monkeypatch):
    app, main_thread = Harness(), get_ident()
    started, release, saved = Event(), Event(), []

    def save(context, conversion):
        assert get_ident() != main_thread
        assert context is app.context
        started.set()
        assert release.wait(5)
        saved.append(deepcopy(conversion))
        return Path("saved.json")

    monkeypatch.setattr(build_and_preview.core, "save_conversion", save)
    try:
        app._save_config()
        assert started.wait(5)
        app.status_var.set.assert_called_with("Saving config...")
        app.conversion["parts"]["console"]["mode"] = "move"
        release.set()
        kind, payload = app.worker_queue.get(timeout=5)
        assert kind == "config_saved"
        app._handle_file_task_done(kind, payload)
        assert saved[0]["parts"]["console"]["mode"] == "mirror"
        assert app.conversion["parts"]["console"]["mode"] == "move"
        app.status_var.set.assert_called_with("Saved config: saved.json")
    finally:
        release.set()
        file_tasks.close(app)


def test_import_parses_and_merges_off_thread_then_applies_only_on_tk(monkeypatch, tmp_path):
    app, _path = import_harness(tmp_path, {"imported": True})
    app.conversion["textureQuality"] = "fast"
    main_thread = get_ident()

    def merge(context, original, imported):
        assert get_ident() != main_thread
        assert context is app.context
        original["imported"] = imported["imported"]
        return original, dict.fromkeys(("variantImported", "partImported", "variantSkipped", "partSkipped"), 0)

    monkeypatch.setattr(build_and_preview.core, "import_matching_conversion", merge)
    try:
        app._import_config_dialog()
        kind, payload = app.worker_queue.get(timeout=5)
        assert kind == "config_import_done"
        assert "imported" not in app.conversion
        app._handle_config_import_done(payload)
        assert app.conversion["imported"] is True
        assert app.conversion["textureQuality"] == "basic"
        app._refresh_all.assert_called_once_with(reset_view=True)
    finally:
        workflow_tasks.close(app)


def test_import_remerges_concurrent_edits_without_rereading_or_overwriting_them(monkeypatch, tmp_path):
    app, path = import_harness(tmp_path, {"mode": "skip", "textureCorrection": True})
    app.conversion["parts"]["console"].update(translateOffset=0.5, steeringRef=False)
    app.conversion["parts"].update(first={"steeringRef": True}, second={"steeringRef": False})
    main_thread, snapshots = get_ident(), []

    def merge(_context, original, imported):
        assert get_ident() != main_thread
        snapshots.append(deepcopy(original))
        original["parts"]["console"].update(imported)
        original["parts"]["first"]["steeringRef"] = False
        original["parts"]["second"]["steeringRef"] = True
        return original, dict.fromkeys(("variantImported", "partImported", "variantSkipped", "partSkipped"), 0)

    monkeypatch.setattr(build_and_preview.core, "import_matching_conversion", merge)
    try:
        app._import_config_dialog()
        _kind, first = app.worker_queue.get(timeout=5)
        app.conversion["parts"]["console"]["mode"] = "move"
        del app.conversion["parts"]["console"]["translateOffset"]
        app.conversion["parts"]["console"]["steeringRef"] = True
        app.conversion["parts"]["first"]["steeringRef"] = False
        path.unlink()
        app._handle_config_import_done(first)
        app._refresh_all.assert_not_called()

        _kind, second = app.worker_queue.get(timeout=5)
        app.conversion["parts"]["console"]["translateOffsetY"] = 0.03
        app._handle_config_import_done(second)
        app._refresh_all.assert_not_called()
        _kind, newest = app.worker_queue.get(timeout=5)
        app._handle_config_import_done(newest)

        assert len(snapshots) == 3
        assert snapshots[-1]["parts"]["console"]["mode"] == "move"
        console = app.conversion["parts"]["console"]
        assert console["mode"] == "move"
        assert console["textureCorrection"] is True
        assert "translateOffset" not in console
        assert console["translateOffsetY"] == 0.03
        assert {mesh for mesh, settings in app.conversion["parts"].items() if settings["steeringRef"]} == {"console"}
        app._refresh_all.assert_called_once_with(reset_view=True)
        assert app._set_busy.call_count == 2
        app._set_busy.assert_called_with(False)
    finally:
        workflow_tasks.close(app)


@pytest.mark.parametrize("finished_loading", [False, True])
def test_import_cannot_complete_during_or_after_a_new_vehicle_load(monkeypatch, tmp_path, finished_loading):
    app, _path = import_harness(tmp_path, {"imported": True})

    def merge(_context, original, imported):
        return {**original, **imported}, dict.fromkeys(
            ("variantImported", "partImported", "variantSkipped", "partSkipped"), 0)

    monkeypatch.setattr(build_and_preview.core, "import_matching_conversion", merge)
    try:
        app._import_config_dialog()
        _kind, completion = app.worker_queue.get(timeout=5)
        app.vehicle_load_seq += 1
        if finished_loading:
            app.context = object()
        current = deepcopy(app.conversion)
        app._set_busy.reset_mock()
        app._handle_config_import_done(completion)
        assert app.conversion == current
        app._set_busy.assert_not_called()
        app._refresh_all.assert_not_called()
        app._show_error.assert_not_called()
    finally:
        workflow_tasks.close(app)


def test_failed_import_resumes_preview_and_conversion_preparation(tmp_path):
    app, path = import_harness(tmp_path, {})
    path.write_text("invalid JSON")
    original = deepcopy(app.conversion)
    try:
        app._import_config_dialog()
        _kind, completion = app.worker_queue.get(timeout=5)
        app._handle_config_import_done(completion)
        assert app.conversion == original
        app._set_busy.assert_called_with(False)
        app._schedule_mesh_scene.assert_called_once_with(immediate=True)
        assert app._show_error.call_args.args[0] == "Import failed"
    finally:
        workflow_tasks.close(app)


def test_import_migrates_legacy_plates_off_thread_after_preserving_newer_edits(monkeypatch, tmp_path):
    config = plates.default_plate_config()
    config["eu"]["pattern"] = "IMPORTED ##"
    app, _path = import_harness(tmp_path, {"plate": {"mode": "custom", "config": config}})
    monkeypatch.setenv("BEAMXP_DATA_DIR", str(tmp_path / "library"))
    caller = get_ident()
    records = plates.plate_set_records

    def worker_records():
        assert get_ident() != caller
        return records()

    def merge(_context, original, imported):
        original.update(imported)
        return original, dict.fromkeys(("variantImported", "partImported", "variantSkipped", "partSkipped"), 0)

    monkeypatch.setattr(plates, "plate_set_records", worker_records)
    monkeypatch.setattr(build_and_preview.core, "import_matching_conversion", merge)
    try:
        app._import_config_dialog()
        _kind, completion = app.worker_queue.get(timeout=5)
        newer = deepcopy(config)
        newer["eu"]["pattern"] = "NEWER EDIT ##"
        app.conversion["plate"] = {"mode": "custom", "config": newer}
        app._handle_config_import_done(completion)
        _kind, latest = app.worker_queue.get(timeout=5)
        app._handle_config_import_done(latest)
        binding = app.conversion["plate"]
        assert binding["mode"] == "set"
        assert binding["config"]["eu"]["pattern"] == "NEWER EDIT ##"
        saved = next(record for record in records() if record["id"] == binding["setId"])
        assert saved["config"]["eu"]["pattern"] == "NEWER EDIT ##"
    finally:
        workflow_tasks.close(app)


def test_worker_queue_yields_for_input_before_draining_a_backlog(monkeypatch):
    app = Harness()
    for index in range(10):
        app.worker_queue.put(("work", index))
    now, handled = [0.0], []

    def handle(_kind, payload):
        handled.append(payload)
        now[0] += .005

    monkeypatch.setattr(build_and_preview.time, "perf_counter", lambda: now[0])
    app._handle_worker_message = handle
    app.after = Mock()
    app._poll_worker_queue()
    assert handled == [0, 1, 2]
    assert app.worker_queue.qsize() == 7
    app.after.assert_called_once_with(1, app._poll_worker_queue)
