"""2026-11-07: Workflow IO/rendering stays off Tk; stale completions cannot paint."""

import io
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from queue import Queue
from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui import variant_metadata, workflow_tasks
from beamxp.hand_drive_ui.plates_workflow import PlatesWorkflowMixin
from beamxp.hand_drive_ui.variant_workflow import VariantWorkflowMixin
from beamxp.hand_drive_ui.vehicle_browser import VehicleBrowserMixin
from beamxp.hand_drive_ui.vehicle_workflow import VehicleWorkflowMixin
from beamxp.plates import generator as plates
from beamxp.plates.editor import PLATE_PREVIEW_WIDTH, PlateEditorDialog
from beamxp.plates.library import PlateLibraryDialog


def test_plate_ui_sync_only_reads_prepared_library_records(monkeypatch):
    class App(VehicleWorkflowMixin, PlatesWorkflowMixin, VariantWorkflowMixin):
        pass

    app = App()
    app.context = SimpleNamespace(vehicle_id="test")
    app.conversion = {"plate": {"mode": "set", "setId": "shared"}}
    app._plate_design_mapping_key = (id(app.context), 0, 0)
    app._plate_design_mapping = {"BeamXP: Shared": ("set", "shared", "")}
    app._plate_design_records = {"shared": {"name": "Shared"}}
    app.plate_choice_combo = Mock()
    app.plate_choice_var = Mock()
    app.plate_summary_var = Mock()
    app._refresh_plate_control_state = Mock()
    for name in ("migrate_custom_plate_sets", "plate_set_records", "plate_set_by_id"):
        monkeypatch.setattr(plates, name, Mock(side_effect=AssertionError("Library IO returned to Tk")))
    app._sync_plate_to_ui()
    app.plate_choice_var.set.assert_called_once_with("BeamXP: Shared")
    app.plate_summary_var.set.assert_called_once_with("Shared")


def test_modern_plate_bindings_do_not_scan_the_library_for_migration(monkeypatch):
    conversion = {"plate": {"mode": "set", "setId": "shared"}, "variants": {
        "original": {"plate": {"mode": "off"}},
        "native": {"plate": {"mode": "native", "partId": "design"}},
        "general": {"plate": {"mode": "general"}},
    }}
    original = deepcopy(conversion)
    monkeypatch.setattr(plates, "plate_set_records", Mock(side_effect=AssertionError("unneeded library scan")))
    plates.migrate_custom_plate_sets(conversion, "test")
    assert conversion == original


def test_vehicle_load_migrates_legacy_designs_off_thread(monkeypatch, tmp_path):
    app, context, caller = SimpleNamespace(worker_queue=Queue()), SimpleNamespace(), get_ident()
    config = plates.default_plate_config()
    config["eu"]["pattern"] = "LEGACY ##"
    conversion = {"plate": {"mode": "custom", "config": config}, "variants": {}}
    monkeypatch.setenv("BEAMXP_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(core, "load_vehicle_context", lambda *_args, **_kwargs: context)
    monkeypatch.setattr(core, "load_or_create_conversion", lambda _context, *, cancel_check: (conversion, True))
    monkeypatch.setattr(core, "load_cached_variant_hands", lambda *_args: {})
    monkeypatch.setattr(plates, "prepare_native_plate_designs", lambda *_args: None)
    monkeypatch.setattr(variant_metadata, "prepare_plate_choices", lambda *_args: None)
    records = plates.plate_set_records

    def worker_records():
        assert get_ident() != caller
        return records()

    monkeypatch.setattr(plates, "plate_set_records", worker_records)
    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(VehicleWorkflowMixin._vehicle_load_worker, app, Path("vehicle.zip"),
                        "test", False, 1).result(timeout=5)
    kind, payload = app.worker_queue.get(timeout=5)
    assert kind == "vehicle_load_success"
    assert payload[4]["plate"]["mode"] == "set"
    assert records()[0]["config"]["eu"]["pattern"] == "LEGACY ##"


@pytest.fixture
def ui():
    app = SimpleNamespace(worker_queue=Queue())
    yield app
    workflow_tasks.close(app)


def test_latest_request_drops_old_completion_even_after_return_to_same_key(ui):
    release, started = Event(), Event()

    def wait(check):
        started.set()
        release.wait(3)
        check()
        return "old"

    first = workflow_tasks.submit(ui, "done", "A", wait)
    assert started.wait(3)
    second = workflow_tasks.submit(ui, "done", "B", lambda check: "B")
    third = workflow_tasks.submit(ui, "done", "A", lambda check: "latest A")
    try:
        assert third.future.result(timeout=3) == "latest A"
        assert not workflow_tasks.current(ui, "done", first)
        assert not workflow_tasks.current(ui, "done", second)
        assert workflow_tasks.current(ui, "done", third)
    finally:
        release.set()
    with pytest.raises(CancelledError):
        first.future.result(timeout=3)


def test_thumbnail_worker_is_not_queued_behind_metadata(ui):
    release = Event()
    started = [Event(), Event()]

    def wait(check, index):
        started[index].set()
        release.wait(3)

    try:
        for index in range(2):
            workflow_tasks.submit(ui, str(index), index, wait, index)
        assert all(event.wait(3) for event in started)
        image = workflow_tasks.submit(ui, "thumbnail", "image", lambda check: "ready", thumbnail=True)
        assert image.future.result(timeout=3) == "ready"
    finally:
        release.set()


def test_failed_request_can_retry_same_key(ui):
    def fail(check):
        raise ValueError("temporary failure")

    first = workflow_tasks.submit(ui, "done", "key", fail)
    with pytest.raises(ValueError):
        first.future.result(timeout=3)
    second = workflow_tasks.submit(ui, "done", "key", lambda check: "ready")
    assert second is not first
    assert second.future.result(timeout=3) == "ready"


def test_catalog_read_runs_in_worker(ui, monkeypatch):
    main = get_ident()

    def read(path):
        assert get_ident() != main
        assert path == Path("vehicle.zip")
        return ["catalog"]

    monkeypatch.setattr(core, "vehicle_catalog_entries_in_zip", read)
    request = workflow_tasks.submit(ui, "catalog", "key", VehicleWorkflowMixin._vehicle_catalog_worker,
                                    Path("vehicle.zip"))
    assert request.future.result(timeout=3) == ["catalog"]


def test_thumbnail_reads_and_decodes_off_thread_but_creates_tk_image_on_main(monkeypatch):
    main = get_ident()
    data = io.BytesIO()
    Image.new("RGB", (512, 256), "blue").save(data, format="PNG")

    def read(*_args):
        assert get_ident() != main
        return data.getvalue()

    def tk_image(image):
        assert get_ident() == main
        assert image.size == (128, 64)
        return "tk-image"

    monkeypatch.setattr("beamxp.hand_drive_ui.vehicle_browser.vehicle_inventory.read_preview_bytes_for_vehicle", read)
    monkeypatch.setattr("PIL.ImageTk.PhotoImage", tk_image)
    app = VehicleBrowserMixin()
    app.worker_queue = Queue()
    app.model_entries = {"Vehicle": (Path("vehicle.zip"), "vehicle")}
    app.vehicle_listings = []
    app.inventory_scan_seq = 1
    app.preview_photo_cache = {}
    app.model_preview_hover = None
    app.vehicle_var = SimpleNamespace(get=lambda: "Vehicle")
    app.model_preview_label = Mock()
    try:
        app._show_model_preview("Vehicle")
        kind, payload = app.worker_queue.get(timeout=3)
        assert kind == "model_preview_done"
        app._handle_model_preview_done(payload)
        assert app.model_preview_photo == "tk-image"
        assert app._preview_photo_for("Vehicle") == "tk-image"
    finally:
        workflow_tasks.close(app)


def test_position_notes_resolve_configs_in_worker_and_refresh_after_completion(monkeypatch):
    main = get_ident()
    app = VariantWorkflowMixin()
    app.worker_queue = Queue()
    app.context = SimpleNamespace(variants={"short": None, "long": None},
                                  objects={"part": SimpleNamespace(x=0, y=0, z=0)},
                                  preview_by_id={"part": {"center": (0, 0, 0)}})
    app._refresh_detail = Mock()

    def positions(context, config):
        assert get_ident() != main
        return {"part": SimpleNamespace(position=(1 if config == "short" else 2, 0, 0))}

    monkeypatch.setattr(core, "resolved_mesh_positions_for_config", positions)
    try:
        assert app._variant_position_note("part") == ""
        _, payload = app.worker_queue.get(timeout=3)
        app._handle_variant_position_done(payload)
        assert "varies by trim" in app._variant_position_note("part")
        app._refresh_detail.assert_called_once()
    finally:
        workflow_tasks.close(app)


def test_table_position_never_runs_resolver_or_origin_detection(monkeypatch):
    app = VariantWorkflowMixin()
    app.context = SimpleNamespace(objects={"prop": SimpleNamespace(x=1, y=2, z=3)},
                                  preview_by_id={}, variant_dependent_meshes=set())
    app.box_preview_by_id = {}
    app.conversion = {"parts": {}}
    monkeypatch.setattr(core, "resolved_mesh_positions_for_config", Mock(side_effect=AssertionError("Tk resolver")))
    monkeypatch.setattr("beamxp.prop_origin_repair.automatic_repairs", Mock(side_effect=AssertionError("Tk repair")))
    assert app._table_position("prop") == ((1, 2, 3), False)


def test_plate_metadata_is_not_published_by_stale_background_work(monkeypatch):
    context = SimpleNamespace(variants={"trim": None})
    choice = SimpleNamespace(value="auto", label="Default plate")
    monkeypatch.setattr(plates, "plate_part_choices_for_config", lambda *_: [choice])
    monkeypatch.setattr(plates, "plate_part_label_for_config", lambda *_: "Legacy plate")
    choices, labels = variant_metadata.prepare_plate_choices(
        context, {"variants": {"trim": {"frontPlate": "old"}}}, publish=False)
    assert not hasattr(context, "_ui_plate_choices")
    assert choices["trim", "front"] == (choice,)
    assert labels["trim", "front", "old"] == "Legacy plate"


def test_plate_table_labels_use_ready_worker_metadata_only(monkeypatch):
    app = VariantWorkflowMixin()
    app.context = SimpleNamespace(_ui_plate_labels={("trim", "front", "auto"): "EU default"},
                                  _ui_plate_choices={("trim", "front"): ("option",)})
    monkeypatch.setattr(plates, "plate_part_label_for_config", Mock(side_effect=AssertionError("Tk plates")))
    monkeypatch.setattr(plates, "plate_part_choices_for_config", Mock(side_effect=AssertionError("Tk plates")))
    assert app._plate_part_label_for_ui("trim", "front", "auto") == "EU default"
    assert app._plate_part_choices_for_ui("trim", "front") == ("option",)


def test_plate_preview_render_and_resize_are_worker_operations(ui, monkeypatch):
    main = get_ident()
    monkeypatch.setattr(plates, "active_pattern", lambda cfg: "###")
    monkeypatch.setattr(plates, "validate_plate_config", lambda cfg: [])

    def render(cfg, registration, **kwargs):
        assert get_ident() != main
        assert cfg == {"style": "custom"}
        assert registration == "123"
        return Image.new("RGB", (1024, 512))

    monkeypatch.setattr(plates, "render_plate_preview", render)
    request = workflow_tasks.submit(ui, "plate", "key", PlateEditorDialog._render_preview_worker,
                                    {"style": "custom"}, "123", None, False)
    registration, errors, image = request.future.result(timeout=3)
    assert (registration, errors, image.width) == ("123", [], PLATE_PREVIEW_WIDTH)


def test_old_plate_preview_cannot_paint_after_edit(ui):
    dialog = SimpleNamespace(app=ui, _preview_generation=2, preview_label=Mock())
    request = workflow_tasks.Request((id(dialog), 1))
    ui._workflow_requests = {"plate_preview_done": request}
    future = Future()
    future.set_exception(AssertionError("stale future must not be read"))
    PlateEditorDialog._handle_preview_done(dialog, (request, future))
    dialog.preview_label.configure.assert_not_called()


def test_plate_export_uses_captured_records_and_destination_without_tk(tmp_path, monkeypatch):
    target, mods = tmp_path / "plates.zip", tmp_path / "mods"
    records = [{"id": "test"}]

    def export(selected, path):
        assert selected == records
        path.write_bytes(b"zip bytes")
        return {"designs": 1}

    monkeypatch.setattr(plates, "export_plate_sets", export)
    message = PlateLibraryDialog._export_worker(records, target, mods)
    assert (mods / target.name).read_bytes() == b"zip bytes"
    assert "Exported 1 set(s)" in message and "Installed to" in message


def test_plate_design_choices_reuse_ready_library_snapshot_without_io(monkeypatch):
    app = PlatesWorkflowMixin()
    app.context = object()
    app._plate_preview_revision = 3
    app._plate_design_mapping_key = id(app.context), 3, 0
    app._plate_design_mapping = {"Original design": ("off", "", "")}
    monkeypatch.setattr(plates, "plate_set_records", Mock(side_effect=AssertionError("Tk disk IO")))
    assert app._plate_design_choices() == app._plate_design_mapping
