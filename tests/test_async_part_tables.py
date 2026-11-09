"""2026-11-07: Part editors consume worker data without resolving source files."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import get_ident
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui.part_editing import PartEditingMixin
from beamxp.hand_drive_ui.part_table_preparation import replacement_options
from beamxp.hand_drive_ui.parts_workflow import PartsWorkflowMixin
from beamxp.hand_drive_ui.recommendations_ui import RecommendationsUIMixin
from beamxp.hand_drive_ui.slots_workflow import SlotsWorkflowMixin


def body(name, slot, mesh):
    return json.dumps({name: {"slotType": slot,
                             "flexbodies": [["mesh", "[group]:"], [mesh, ["dash"]]]}})


@pytest.fixture
def source(monkeypatch):
    context = SimpleNamespace(
        variants={"trim": object()}, vehicle_id="car",
        objects={name: SimpleNamespace(dae_path="car.dae") for name in ("car_dash_L", "car_dash_R", "engine")},
        part_body_index={
            "left": (body("left", "dash", "car_dash_L"), "dash.jbeam"),
            "right": (body("right", "dash", "car_dash_R"), "dash.jbeam"),
            "other": (body("other", "engine", "engine"), "engine.jbeam"),
        }, mesh_roles_cache={},
    )
    monkeypatch.setattr(core, "selected_parts_for_config", lambda *_: {"selected_by_path": {"/": "main"}})
    monkeypatch.setattr(core, "part_body_for_context", lambda *_: None)
    rows = [{"row_id": "row", "mesh_id": "car_dash_L", "part_id": "left",
             "slot_id": "dash", "slot_path": "/dash/"}]
    return context, rows


class Harness(PartEditingMixin, SlotsWorkflowMixin, PartsWorkflowMixin, RecommendationsUIMixin):
    def __init__(self, context, rows=()):
        self.context = context
        self.conversion = {}
        self.part_instance_rows = {row["row_id"]: row for row in rows}
        self.part_table_snapshot = None
        self.part_table_snapshot_key = "current"
        self._part_table_snapshot_key = lambda: "current"
        self._mesh_scene_config = lambda: "trim"
        self._schedule_part_table_snapshot = Mock()
        self.part_tree = SimpleNamespace(selection=lambda: (), exists=lambda _row: True)
        self.resolved_part_ids = list(context.objects)
        self.current_part_ids = []
        self.viewer = None

    def _part_display_name(self, mesh):
        return mesh.removeprefix("car_")


def test_replacement_data_matches_slot_fitment_and_invalidates_changed_sources(source):
    context, rows = source
    slots, candidates = replacement_options(context, "trim", rows)
    assert slots["row"] == core.SlotDef("dash", "left", allow_types=("dash",))
    assert candidates["row"] == {"car_dash_R"}
    context.part_body_index["right"] = body("right", "engine", "car_dash_R"), "dash.jbeam"
    assert not replacement_options(context, "trim", rows)[1]["row"]


def test_dropdown_reads_only_prepared_replacement_data(source, monkeypatch):
    context, rows = source
    slots, candidates = replacement_options(context, "trim", rows)
    app = Harness(context, rows)
    app.part_table_snapshot = {"replacement_slots": slots, "replacement_candidates": candidates}
    monkeypatch.setattr(core, "selected_parts_for_config", Mock(side_effect=AssertionError("UI resolved JBeam")))
    monkeypatch.setattr(core.transform_helpers, "extract_part_slot_types", Mock(side_effect=AssertionError("UI parsed parts")))
    assert app._replace_source_candidate_ids("car_dash_L", "row") == ["car_dash_R"]
    assert app._slot_def_for_part_row("row") == slots["row"]
    app.part_table_snapshot_key = "obsolete"
    assert app._replace_source_candidate_ids("car_dash_L", "row") == []
    app._schedule_part_table_snapshot.assert_called_once()


def test_cold_roles_and_numbering_request_worker_without_resolving(source, monkeypatch):
    context, _ = source
    app = Harness(context)
    monkeypatch.setattr(core, "selected_mesh_roles", Mock(side_effect=AssertionError("UI resolved roles")))
    monkeypatch.setattr(core, "load_cached_mesh_numbering", Mock(side_effect=AssertionError("UI read cache")))
    assert app._preview_active_ids() == set()
    assert app._selected_extra_preview_ids() == []
    assert app._vehicle_mesh_instance_numbering() == {}
    assert app._schedule_part_table_snapshot.call_count == 3
    context.mesh_roles_cache["trim"] = {"car_dash_L"}, set(), {"car_dash_L"}
    assert app._preview_active_ids() == {"car_dash_L"}


def test_equivalent_candidates_use_batch_labels_and_never_resolve_on_tk(source, monkeypatch):
    context, rows = source
    app = Harness(context, rows)
    app.part_row_labels = {"row": "dash_L"}
    app.part_row_mesh_ids = {"row": "car_dash_L"}
    app.part_row_side_refs = {"row": "car_dash_L@@/dash/"}
    app._part_row_label = Mock(side_effect=AssertionError("quadratic label lookup"))
    monkeypatch.setattr(core, "selected_mesh_transform_instances_for_config",
                        Mock(side_effect=AssertionError("UI resolved instances")))
    assert app._focused_mesh_instance_candidates()[0]["label"] == "dash_L"
    app.part_instance_rows = {}
    assert app._focused_mesh_instance_candidates() == []
    app._schedule_part_table_snapshot.assert_called_once()


@pytest.mark.parametrize("cached", [None, ["car_dash_L"], ["missing"]])
def test_part_id_disk_work_runs_on_worker(source, monkeypatch, cached):
    context, _ = source
    ui = get_ident()
    calls = []

    def worker_only(name, value):
        def run(*_args):
            assert get_ident() != ui
            calls.append(name)
            return value
        return run

    monkeypatch.setattr(core, "load_cached_part_ids", worker_only("read", cached))
    monkeypatch.setattr(core, "clear_parts_cache", worker_only("clear", None))
    monkeypatch.setattr(core, "save_cached_part_ids", worker_only("write", None))
    monkeypatch.setattr(core, "selected_mesh_roles", worker_only("resolve", (set(), set(), {"car_dash_L"})))
    with ThreadPoolExecutor(max_workers=1) as executor:
        assert executor.submit(PartsWorkflowMixin._resolve_part_ids_worker, context, ("trim",)).result() == ["car_dash_L"]
    assert calls == (["read"] if cached == ["car_dash_L"] else
                     ["read", "clear", "resolve", "write"] if cached else ["read", "resolve", "write"])


def test_origin_guard_uses_worker_result_without_geometry_access(source):
    context, _ = source
    app = Harness(context)
    context._prop_origin_automatic_repairs = "worker fingerprint", {"car_dash_L": (1, 2, 3)}
    app.status_var = Mock()
    assert app._prop_origin_repair_blocks_pair("car_dash_L")
    assert app._automatic_repairs_for_ui() == {"car_dash_L": (1, 2, 3)}


def test_repeated_metadata_readers_do_not_queue_duplicate_table_jobs(source):
    context, _ = source
    app = Harness(context)
    del app._schedule_part_table_snapshot
    app.part_table_pending_reset = app.part_table_pending = False
    app.part_table_running = True
    app.part_table_requested_key = "current"
    app._schedule_part_table_snapshot()
    assert not app.part_table_pending
    app._part_table_snapshot_key = lambda: "next"
    app._schedule_part_table_snapshot()
    assert app.part_table_pending
    assert app.part_table_requested_key == "next"
    app.part_table_running = app.part_table_pending = False
    app.part_table_snapshot_key = "next"
    app.part_table_snapshot = {"rows": []}
    app._schedule_part_table_snapshot()
    assert not app.part_table_pending
