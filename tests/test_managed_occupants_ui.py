"""2026-11-14: Hide managed occupants without changing their conversion data."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui.build_and_preview import BuildAndPreviewMixin
from beamxp.hand_drive_ui.managed_occupants import (
    CHARACTER_MESHES,
    is_seat_entry_trigger,
    without_seat_entry_boxes,
)
from beamxp.hand_drive_ui.parts_workflow import PartsWorkflowMixin
from beamxp.hand_drive_ui.shared import INACTIVE_LABEL
from tests.test_table_updates import PartsHarness, RecommendationHarness
from tests.test_trigger_refresh import App as TriggerApp


@pytest.mark.parametrize("name,managed", [
    ("enterSeat_FL", True), ("enterSeat_FR", True), ("enterSeat_custom bench 2", True),
    ("enterSeat_", False), ("enterSeat", False), ("EnterSeat_FL", False),
    ("seat_adjustment", False), ("my_enterSeat_FL", False), (None, False),
])
def test_seat_entry_ids_follow_the_engine_contract(name, managed):
    assert is_seat_entry_trigger(name) == managed


@pytest.mark.parametrize("stage", ["preliminary", "final", "inactive"])
def test_character_rows_are_hidden_in_every_table_stage_without_changing_the_recipe(stage):
    app = PartsHarness()
    for mesh in (*CHARACTER_MESHES, "character_headlamp", "driver_seat"):
        app.context.objects[mesh] = object()
        app.conversion["parts"][mesh] = {"mode": core.MODE_SKIP, "viewerVisible": True}
        app.part_table_snapshot["rows"].extend(
            {"row_id": f"{mesh}@@{seat}", "mesh_id": mesh, "side_ref": f"{mesh}@@{seat}"}
            for seat in (1, 2))
    app.part_table_snapshot[stage] = True
    snapshot, recipe = deepcopy(app.part_table_snapshot), deepcopy(app.conversion)
    app._apply_part_table_snapshot(app.part_table_snapshot)
    app.drain()
    assert all(not row.startswith(("character_head@@", "character_torso@@")) for row in app.part_tree.rows)
    assert "driver_seat@@1" in app.part_tree.rows and "character_headlamp@@2" in app.part_tree.rows
    assert not CHARACTER_MESHES.intersection(app.part_row_mesh_ids.values())
    assert app.conversion == recipe and app.part_table_snapshot == snapshot


@pytest.mark.parametrize("inactive,ready", [(False, True), (True, True), (True, False)])
def test_saved_character_solo_and_visibility_cannot_restore_them_or_hide_the_vehicle(inactive, ready):
    app = PartsWorkflowMixin()
    meshes = ["dashboard", "character_head", "character_torso", "character_headlamp"]
    app.context = SimpleNamespace(objects=dict.fromkeys(meshes))
    app.resolved_part_ids, app.current_part_ids = meshes, []
    app.preview_output_var = SimpleNamespace(get=lambda: INACTIVE_LABEL if inactive else "Base")
    app.part_table_snapshot = {"inactive": True, "label_universe": meshes} if ready else None
    app.part_table_snapshot_key = 1
    app._part_table_snapshot_key = lambda: 1
    app.viewer = SimpleNamespace(scene=SimpleNamespace(texture_payload={"inactive_meshes": meshes}))
    app.conversion = {"parts": {mesh: {"viewerSolo": True, "viewerVisible": True} for mesh in CHARACTER_MESHES}}
    recipe = deepcopy(app.conversion)
    assert app._resolved_visible_ids() == {"dashboard", "character_headlamp"}
    assert app.conversion == recipe


def test_seat_trigger_rows_are_hidden_but_automatic_and_saved_answers_remain_available():
    boxes = [{"id": name, "label": name, "key": (name, (0, 0, 0)), "at": (0, 0, 0),
              "trigger": name, "ref": "dash_node"} for name in ("enterSeat_FL", "hood_release")]
    app = TriggerApp(boxes=boxes, explicit=True)
    recipe = deepcopy(app.conversion)
    app.load()
    assert set(app.trigger_tree.rows) == {"hood_release"}
    assert set(app.trigger_rows_by_iid) == {"hood_release"}
    assert len(app._trigger_rows()) == 2
    assert app._trigger_actions()[boxes[0]["key"]] == "mirror"
    assert app.conversion == recipe


def test_drawing_filter_keeps_source_geometry_and_correction_inputs_untouched():
    payload = {"instances": [{"mesh": "character_head"}, {"mesh": "dashboard"}],
               "trigger_boxes": [{"id": "enterSeat_FL"}, {"id": "enterSeat_RR"}, {"id": "door"}],
               "steering_columns": [{"mesh": "dashboard"}], "dae_files": [{"path": "source.dae"}]}
    original = deepcopy(payload)
    display = without_seat_entry_boxes(payload)
    assert display["trigger_boxes"] == [{"id": "door"}]
    assert display["instances"] is payload["instances"]
    assert display["dae_files"] is payload["dae_files"]
    assert payload == original


def test_scene_worker_filters_seat_boxes_before_scene_assembly(tmp_path, monkeypatch):
    from beamxp import preview_reuse, texture_preparation

    context = SimpleNamespace(project_dir=tmp_path)
    payload = {"instances": [], "trigger_boxes": [{"id": "enterSeat_FL"}, {"id": "light_switch"}]}
    monkeypatch.setattr(core, "full_vehicle_preview_payload", Mock(return_value=payload))
    monkeypatch.setattr(core, "active_texture_correction_mesh_ids", Mock(return_value=set()))
    monkeypatch.setattr(core, "display_texture_flip_scope", Mock(return_value={}))
    monkeypatch.setattr(texture_preparation, "sources_from_payload", Mock(return_value=[]))
    build = Mock(side_effect=RuntimeError("stop after assembly input"))
    monkeypatch.setattr(preview_reuse, "build_preview_scene", build)
    with pytest.raises(RuntimeError, match="stop after assembly input"):
        BuildAndPreviewMixin._mesh_scene_worker(context, {}, "base")
    assert build.call_args.args[1]["trigger_boxes"] == [{"id": "light_switch"}]
    assert payload["trigger_boxes"][0]["id"] == "enterSeat_FL"


def test_recommendation_dialog_does_not_offer_managed_occupants_for_manual_changes():
    app = RecommendationHarness()
    managed = [
        {"object_id": "character_head", "mode": core.MODE_SKIP},
        {"object_id": "character_torso", "mode": core.MODE_TRANSLATE},
        {"object_id": "enterSeat_FL #2", "kind": "trigger", "trigger_key": ("enterSeat_FL", (1, 2, 3)),
         "mode": core.MODE_MIRROR},
    ]
    recommendations = [*app.recommendations, *managed]
    original = deepcopy(recommendations)
    app._handle_recommendations_success((1, app.context, recommendations))
    app.drain()
    assert list(app.recommendation_rows.values()) == app.recommendations
    assert recommendations == original
