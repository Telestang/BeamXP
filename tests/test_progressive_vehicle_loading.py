"""2026-11-12: Load stages paint early without changing final recommendations."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui.part_editing import PartEditingMixin
from beamxp.hand_drive_ui.parts_workflow import PartsWorkflowMixin
from beamxp.hand_drive_ui.recommendations_ui import RecommendationsUIMixin
from beamxp.hand_drive_ui.triggers_workflow import TriggersWorkflowMixin
from beamxp.hand_drive_ui.variant_workflow import VariantWorkflowMixin
from beamxp.hand_drive_ui.vehicle_workflow import VehicleWorkflowMixin
from beamxp.hand_drive_ui.windowing import WindowingMixin
from beamxp.hand_drive_ui.worker_handlers import WorkerHandlersMixin
from tests import test_vehicle_ui_refresh as vehicle_tests
from tests.test_recommendation_fitment_context import fixture as fitment_fixture
from tests.test_table_updates import PartsHarness


def test_early_context_and_recipe_are_detached_from_analysis():
    app, context, conversion, _rows, _recommend, final = vehicle_tests.VehicleLoadDefaultsTests().run_load(False)
    events = [call.args[0] for call in app.worker_queue.put.call_args_list]
    assert [kind for kind, _payload in events] == ["vehicle_load_ready", "vehicle_load_success"]
    displayed, recipe = events[0][1][3:5]
    assert displayed is not context and displayed.variants is not context.variants
    assert recipe == conversion and recipe is not conversion
    recipe["variants"]["road"]["build"] = core.BUILD_OFF
    assert core.variant_build_mode(conversion["variants"]["road"]) == core.BUILD_CONVERTED
    displayed.variants.clear()
    assert set(context.variants) == {"road", "race"}
    assert final[3] is context
    assert not hasattr(displayed, "_recommendation_cancel_check")
    assert not hasattr(context, "_recommendation_active_ready")


def test_saved_project_keeps_single_handoff_and_saved_choices():
    app, _context, _conversion, _rows, recommend, _final = vehicle_tests.VehicleLoadDefaultsTests().run_load(True)
    assert [call.args[0][0] for call in app.worker_queue.put.call_args_list] == ["vehicle_load_success"]
    recommend.assert_not_called()


def presentation_app():
    app = Mock(vehicle_load_seq=7, _closing=False, _vehicle_analysis_seq=None)
    app.settings = {}
    app.context = None
    app._handle_vehicle_load_success = lambda payload, **kwargs: VehicleWorkflowMixin._handle_vehicle_load_success(app, payload, **kwargs)
    context = SimpleNamespace(variants={"road": object()}, objects={}, vehicle_id="car", project_dir=Path("project"))
    payload = (7, Path("car.zip"), "car", context, {"parts": {}}, False, [])
    return app, payload


@pytest.mark.parametrize("warm_cache", [True, False])
def test_mixed_stock_hands_show_one_advisory_for_current_vehicle(warm_cache):
    app, payload = presentation_app()
    context, conversion = payload[3:5]
    context.variants["other"] = object()
    conversion["variants"] = {"other": {"build": core.BUILD_OFF, "sourceHandOverride": core.HAND_LHD}}
    hands = {"road": core.HAND_LHD, "other": core.HAND_RHD}
    context._ui_cached_variant_hands = hands if warm_cache else {}
    app._drive_side_notice_seq = None
    with patch("beamxp.hand_drive_ui.vehicle_workflow.save_settings"), patch(
        "beamxp.hand_drive_ui.variant_workflow.messagebox.showinfo"
    ) as notice:
        VehicleWorkflowMixin._handle_vehicle_load_ready(app, payload)
        if not warm_cache:
            app.after_idle.assert_not_called()
            app.variant_detection_seq = 4
            app._variant_detection_signature.return_value = ()
            future = Mock()
            future.result.return_value = hands
            VariantWorkflowMixin._handle_variant_hands_done(app, (4, context, (), future))
        VehicleWorkflowMixin._handle_vehicle_load_success(app, payload)
        app.after_idle.assert_called_once()
        app.after_idle.call_args.args[0]()
    notice.assert_called_once()
    assert notice.call_args.args[0] == "Both driving sides available"
    assert "Vehicle Configuration menu" in notice.call_args.args[1]
    assert notice.call_args.kwargs == {"parent": app}
    assert conversion["variants"]["other"]["build"] == core.BUILD_OFF


@pytest.mark.parametrize("state", ["single", "unknown", "vehicle_switched", "closing"])
def test_notice_requires_both_known_hands_and_a_current_load(state):
    app, payload = presentation_app()
    context = payload[3]
    context.variants["other"] = object()
    hands = {"single": core.HAND_LHD, "unknown": core.HAND_UNKNOWN}
    context._ui_cached_variant_hands = {"road": core.HAND_LHD, "other": hands.get(state, core.HAND_RHD)}
    app._drive_side_notice_seq = None
    with patch("beamxp.hand_drive_ui.vehicle_workflow.save_settings"), patch(
        "beamxp.hand_drive_ui.variant_workflow.messagebox.showinfo"
    ) as notice:
        VehicleWorkflowMixin._handle_vehicle_load_success(app, payload)
        if state in hands:
            app.after_idle.assert_not_called()
        else:
            if state == "closing":
                app._closing = True
            else:
                app.vehicle_load_seq += 1
            app.after_idle.call_args.args[0]()
        notice.assert_not_called()


def test_stages_keep_rows_preview_choice_camera_and_busy_state_until_complete():
    app, payload = presentation_app()
    with patch("beamxp.hand_drive_ui.vehicle_workflow.save_settings"):
        VehicleWorkflowMixin._handle_vehicle_load_ready(app, payload)
        assert app.context is payload[3]
        assert app._vehicle_analysis_seq == 7
        app._refresh_all.assert_called_once_with(reset_view=True)
        app._set_load_busy.assert_not_called()
        app._trigger_table_scope = (id(app.context), ("road",))
        app.variant_detected_hands = {"road": "LHD"}
        app.variant_detection_complete = True
        app.conversion["textureQuality"] = "user choice"
        recipe = app.conversion
        rows = [{"object_id": "dash", "mode": "translate"}]
        repairs = ("stamp", {"needle": {"reason": "source repair"}})
        VehicleWorkflowMixin._handle_vehicle_load_recommendations(app, (7, rows, repairs))
        app._apply_recommendations.assert_called_once_with(rows)
        assert app._vehicle_analysis_meshes == {"dash"}
        assert app.context._prop_origin_automatic_repairs == repairs
        final_context = deepcopy(payload[3])
        final = (*payload[:3], final_context, {"parts": {}}, False, rows)
        VehicleWorkflowMixin._handle_vehicle_load_success(app, final)
    assert app.context is final_context and app.conversion is recipe
    assert app.conversion["textureQuality"] == "user choice"
    assert app._trigger_table_scope == (id(final_context), ("road",))
    assert app.variant_detection_complete and app.variant_detected_hands == {"road": "LHD"}
    assert app._vehicle_analysis_seq is None
    app._set_load_busy.assert_called_once_with(False)
    app._reset_vehicle_ui_state.assert_called_once_with()
    app._replace_viewer.assert_called_once_with()
    app.preview_output_var.set.assert_called_once_with("")
    app._refresh_all.assert_called_with(reset_view=False)
    app._record_recent_vehicle.assert_called_once()
    app._apply_recommendations.assert_called_once_with(rows)


@pytest.mark.parametrize("closing,sequence", [(True, 7), (False, 8)])
def test_stale_and_shutdown_stages_cannot_change_current_ui(closing, sequence):
    app, payload = presentation_app()
    app._closing, app.vehicle_load_seq, app._vehicle_analysis_seq = closing, sequence, 7
    VehicleWorkflowMixin._handle_vehicle_load_progress(app, (7, "Loading old mesh"))
    VehicleWorkflowMixin._handle_vehicle_load_ready(app, payload)
    VehicleWorkflowMixin._handle_vehicle_load_recommendations(app, (7, [], None))
    VehicleWorkflowMixin._handle_vehicle_load_success(app, payload)
    VehicleWorkflowMixin._handle_vehicle_load_error(app, (7, RuntimeError("late error")))
    app._reset_vehicle_ui_state.assert_not_called()
    app._apply_recommendations.assert_not_called()
    app._set_load_busy.assert_not_called()
    app._show_error.assert_not_called()
    app.status_var.set.assert_not_called()


def test_analysis_failure_keeps_loaded_vehicle_and_releases_editing():
    app, payload = presentation_app()
    with patch("beamxp.hand_drive_ui.vehicle_workflow.save_settings"):
        VehicleWorkflowMixin._handle_vehicle_load_ready(app, payload)
    VehicleWorkflowMixin._handle_vehicle_load_error(app, (7, RuntimeError("failed")))
    assert app.context is payload[3] and app._vehicle_analysis_seq is None
    app._set_load_busy.assert_called_once_with(False)
    app._show_error.assert_called_once_with("Recommendation analysis failed", "failed")
    app.status_var.set.assert_called_with("Vehicle loaded; recommendation analysis failed")


@pytest.mark.parametrize("kind", ["vehicle_load_progress", "vehicle_load_ready", "vehicle_load_recommendations", "part_table_progress"])
def test_dispatch_of_load_stage_does_not_finish_the_foreground_job(kind):
    app = Mock()
    WorkerHandlersMixin._handle_worker_message(app, kind, "stage")
    getattr(app, "_handle_" + kind).assert_called_once_with("stage")
    app._set_busy.assert_not_called()


def test_pending_transform_cells_update_in_place_without_changing_recipe():
    app = PartsHarness()
    app.vehicle_load_seq = app._vehicle_analysis_seq = 7
    app._vehicle_analysis_meshes = set()
    before = deepcopy(app.conversion)
    app._apply_part_table_snapshot(app.part_table_snapshot)
    app.drain()
    assert app.part_tree.rows["1"]["values"][3] == "Analysing..."
    app.part_tree.selection = {"1"}
    app._vehicle_analysis_meshes = {"1"}
    app._apply_part_table_snapshot(app.part_table_snapshot)
    app.drain()
    assert app.part_tree.rows["1"]["values"][3] == "Mirror"
    assert app.part_tree.rows["2"]["values"][3] == "Analysing..."
    app._vehicle_analysis_seq = None
    app._apply_part_table_snapshot(app.part_table_snapshot)
    app.drain()
    assert app.part_tree.rows["2"]["values"][3] == "Skip"
    assert app.part_tree.selection == {"1"} and app.conversion == before


def test_loading_blocks_cell_edits_and_transform_shortcuts():
    app = Mock(context=object(), model_load_busy=True)
    assert not WindowingMixin._tree_body_click(app, Mock(), Mock())
    TriggersWorkflowMixin._apply_mode_to_selection(app, core.MODE_MIRROR)
    app._selected_part_mode_targets.assert_not_called()
    app._selected_trigger_rows.assert_not_called()


def test_active_then_final_application_matches_applying_final_once():
    class App(RecommendationsUIMixin, PartEditingMixin, PartsWorkflowMixin, VariantWorkflowMixin):
        pass

    active = [{"kind": "single", "object_id": "dash", "mode": core.MODE_MIRROR},
              {"kind": "texture", "object_id": "dash", "mode": core.MODE_MIRROR},
              {"kind": "equivalent", "object_id": "seat_L", "source_id": "seat_R", "mode": core.MODE_SKIP, "equivalent": True},
              {"kind": "steering", "object_id": "wheel", "mode": core.MODE_SKIP},
              {"kind": "trigger", "object_id": "switch", "trigger_key": ("switch", (1., 0., 0.)), "mode": core.MODE_MIRROR}]
    final = [*active, {"kind": "single", "object_id": "optional", "mode": core.MODE_TRANSLATE, "offset": .6}]
    recipes = []
    for stages in ((active, final[len(active):]), (final,)):
        app = App()
        app.context = SimpleNamespace(objects={})
        app.conversion = {"parts": {}}
        for rows in stages:
            app._apply_recommendations(rows)
        recipes.append(app.conversion)
    assert recipes[0] == recipes[1]


def test_current_trim_rows_are_published_before_all_trim_numbering(tmp_path, monkeypatch):
    context, witness, _ = fitment_fixture(tmp_path)
    context.pc_cache["base.pc"] = witness.pc
    conversion = {"parts": {}, "variants": core.default_variant_settings(context)}
    published = []
    original = PartsWorkflowMixin._cached_vehicle_mesh_instance_index

    def numbering(cls, source, recipe):
        assert published and published[0]["preliminary"]
        assert published[0]["rows"][0]["mesh_id"] == "control"
        return original(source, recipe)

    monkeypatch.setattr(PartsWorkflowMixin, "_cached_vehicle_mesh_instance_index", classmethod(numbering))
    result = PartsWorkflowMixin._build_part_table_snapshot_worker(
        context, conversion, "base", ("control",), ("base",), publish=published.append)
    assert len(published) == 1
    assert result["rows"] == published[0]["rows"]
    assert "preliminary" not in result and "vehicle_numbering" in result
    assert "vehicle_numbering" not in published[0]


@pytest.mark.parametrize("state", ["current", "old_sequence", "old_context", "old_key", "closing"])
def test_table_progress_keeps_worker_owned_until_final_result(state):
    context = object()
    app = Mock(context=context, part_table_seq=3, part_table_running=True, _closing=state == "closing")
    app._part_table_snapshot_key.return_value = "table" if state != "old_key" else "changed"
    snapshot = {"preliminary": True, "rows": []}
    WorkerHandlersMixin._handle_part_table_progress(app, (
        2 if state == "old_sequence" else 3, object() if state == "old_context" else context, "table", snapshot))
    assert app.part_table_running
    if state == "current":
        assert app.part_table_snapshot is snapshot
        app._refresh_parts.assert_called_once()
    else:
        app._refresh_parts.assert_not_called()
    app._schedule_pending_part_table_snapshot.assert_not_called()


@pytest.mark.parametrize("clear", ["never", "before", "during"])
def test_early_instance_renumbering_preserves_live_selection_without_restoring_cleared_selection(clear):
    import tkinter as tk
    from tkinter import ttk

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display unavailable")
    root.withdraw()
    try:
        app = PartsHarness()
        app.part_tree = ttk.Treeview(root, columns=tuple(str(index) for index in range(10)))

        def rows(first):
            return [{"row_id": f"1@@{first + index}", "mesh_id": "1", "side_ref": side,
                     "instance_number_key": side, "ordinal_for_mesh": index + 1,
                     "display_ordinal_for_mesh": first + index, "display_count_for_mesh": first + 1}
                    for index, side in enumerate(("left", "right"))]

        app.part_table_snapshot = {"rows": rows(1), "label_universe": ["1"], "preliminary": True}
        app._apply_part_table_snapshot(app.part_table_snapshot)
        app.drain()
        app.part_tree.selection_set(["1@@1", "1@@2"])
        app.part_tree.focus("1@@1")
        if clear == "before":
            app.part_tree.selection_set([])
        app.part_table_snapshot = {"rows": rows(2), "label_universe": ["1"]}
        app._apply_part_table_snapshot(app.part_table_snapshot)
        if clear == "during":
            app.part_tree.selection_set([])
        app.drain()
        assert set(app.part_tree.get_children()) == {"1@@2", "1@@3"}
        assert set(app.part_tree.selection()) == ({"1@@2", "1@@3"} if clear == "never" else set())
        assert app.part_tree.focus() == "1@@2"
        assert app.part_instance_rows["1@@2"]["side_ref"] == "left"
    finally:
        root.destroy()
