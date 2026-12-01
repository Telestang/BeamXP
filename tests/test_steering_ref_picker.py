"""2026-11-10: Change-and-pick assigns one reference without editing its mesh."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from test_steering_ref import make_context, obj

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui.exhaust_workflow import ExhaustWorkflowMixin
from beamxp.hand_drive_ui.part_editing import PartEditingMixin
from beamxp.hand_drive_ui.parts_workflow import PartsWorkflowMixin
from beamxp.hand_drive_ui.recommendations_ui import RecommendationsUIMixin
from beamxp.hand_drive_ui.slots_workflow import SlotsWorkflowMixin
from beamxp.hand_drive_ui.steering_workflow import SteeringWorkflowMixin
from beamxp.hand_drive_ui.variant_workflow import VariantWorkflowMixin
from beamxp.hand_drive_ui.vehicle_workflow import VehicleWorkflowMixin


class Harness(SteeringWorkflowMixin, ExhaustWorkflowMixin, PartEditingMixin, PartsWorkflowMixin,
              SlotsWorkflowMixin, VehicleWorkflowMixin, VariantWorkflowMixin):
    def __init__(self):
        self.context = make_context("test", {"old": obj("old", .5), "wheel": obj("wheel", .35)})
        self.conversion = {"parts": {"old": {"steeringRef": True},
                                     "wheel": {"mode": core.MODE_MIRROR, "viewerVisible": False}},
                           "delta": {"manual": True, "magnitude": 2.0}}
        self.viewer = SimpleNamespace(scene=None)
        self.model_load_busy = self.worker_running = False
        self.steering_ref_var, self.auto_delta_var, self.status_var = Mock(), Mock(), Mock()
        self.steering_ref_change_button = Mock()
        self.exhaust_enabled_var, self.exhaust_mesh_var, self.exhaust_status_var = Mock(), Mock(), Mock()
        self.exhaust_change_button = Mock()
        self.bind = Mock(return_value="escape-binding")
        self.unbind = Mock()
        self.part_tree = Mock()
        self.part_tree.identify_row.return_value = "wheel@@instance"
        self.part_tree.identify_column.return_value = "#8"
        self._part_display_name = self._part_display_label = str
        for name in ("_close_tree_combo_editor", "_note_selection_modifier", "_refresh_variants",
                     "_schedule_variant_detection", "_refresh_parts", "_update_detail", "_refresh_plate_control_state"):
            setattr(self, name, Mock())
        self._tree_body_click = Mock(return_value=True)
        self._refresh_steering_ref_selection()


@pytest.mark.parametrize("route", ["table", "double", "preview"])
def test_pick_assigns_one_reference_and_refreshes_delta_without_other_edits(route):
    app = Harness()
    app.side_pair_pick_target = {"mode": "new"}
    before = deepcopy(app.conversion)
    app._start_steering_ref_pick()
    assert app.side_pair_pick_target is None
    if route == "preview":
        app.viewer.scene = SimpleNamespace(pick_to_row={"rendered-wheel": "wheel@@instance"})
        app.part_tree.exists.return_value = False
        app._on_preview_pick("rendered-wheel", accumulate=True)
    else:
        callback = app._part_click if route == "table" else app._part_double_click
        assert callback(SimpleNamespace(x=3, y=4)) == "break"
    assert core.selected_steering_refs(app.conversion) == ["wheel"]
    expected = deepcopy(before)
    expected["parts"]["old"]["steeringRef"] = False
    expected["parts"]["wheel"]["steeringRef"] = True
    assert app.conversion == expected
    assert app.variant_detection_complete is False
    app._schedule_variant_detection.assert_called_once()
    app._update_detail.assert_called_once()
    app.steering_ref_var.set.assert_called_with("wheel")
    assert app.auto_delta_var.set.call_args.args[0].startswith("0.700000")
    assert not app._steering_ref_picking
    app.unbind.assert_called_once_with("<Escape>", "escape-binding")


def test_picking_current_reference_keeps_it_selected():
    app = Harness()
    app._start_steering_ref_pick()
    app._pick_steering_ref_mesh("old")
    assert core.selected_steering_refs(app.conversion) == ["old"]


@pytest.mark.parametrize("reference", ["old", "wheel"])
def test_applying_reviewed_steering_recommendation_refreshes_hands_only_on_change(reference):
    class Review(RecommendationsUIMixin, Harness):
        pass

    app = Review()
    app.variant_detected_hands = {"trim": core.HAND_LHD}
    app.variant_detection_complete, app.variant_detection_running = True, False
    del app._schedule_variant_detection  # Use the real scheduler from VariantWorkflowMixin.
    app._start_variant_detection = Mock()
    app._invalidate_trigger_cache, app._refresh_slots, app._refresh_triggers = Mock(), Mock(), Mock()
    app.recommendation_tree = Mock(get_children=lambda: ("ref",))
    app.recommendation_modal = None
    app.recommendation_seq = 1
    app._tree_sort, app._tree_heading_text = {}, {}
    app.recommendation_rows = {"ref": {"kind": "steering", "object_id": reference, "mode": core.MODE_TRANSLATE}}
    app._recommendation_row_values = {"ref": ("Y",)}

    app._apply_selected_recommendations()

    if reference == "old":
        assert app.variant_detection_complete and app.variant_detected_hands == {"trim": core.HAND_LHD}
        app._start_variant_detection.assert_not_called()
    else:
        assert not app.variant_detection_complete and app.variant_detected_hands == {}
        app._start_variant_detection.assert_called_once_with()


@pytest.mark.parametrize("route", ["escape", "button"])
def test_cancellation_keeps_reference_and_restores_label(route):
    app = Harness()
    before = deepcopy(app.conversion)
    app._start_steering_ref_pick()
    if route == "escape":
        assert app.bind.call_args.args[1]() == "break"
    else:
        app._start_steering_ref_pick()
    assert app.conversion == before
    assert not app._steering_ref_picking
    app.steering_ref_var.set.assert_called_with("old")
    app.steering_ref_change_button.configure.assert_called_with(text="Change")
    app._schedule_variant_detection.assert_not_called()


@pytest.mark.parametrize("pick", [None, "missing", "__beamxp_trigger|test", "group_without_geometry"])
def test_invalid_preview_pick_leaves_picker_armed(pick):
    app = Harness()
    app.context.objects["group_without_geometry"] = SimpleNamespace(dae_path="")
    before = deepcopy(app.conversion)
    app._start_steering_ref_pick()
    app._on_preview_pick(pick)
    assert app._steering_ref_picking
    assert app.conversion == before
    app._schedule_variant_detection.assert_not_called()


def test_double_click_after_pick_cannot_open_a_cell_editor():
    app = Harness()
    app._edit_tree_entry = Mock()
    app._start_steering_ref_pick()
    event = SimpleNamespace(x=3, y=4)
    assert app._part_click(event) == "break"
    assert app._part_double_click(event) == "break"
    app._edit_tree_entry.assert_not_called()
    app._schedule_variant_detection.assert_called_once()


@pytest.mark.parametrize("busy", ["worker_running", "model_load_busy"])
def test_loading_or_building_cancels_picker_and_disables_change(busy):
    app = Harness()
    app._start_steering_ref_pick()
    setattr(app, busy, True)
    app._refresh_vehicle_control_state()
    assert not app._steering_ref_picking
    assert core.selected_steering_refs(app.conversion) == ["old"]
    app.steering_ref_change_button.configure.assert_called_with(state="disabled")
    app._start_steering_ref_pick()
    assert not app._steering_ref_picking


def test_no_vehicle_cannot_start_a_pick():
    app = Harness()
    app.context = None
    app._refresh_delta_label()
    app._start_steering_ref_pick()
    app.steering_ref_var.set.assert_called_with("No mesh selected")
    app.bind.assert_not_called()


def test_reference_label_follows_loaded_or_recommended_selection():
    app = Harness()
    app.conversion = {"parts": {"wheel": {"steeringRef": True}}}
    app._refresh_delta_label()
    app.steering_ref_var.set.assert_called_with("wheel")


@pytest.mark.parametrize("other", ["exhaust", "equivalent"])
def test_other_picker_cancels_steering_selection(other):
    app = Harness()
    app._start_steering_ref_pick()
    if other == "exhaust":
        app._start_exhaust_pick()
        assert app._exhaust_picking
    else:
        app._start_new_side_pair()
        assert app.side_pair_pick_target == {"mode": "new"}
    assert not app._steering_ref_picking
    assert core.selected_steering_refs(app.conversion) == ["old"]


def test_starting_steering_picker_cancels_exhaust_selection():
    app = Harness()
    app._start_exhaust_pick()
    app._start_steering_ref_pick()
    assert app._steering_ref_picking
    assert not app._exhaust_picking
