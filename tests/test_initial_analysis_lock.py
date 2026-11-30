"""2026-11-14: Progressive tables remain inspectable without accepting edits."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from beamxp.hand_drive_ui.exhaust_workflow import ExhaustWorkflowMixin
from beamxp.hand_drive_ui.part_editing import PartEditingMixin
from beamxp.hand_drive_ui.parts_workflow import PartsWorkflowMixin
from beamxp.hand_drive_ui.slots_workflow import SlotsWorkflowMixin
from beamxp.hand_drive_ui.steering_workflow import SteeringWorkflowMixin
from beamxp.hand_drive_ui.triggers_workflow import TriggersWorkflowMixin
from beamxp.hand_drive_ui.vehicle_workflow import VehicleWorkflowMixin
from tests.test_button_gating import FakeVar, FakeWidget, Harness


@pytest.mark.parametrize("owner,method,args", [
    (PartEditingMixin, "_part_click", (None,)),
    (PartEditingMixin, "_part_double_click", (None,)),
    (PartEditingMixin, "_edit_tree_combo", (None, "row", "col", [], "", None)),
    (PartEditingMixin, "_edit_tree_entry", (None, "row", "col", "", None)),
    (PartEditingMixin, "_toggle_selected_parts_visibility_shortcut", (None,)),
    (PartEditingMixin, "_selected_part_shortcut_rows", (None,)),
    (PartEditingMixin, "_commit_delta_from_ui", ()),
    (PartEditingMixin, "_manual_delta_toggled", ()),
    (PartsWorkflowMixin, "_variant_click", (None,)),
    (PartsWorkflowMixin, "_variant_double_click", (None,)),
    (TriggersWorkflowMixin, "_trigger_click", (None,)),
    (TriggersWorkflowMixin, "_apply_mode_to_selection", ("Mirror",)),
    (TriggersWorkflowMixin, "_apply_offset_to_selection", ("2",)),
    (SlotsWorkflowMixin, "_slot_click", (None,)),
    (SlotsWorkflowMixin, "_commit_side_pair_part_pick_from_row", ("mesh",)),
    (SteeringWorkflowMixin, "_start_steering_ref_pick", ()),
    (SteeringWorkflowMixin, "_pick_steering_ref_mesh", ("mesh",)),
    (ExhaustWorkflowMixin, "_start_exhaust_pick", ()),
    (ExhaustWorkflowMixin, "_pick_exhaust_mesh", ("mesh",)),
    (ExhaustWorkflowMixin, "_exhaust_changed", ()),
    *[(VehicleWorkflowMixin, method, ()) for method in (
        "_rear_window_sticker_changed", "_structure_tolerance_changed",
        "_fix_jbeam_structures_changed", "_main_plate_choice_changed")],
])
@pytest.mark.parametrize("loading", [True, False])
def test_edit_entry_points_reject_input_before_reading_widgets(owner, method, args, loading):
    app = SimpleNamespace(model_load_busy=loading, _vehicle_analysis_seq=None if loading else 4)
    getattr(owner, method)(app, *args)


def test_controls_and_persistent_indicator_follow_loading():
    app = Harness(context=object())
    app.analysis_var = FakeVar()
    app.manual_delta_entry = FakeWidget()
    app.manual_delta_enabled = FakeVar(True)
    app._set_load_busy(True)
    assert "configuration edits are paused" in app.analysis_var.get()
    assert app.manual_delta_entry.state == "disabled"
    app._set_load_busy(False)
    assert app.analysis_var.get() == ""
    assert app.manual_delta_entry.state == "normal"


@pytest.mark.parametrize("kind", ["entry", "combo"])
def test_editor_cannot_commit_after_analysis_starts(kind, monkeypatch):
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.withdraw()
    callbacks = {}
    original_bind = tk.Misc.bind

    def bind(widget, sequence=None, func=None, add=None):
        if sequence == "<Return>" and func:
            callbacks[widget] = func
        return original_bind(widget, sequence, func, add)

    monkeypatch.setattr(tk.Misc, "bind", bind)
    try:
        class Editor(PartEditingMixin):
            pass

        app = Editor()
        app._tree_combo_editor = None
        app._tree_combo_focus_after_id = None
        app.after_idle = lambda callback: None
        app.model_load_busy = False
        tree = ttk.Treeview(root, columns=("value",))
        tree.insert("", "end", iid="row", values=("old",))
        tree.bbox = lambda *args: (0, 0, 100, 20)
        commit = Mock()
        if kind == "entry":
            app._edit_tree_entry(tree, "row", "value", "old", commit)
        else:
            app._edit_tree_combo(tree, "row", "value", ["old", "new"], "old", commit)
        editor = app._tree_combo_editor
        app.model_load_busy = True
        callbacks[editor]()
        commit.assert_not_called()
        assert app._tree_combo_editor is None
    finally:
        root.destroy()
