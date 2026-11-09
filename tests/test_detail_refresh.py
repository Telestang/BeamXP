"""2026-11-07: Completed display work must not dispatch another preview."""

from types import SimpleNamespace
from unittest.mock import Mock

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui.part_editing import PartEditingMixin
from beamxp.hand_drive_ui.parts_workflow import PartsWorkflowMixin


class DetailApp(PartsWorkflowMixin, PartEditingMixin):
    def __init__(self):
        self.context = SimpleNamespace(objects={"switch": SimpleNamespace(dae_path="car.dae")})
        self.conversion = {"parts": {"switch": {"mode": core.MODE_MIRROR}}}
        self.part_tree = Mock(selection=lambda: ("switch",))
        self.detail_var = Mock()
        self.manual_delta_enabled = Mock(get=lambda: False)
        self.resolved_part_ids = ["switch"]
        self._part_row_mesh_id = lambda row: row
        self._part_row_side_ref = lambda row: row
        self._part_row_label = lambda *_args: "Selector switch"
        self._part_child_override = lambda _row: None
        self._swap_source_label = lambda *_args: ""
        self._texture_correction_display = lambda *_args: "N"
        self._table_position = Mock(return_value=((.3, 1., 2.), False))
        self._refresh_derived_output_summary = Mock()
        self._schedule_mesh_scene = Mock()
        self._refresh_viewer = Mock()


def test_display_only_refresh_uses_current_placement_and_mode_without_scheduling():
    app = DetailApp()
    app._refresh_detail()
    first = app.detail_var.set.call_args.args[0]
    assert "Selector switch: Mirror" in first and "x 0.300000" in first
    app._table_position.return_value = ((-.3, 1., 2.), False)
    app.conversion["parts"]["switch"]["mode"] = core.MODE_SKIP
    app._refresh_detail()
    current = app.detail_var.set.call_args.args[0]
    assert "Selector switch: Skip" in current and "x -0.300000" in current
    assert app._refresh_derived_output_summary.call_count == 2
    app._schedule_mesh_scene.assert_not_called()


def test_real_selection_change_keeps_scheduling_and_refreshes_the_selected_detail():
    app = DetailApp()
    app._part_selection_changed()
    app._refresh_viewer.assert_called_once_with()
    app._schedule_mesh_scene.assert_called_once_with()
    assert "Selector switch: Mirror" in app.detail_var.set.call_args.args[0]


def test_empty_context_clears_detail_without_scheduling():
    app = DetailApp()
    app.context = None
    app._update_detail()
    app.detail_var.set.assert_called_once_with("")
    app._schedule_mesh_scene.assert_not_called()
