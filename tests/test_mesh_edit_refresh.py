"""2026-11-08: Mesh-only edits leave unrelated table presentation untouched."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

from test_table_updates import PartsHarness

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui.part_editing import PartEditingMixin


def test_setting_reads_leave_missing_and_existing_recipe_entries_untouched():
    app = PartsHarness()
    app.part_row_mesh_ids = {"0@@instance": "0"}
    for conversion in ({}, {"parts": {}, "variants": {}},
                       {"parts": {"0": {}}, "variants": {"road": {}}},
                       {"parts": {"0": None}, "variants": {"road": None}}):
        app.conversion = deepcopy(conversion)
        before = deepcopy(app.conversion)
        assert app._get_part_setting("0@@instance", "mode", core.MODE_SKIP) == core.MODE_SKIP
        assert app._get_part_setting("0", "viewerVisible", True) is True
        assert app._get_part_setting("0", "steeringRef", False) is False
        assert app._get_variant_setting("road", "build", True) is True
        assert app.conversion == before
    app.conversion = {"parts": {"0": {"steeringRef": True, "viewerVisible": False}},
                      "variants": {"road": {"build": False}}}
    before = deepcopy(app.conversion)
    assert app._get_part_setting("0@@instance", "steeringRef", False) is True
    assert app._get_part_setting("0", "viewerVisible", True) is False
    assert app._get_variant_setting("road", "build", True) is False
    assert app.conversion == before


def test_table_displays_defaults_without_populating_the_conversion():
    for conversion in ({}, {"parts": {}}, {"parts": {"1": {"mode": core.MODE_MIRROR}}}):
        app = PartsHarness()
        app.conversion = deepcopy(conversion)
        before = deepcopy(app.conversion)
        app._apply_part_table_snapshot(app.part_table_snapshot)
        app.drain()
        assert app.part_tree.rows["0"]["values"] == (
            "Y", "N", "N", "Skip", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", "N")
        app._refresh_preview_dependent_part_cells()
        app.drain()
        assert app.conversion == before


def test_first_explicit_edit_creates_only_its_own_mesh_settings():
    app = PartsHarness()
    app.conversion = {}
    app._apply_part_table_snapshot(app.part_table_snapshot)
    app.drain()
    app._part_settings("0")["mode"] = core.MODE_MIRROR
    app._refresh_part_transform_cells(["0"])
    app.drain()
    assert set(app.conversion["parts"]) == {"0"}
    assert app.part_tree.rows["0"]["values"][3:5] == ("Mirror", "N")


def test_mesh_edits_and_filtering_reuse_equivalent_pair_presentation():
    app = PartsHarness()
    snapshot = app.part_table_snapshot
    app._apply_part_table_snapshot(snapshot)
    app.drain()
    app._refresh_slots.assert_called_once_with()
    app._refresh_slots.reset_mock()
    app._refresh_triggers_if_needed.reset_mock()
    app.conversion["parts"]["1"]["mode"] = core.MODE_TRANSLATE
    app._apply_part_table_snapshot(snapshot)
    app.conversion["parts"]["1"]["translateOffsetY"] = .02
    app._apply_part_table_snapshot(snapshot)
    app.filter_var = SimpleNamespace(get=lambda: "1")
    app._apply_part_table_snapshot(snapshot)
    app.drain()
    app._refresh_slots.assert_not_called()
    app._refresh_triggers.assert_not_called()
    assert app._refresh_triggers_if_needed.call_count == 3
    assert app.part_tree.rows["1"]["values"][3] == "Move"
    assert app.part_tree.rows["1"]["values"][8] == "0.020000"


def test_new_config_metadata_refreshes_equivalent_labels_once():
    app = PartsHarness()
    app._apply_part_table_snapshot(app.part_table_snapshot)
    app.drain()
    app._refresh_slots.reset_mock()
    app.part_table_snapshot = {**app.part_table_snapshot}
    app._apply_part_table_snapshot(app.part_table_snapshot)
    app._apply_part_table_snapshot(app.part_table_snapshot)
    app.drain()
    app._refresh_slots.assert_called_once_with()


def test_preview_only_cell_refresh_does_not_check_or_redraw_neighboring_tables():
    app = PartsHarness()
    app._apply_part_table_snapshot(app.part_table_snapshot, refresh_related=False)
    app.drain()
    app._refresh_slots.assert_not_called()
    app._refresh_triggers.assert_not_called()
    app._refresh_triggers_if_needed.assert_not_called()


class VisibilityHarness(PartEditingMixin):
    def __init__(self):
        self.context = SimpleNamespace(objects={"a": object(), "b": object()})
        self.conversion = {"parts": {"a": {"viewerVisible": False, "viewerSolo": True},
                                     "b": {"viewerVisible": True, "viewerSolo": False}}}
        self._preview_active_ids = lambda: {"a"}
        self._preview_base_part_ids = lambda: ["a", "b"]
        self._part_settings = lambda mesh: self.conversion["parts"][mesh]
        self._refresh_part_viewer_cells = Mock()
        self._refresh_parts = Mock(side_effect=AssertionError("unrelated table refresh"))
        self._refresh_viewer = Mock()
        self._update_detail = Mock()
        self.status_var = Mock()


def test_active_only_updates_view_cells_and_preserves_transform_settings():
    app = VisibilityHarness()
    app.conversion["parts"]["a"]["mode"] = core.MODE_MIRROR
    app._show_active_parts_only()
    assert app.conversion["parts"] == {"a": {"mode": core.MODE_MIRROR, "viewerVisible": True, "viewerSolo": False},
                                       "b": {"viewerVisible": False, "viewerSolo": False}}
    app._refresh_part_viewer_cells.assert_called_once_with(["a", "b"])
    app._refresh_viewer.assert_called_once_with()


def test_clear_solo_only_updates_meshes_whose_flag_changed():
    app = VisibilityHarness()
    app._clear_part_solo()
    app._refresh_part_viewer_cells.assert_called_once_with(["a"])
    assert not app.conversion["parts"]["a"]["viewerSolo"]
    app._refresh_part_viewer_cells.reset_mock()
    app._clear_part_solo()
    app._refresh_part_viewer_cells.assert_not_called()


def test_single_mesh_mode_and_offset_edits_format_only_its_instances():
    app = PartsHarness()
    app.part_table_snapshot["rows"].append({"row_id": "1@@other", "mesh_id": "1", "side_ref": "1"})
    app._apply_part_table_snapshot(app.part_table_snapshot)
    app.drain()
    app.part_tree.selection = {"1@@other"}
    app.part_tree.writes.clear()
    app._part_display_label_map = Mock(side_effect=AssertionError("source labels rebuilt"))
    app._replace_source_child_overrides = Mock(side_effect=AssertionError("unrelated child scan"))
    app._texture_correction_display = Mock(wraps=app._texture_correction_display)
    app.conversion["parts"]["1"]["mode"] = core.MODE_TRANSLATE
    app._refresh_part_transform_cells(["1"])
    assert app._texture_correction_display.call_count == 2
    app.drain()
    assert set(app.part_tree.writes) == {("update", "1"), ("update", "1@@other")}
    app.part_tree.writes.clear()
    app.conversion["parts"]["1"]["translateOffsetY"] = .02
    app._refresh_part_transform_cells(["1"])
    app.drain()
    assert app._texture_correction_display.call_count == 4
    assert set(app.part_tree.writes) == {("update", "1"), ("update", "1@@other")}
    assert app.part_tree.selection == {"1@@other"}
    assert len(app.current_part_ids) == 71


def test_scene_completion_skips_unchanged_rows_and_updates_only_changed_active_flags():
    app = PartsHarness()
    app.conversion["parts"]["2"] = {"mode": core.MODE_MIRROR_STRUCTURAL, "mirrorSource": "3"}
    app.conversion["parts"]["3"] = {"mode": core.MODE_MIRROR_STRUCTURAL, "mirrorSource": "2"}
    app._replace_source_child_overrides = Mock(side_effect=AssertionError("Swap Mesh has no adopted children"))
    app._apply_part_table_snapshot(app.part_table_snapshot)
    app.drain()
    app._apply_part_table_snapshot = Mock(wraps=app._apply_part_table_snapshot)
    app._refresh_preview_dependent_part_cells()
    app._apply_part_table_snapshot.assert_not_called()
    assert not app.callbacks
    app.part_tree.writes.clear()
    app._preview_active_ids = lambda: {"2"}
    app._refresh_preview_dependent_part_cells()
    app._apply_part_table_snapshot.assert_called_once_with(
        app.part_table_snapshot, refresh_related=False, object_ids={"1", "2"})
    app.drain()
    assert app.part_tree.rows["1"]["values"][2] == "N"
    assert app.part_tree.rows["2"]["values"][2] == "Y"
    assert set(app.part_tree.writes) == {("update", "1"), ("update", "2")}


def test_mode_filter_edit_refreshes_membership_instead_of_only_existing_rows():
    app = PartsHarness()
    app.filter_var = SimpleNamespace(get=lambda: "mirror")
    app._apply_part_table_snapshot(app.part_table_snapshot)
    app.drain()
    assert app.current_part_ids == ["1"]
    app._refresh_parts = Mock(side_effect=lambda: app._apply_part_table_snapshot(app.part_table_snapshot))
    app.conversion["parts"]["1"]["mode"] = core.MODE_TRANSLATE
    app._refresh_part_transform_cells(["1"])
    app.drain()
    app._refresh_parts.assert_called_once_with()
    assert app.current_part_ids == []
    assert not app.part_tree.rows


def test_pair_changes_require_full_refresh_even_for_single_target():
    app = PartsHarness()
    app._apply_part_table_snapshot(app.part_table_snapshot)
    app.drain()
    app._refresh_parts = Mock()
    app.conversion["parts"]["1"].update(mode=core.MODE_MIRROR_STRUCTURAL, mirrorSource="2")
    app._refresh_part_transform_cells(["1"])
    app._refresh_parts.assert_called_once_with()


def test_scene_keeps_refreshing_replacement_child_provenance():
    app = PartsHarness()
    app.conversion["parts"]["1"].update(mode=core.MODE_REPLACE_SOURCE, mirrorSource="2", includeChildren=True)
    app._replace_source_child_overrides = Mock(return_value={})
    app._apply_part_table_snapshot(app.part_table_snapshot)
    app.drain()
    app._replace_source_child_overrides.return_value = {"3": {"kind": "source", "label": "1"}}
    app._refresh_preview_dependent_part_cells()
    app.drain()
    assert app.part_tree.rows["3"]["values"][3] == "Source"
    assert app._replace_source_child_overrides.call_count == 2
