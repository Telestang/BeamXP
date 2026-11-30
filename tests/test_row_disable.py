"""Rows the engine disables are not on the vehicle.

2026-10-20. lua/common/jbeam/tableSchema.lua processJbeamTableRow merges a
row's inline options over the modifier dicts before it (a shallow tableMerge)
and skips the row when ``disable`` or ``variables.disable`` is exactly true.
"""

import unittest

from beamxp.core import sjson
from beamxp.hand_drive_core import (
    flatten_component_values,
    iter_resolved_rows,
    iter_trigger_rows,
    resolve_jbeam_value,
    trigger_sections_as_instance,
)

PTO = '"$= $components.enableHydraulicPump ~= true or $components.dumpBedInstalled == true"'
FILL = ("$=round(random()) == 0 and 'percheron_pto_panel_fill' or 'percheron_dash_storage'")

# Percheron interior, 0.40: the PTO panel only with the hydraulic pump, and the
# random fill/storage choice only without it.
FLEXBODIES = f"""[
    ["mesh", "[group]:", "nonFlexMaterials"],
    ["percheron_dashboard", ["percheron_dashboard"]],
    ["percheron_pto_panel", ["percheron_dashboard"], [], {{"disable":{PTO}}}],
    ["{FILL}", ["percheron_dashboard"], [], {{"disable":"$= $components.enableHydraulicPump == true"}}],
]"""


def meshes(array_text, variables):
    return [sjson.decode(row)[0] for row in iter_resolved_rows(array_text, variables)][1:]


def scope(components):
    return flatten_component_values(components, {})


class InlineDisableTest(unittest.TestCase):
    def test_nested_component_table_exists_independently_of_its_leaf_value(self):
        rows = '''[["mesh"],
            ["short", {"disable":"$=$components.upfit ~= nil and $components.upfit.frontOffset ~= 0.0"}],
            ["long", {"disable":"$=$components.upfit == nil or $components.upfit.frontOffset == 0.0"}]]'''
        self.assertEqual(meshes(rows, scope({'upfit': {'frontOffset': -.3}})), ['long'])
        self.assertEqual(meshes(rows, scope({'upfit': {'frontOffset': 0}})), ['short'])
        self.assertEqual(meshes(rows, scope({})), ['short'])
        self.assertIs(resolve_jbeam_value('$=$components.upfit ~= nil', scope({'upfit': {}})), True)
        self.assertIs(resolve_jbeam_value('$=$components.upfit and true or false', scope({'upfit': {}})), True)

    def test_component_table_values_match_resolved_leaves_without_mutating_the_source(self):
        original = {'nested': {'distance': '$=$offset + 2', 'enabled': False}}
        values = flatten_component_values(original, {'$offset': 3})
        self.assertEqual(values['$components.nested'], {'distance': 5., 'enabled': False})
        self.assertEqual(values['$components']['nested']['distance'], values['$components.nested.distance'])
        self.assertEqual(original['nested']['distance'], '$=$offset + 2')

    def test_without_the_pump_the_pto_panel_is_gone(self):
        self.assertEqual(
            meshes(FLEXBODIES, scope({})),
            ["percheron_dashboard", "percheron_pto_panel_fill", "percheron_dash_storage"],
        )

    def test_with_the_pump_the_fill_choice_is_gone(self):
        self.assertEqual(
            meshes(FLEXBODIES, scope({"enableHydraulicPump": True})),
            ["percheron_dashboard", "percheron_pto_panel"],
        )

    def test_a_literal_true_or_variables_disable_drops_the_row(self):
        rows = """[["mesh"], ["a", {"disable":true}], ["b", {"variables":{"disable":true}}],
                   ["c", {"disable":false}], ["d", {"disable":1}]]"""
        self.assertEqual(meshes(rows, {}), ["c", "d"])


class ModifierDisableTest(unittest.TestCase):
    def test_a_modifier_holds_until_reset(self):
        # percheron_beaconlights: one block per cab size, then {"disable":false}.
        rows = """[
            ["mesh"],
            {"disable":"$= $components.cab.size == 'XL'"},
            ["beacon_standard"],
            {"disable":"$= $components.cab.size ~= 'XL'"},
            ["beacon_xl"],
            {"disable":false},
            ["beacon_mount"],
        ]"""
        self.assertEqual(meshes(rows, scope({"cab": {"size": "XL"}})), ["beacon_xl", "beacon_mount"])
        self.assertEqual(meshes(rows, scope({"cab": {"size": "S"}})), ["beacon_standard", "beacon_mount"])

    def test_inline_options_override_the_modifier(self):
        rows = """[["mesh"], {"disable":true}, ["hidden"], ["shown", {"disable":false}]]"""
        self.assertEqual(meshes(rows, {}), ["shown"])

    def test_a_modifier_with_arrays_is_not_read_as_a_row(self):
        rows = """[["mesh"], {"group":["a_group", "b_group"]}, ["a"]]"""
        self.assertEqual(meshes(rows, {}), ["a"])


class UnknownValuesTest(unittest.TestCase):
    def test_an_unresolved_variable_leaves_the_row_standing(self):
        rows = """[["mesh"], ["a", {"disable":"$= $unknown ~= true"}]]"""
        self.assertEqual(meshes(rows, {}), ["a"])

    def test_without_a_scope_only_a_literal_disables(self):
        self.assertEqual(
            meshes(FLEXBODIES, None),
            ["percheron_dashboard", "percheron_pto_panel",
             "percheron_pto_panel_fill", "percheron_dash_storage"],
        )


TRIGGER_PART = """{
    "triggers2": [
        ["id", "idRef:", "idX:", "idY:", "type", "size", "baseRotation"],
        ["t21", "dsh1l", "dsh1ll", "dsh2l", "box", {"x":0.018,"y":0.010,"z":0.032}, {"x":0,"y":1,"z":0}, {"disable":"$=$components.transfercase4wd~=true"}],
        ["t25", "dsh1l", "dsh1ll", "dsh2l", "box", {"x":0.018,"y":0.010,"z":0.032}, {"x":0,"y":0,"z":1}, {"disable":"$=$components.enableRearDiffLockSwitch~=true"}],
        ["horn", "dsh1l", "dsh1ll", "dsh2l", "box", {"x":0.018,"y":0.010,"z":0.032}, {"x":0,"y":0,"z":0}],
    ],
}"""


class TriggerViewTest(unittest.TestCase):
    """The preview and the Triggers table read the instance view; the build does not."""

    def ids(self, variables):
        view = trigger_sections_as_instance(TRIGGER_PART, variables)
        return [row[0] for row in iter_trigger_rows(view)]

    def test_a_switch_the_trim_does_not_fit_is_not_listed(self):
        self.assertEqual(self.ids(scope({"enableRearDiffLockSwitch": True})), ["t25", "horn"])
        self.assertEqual(self.ids(scope({})), ["horn"])

    def test_vector_cells_are_not_read_as_the_options(self):
        # The size and baseRotation dicts sit inside the header's columns.
        self.assertEqual(self.ids(scope({"transfercase4wd": True})), ["t21", "horn"])

    def test_the_raw_part_still_holds_every_row(self):
        self.assertEqual([row[0] for row in iter_trigger_rows(TRIGGER_PART)], ["t21", "t25", "horn"])


class ComponentValuesTest(unittest.TestCase):
    def test_booleans_and_strings_are_kept(self):
        self.assertEqual(
            scope({"enableHydraulicPump": True, "cab": {"size": "XL"}, "offset": 2}),
            {"$components": {"enableHydraulicPump": True, "cab": {"size": "XL"}, "offset": 2.0},
             "$components.cab": {"size": "XL"},
             "$components.enableHydraulicPump": True, "$components.cab.size": "XL",
             "$components.offset": 2.0},
        )


if __name__ == "__main__":
    unittest.main()
