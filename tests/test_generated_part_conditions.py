"""2026-10-24: Shared counterparts resolve to each use's complete table state."""
import copy
import json

import pytest

from beamxp import hand_drive_core as core
from beamxp.core import sjson
from beamxp.generated_part_conditions import conditional_counterpart
from beamxp.generated_part_sharing import share_equivalent_parts
from beamxp.jbeam_structures import _table_rows


def active_rows(table, variables):
    rows = []
    for _, _, _, raw in _table_rows(table):
        row = sjson.decode(core.resolve_jbeam_row_strings(json.dumps(raw), variables))
        if row.get("disable") is True or isinstance(row.get("variables"), dict) and row["variables"].get("disable") is True:
            continue
        row.pop("disable", None)
        rows.append(row)
    return rows


def test_conditional_rows_preserve_physics_options_and_stock_disable_conditions():
    first = {"slotType": "dash", "nodes": [["id", "posX", "posY", "posZ"],
             {"nodeWeight": 2, "disable": "$=$retarder ~= 1"}, ["stalk", -0.431, 0, 0],
             {"disable": False}, ["base", -1, 0, 0]],
             "beams": [["id1:", "id2:"], {"beamSpring": 123}, ["base", "right"],
                       {"beamSpring": 456}, ["base", "anchor", {"beamDamp": 7}]]}
    second = copy.deepcopy(first)
    second["nodes"][2][1] = 0.925
    second["beams"][2][1] = "left"
    merged, variables = conditional_counterpart(("dash", "RHD"), {"a": first, "b": second}, {"a": {"one"}, "b": {"two"}})
    for config, original in (("one", first), ("two", second)):
        for enabled in (0, 1):
            scope = {**variables[config], "$retarder": enabled}
            for section in ("nodes", "beams"):
                assert active_rows(merged[section], scope) == active_rows(original[section], scope)
    assert merged["variables"][-1][-1] == {"hidden": True}
    assert merged["nodes"][-2] == {"disable": False}


def test_changed_topology_and_nested_disable_preserve_only_selected_branch():
    first = {"nodes": [["id", "posX", "posY", "posZ"], ["a", 1, 0, 0]]}
    second = {"nodes": [["id", "posX", "posY", "posZ"], ["a", -1, 0, 0],
                       ["b", -2, 0, 0, {"variables": {"disable": True}}], ["c", -3, 0, 0]]}
    merged, values = conditional_counterpart(("part", "RHD"), {"a": first, "b": second}, {"a": {"one"}, "b": {"two"}})
    for config, original in (("one", first), ("two", second)):
        assert active_rows(merged["nodes"], values[config]) == active_rows(original["nodes"], values[config])


@pytest.mark.parametrize("persistent", [{}, {"nonFlexMaterials": ["glass"]}, {"disable": "$=$hidden == 1"}])
def test_short_flexbody_rows_keep_omitted_columns_and_restore_gate_state(persistent):
    table = [["mesh", "[group]:", "nonFlexMaterials"]]
    if persistent:
        table.append(persistent)
    table.extend([["gauges_a", ["dashboard"]], ["unchanged", ["dashboard"]]])
    first = {"flexbodies": table}
    second = copy.deepcopy(first)
    second["flexbodies"][-2][0] = "gauges_b"
    merged, scopes = conditional_counterpart(("gauges", "RHD"), {"a": first, "b": second},
                                            {"a": {"one"}, "b": {"two"}})
    for config, original in (("one", first), ("two", second)):
        for hidden in (0, 1):
            scope = {**scopes[config], "$hidden": hidden}
            assert active_rows(merged["flexbodies"], scope) == active_rows(original["flexbodies"], scope)


def test_short_rows_with_unaligned_modifier_states_remain_rejected():
    first = {"flexbodies": [["mesh", "[group]:", "nonFlexMaterials"], ["a", ["dash"]]]}
    second = copy.deepcopy(first)
    second["flexbodies"].append(["b", ["dash"]])
    with pytest.raises(ValueError, match="incomplete table row"):
        conditional_counterpart(("gauges", "RHD"), {"a": first, "b": second}, {"a": {"one"}, "b": {"two"}})


@pytest.mark.parametrize("section", ["slots", "slots2", "variables", "controllerData"])
def test_early_or_non_table_sections_are_not_silently_specialized(section):
    first, second = ([["name"], ["a"]], [["name"], ["b"]]) if section != "controllerData" else ({"node": "a"}, {"node": "b"})
    with pytest.raises(ValueError):
        conditional_counterpart(("part", "RHD"), {"a": {section: first},
                                "b": {section: second}}, {"a": {"one"}, "b": {"two"}})


def test_same_config_cannot_select_contradictory_physics():
    with pytest.raises(ValueError, match="One configuration"):
        conditional_counterpart(("part", "RHD"), {"a": {"nodes": [["id"], ["a"]]},
                                "b": {"nodes": [["id"], ["b"]]}}, {"a": {"one"}, "b": {"one"}})


def test_shared_counterpart_keeps_stable_name_and_records_config_variables():
    bodies = [json.dumps({name: {"slotType": "dash", "nodes": [["id", "posX", "posY", "posZ"],
              ["n", x, 0, 0]]}})[1:-1] for name, x in (("a", -1), ("b", 1))]
    variables = {}
    retained, aliases = share_equivalent_parts(bodies, {"a": ("dash", "RHD"), "b": ("dash", "RHD")}, [],
        selected_ids={"a", "b"}, counterpart_names={("dash", "RHD"): "dash_xp_rhd"},
        selected_uses={"a": {"one"}, "b": {"two"}}, configuration_variables=variables)
    assert len(retained) == 1
    assert aliases == {"a": "dash_xp_rhd", "b": "dash_xp_rhd"}
    document = json.loads("{" + retained[0] + "}")
    for config, x in (("one", -1), ("two", 1)):
        root = {"veh": {"slotType": "main", "slots": [["type", "default", "description"],
                        ["dash", "dash_xp_rhd", "Dashboard"]]}, **document}
        index = core.build_part_body_index({"vehicle.jbeam": json.dumps(root)})
        selected = core.resolve_selected_parts({"parts": {}, "vars": variables[config]}, {},
                                                vehicle_id="veh", part_body_index=index)
        scope = core.part_variable_scope(selected, "dash_xp_rhd")
        assert active_rows(document["dash_xp_rhd"]["nodes"], scope)[0]["posX"] == x


def test_different_outgoing_modifier_state_is_rejected():
    with pytest.raises(ValueError, match="persistent"):
        conditional_counterpart(("part", "RHD"),
            {"a": {"nodes": [["id", "posX"], {"nodeWeight": 1}, ["n", 1]]},
             "b": {"nodes": [["id", "posX"], {"nodeWeight": 2}, ["n", -1]]}},
            {"a": {"one"}, "b": {"two"}})
