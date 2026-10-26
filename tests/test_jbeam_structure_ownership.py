from __future__ import annotations

import copy

import pytest
from test_jbeam_structures import (
    BEAM_HEADER,
    NODE_HEADER,
    context_for,
    planned,
    rewritten,
    window_net,
)

from beamxp import hand_drive_core as core
from beamxp import jbeam_structures


@pytest.mark.parametrize("external", [False, True])
def test_connected_internal_mass_nodes_move_only_with_all_their_supports(external):
    documents = window_net()
    for index in range(3):
        name = f"mass{index}"
        documents["net"]["nodes"].append([name, 1, 0.15 + index * 0.03, 0.2,
                                            {"group": "", "engineGroup": "fuel"}])
        documents["net"]["beams"].extend([[name, node] for node in ("n1", "n2", "n3")])
        if index:
            documents["net"]["beams"].append([name, f"mass{index-1}"])
    if external:
        documents["net"]["beams"].append(["mass2", "a"])
    plan, context = planned(documents)
    if external:
        assert not plan.positions
        assert rewritten(plan, context) == documents["net"]
    else:
        assert set(plan.positions) == {"n1", "n2", "n3", "n4", "mass0", "mass1", "mass2"}
        assert all(plan.positions[f"mass{i}"][0] == -1 for i in range(3))
        assert rewritten(plan, context)["nodes"][-1][-1]["engineGroup"] == "fuel"


def test_child_node_override_moves_only_the_effective_definition_and_keeps_properties():
    documents = window_net()
    documents["child"] = {"slotType": "child", "nodes": [NODE_HEADER,
        ["n1", 1, 0.12, 0.1, {"group": "net", "nodeWeight": 3, "nodeMaterial": "|NM_METAL"}]]}
    plan, context = planned(documents)
    assert set(plan.positions) == {"n1", "n2", "n3", "n4"}
    assert rewritten(plan, context)["nodes"][2] == documents["net"]["nodes"][2]
    changed = rewritten(plan, context, "child")["nodes"][1]
    assert changed[1:4] == [-1, 0.12, 0.1]
    assert changed[-1] == documents["child"]["nodes"][1][-1]


def test_repeated_node_instance_is_still_ambiguous():
    context, selected = context_for(window_net())
    selected["part_instances"].append(copy.deepcopy(selected["part_instances"][-1]))
    plan = jbeam_structures.plan_jbeam_structures(core, context, "config", selected,
                                               {"net_mesh": core.MODE_MIRROR}, {}, core.HAND_RHD)
    assert not plan.positions
    assert not plan.edits


def coupled_halves():
    documents = window_net()
    for side, sign in (("left", 1), ("right", -1)):
        part = {"slotType": side, "nodes": [NODE_HEADER], "beams": [BEAM_HEADER],
                "flexbodies": [["mesh", "[group]:"]],
                "controller": [["fileName"], ["advancedCouplerControl", {"name": side + "_latches"}]]}
        for end, y in (("front", 1 if sign == 1 else 1.2), ("rear", 2)):
            names = [f"{side}_{end}{i}" for i in range(3)]
            group = side + "_" + end
            for i, name in enumerate(names):
                part["nodes"].append([name, sign, y + i * 0.1, i * 0.2, {"group": group}])
            part["beams"].extend([[names[0], names[1]], [names[1], names[2]], [names[2], names[0]]])
            part["flexbodies"].append([group + "_mesh", [group]])
        part["beams"].extend([[side + "_front0", side + "_rear0"],
                               [side + "_front0", "a" if sign == 1 else "a_target"]])
        part[side + "_latches"] = {"couplerNodes": [["cid1", "cid2"],
            [side + "_front0", side + "_front1"], [side + "_rear0", side + "_rear1"]]}
        documents[side] = part
    del documents["net"]
    modes = {f"{side}_{end}_mesh": core.MODE_MIRROR for side in ("left", "right") for end in ("front", "rear")}
    return documents, modes


def test_complete_coupled_assembly_takes_precedence_over_partial_rebinding():
    documents, modes = coupled_halves()
    plan, context = planned(documents, modes=modes)
    assert len(plan.positions) == 12
    assert all(decision["status"] == "fixed" for decision in plan.decisions)
    for side in ("left", "right"):
        result = rewritten(plan, context, side)
        assert result["flexbodies"] == documents[side]["flexbodies"]
        assert result[side + "_latches"] == documents[side][side + "_latches"]


def test_failed_complete_coupler_keeps_safe_existing_bindings():
    documents, modes = coupled_halves()
    documents["left"]["opaqueController"] = {"node": "left_rear2"}
    plan, _ = planned(documents, modes=modes)
    assert not plan.positions
    rebound = {mesh for decision in plan.decisions if decision["status"] == "rebound" for mesh in decision["meshes"]}
    assert rebound == {"left_rear_mesh", "right_rear_mesh"}
