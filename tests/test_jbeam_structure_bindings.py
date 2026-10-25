from __future__ import annotations

import copy

import pytest

from beamxp import hand_drive_core as core
from test_jbeam_structures import BEAM_HEADER, NODE_HEADER, planned, reasons, rewritten, window_net


def test_shared_external_group_member_remains_a_mount_and_binding_follows_it():
    documents = window_net()
    documents["frame"]["nodes"][2].append({"group": ["frame", "net"]})
    # 2026-10-25: The destination anchor's coordinates remain an expression;
    # only literal membership in a private flexbody group needs adding.
    documents["frame"]["nodes"][3][1] = "$=-1"
    plan, context = planned(documents)
    assert set(plan.positions) == {"n1", "n2", "n3", "n4"}
    result = rewritten(plan, context)
    binding = result["flexbodies"][1][1][0]
    assert binding.startswith("beamxp_binding_")
    for row in result["nodes"][2:]:
        assert binding in row[-1]["group"]
    frame = rewritten(plan, context, "frame")
    assert frame["nodes"][2] == documents["frame"]["nodes"][2]
    assert frame["nodes"][3][1] == "$=-1"
    assert binding in frame["nodes"][3][-1]["group"]
    assert result["beams"][2][1] == "a_target"


def test_same_owner_conflict_is_not_reclassified_as_a_mount():
    documents = window_net()
    documents["net"]["flexbodies"].append(["fixed_mesh", ["net"]])
    plan, _ = planned(documents)
    assert not plan.edits
    assert "shared" in reasons(plan)


def test_complete_ungrouped_rigidifier_follows_its_box():
    documents = window_net()
    documents["net"]["nodes"].append(["rigidifier", 1.1, .2, .2, {"group": ""}])
    documents["net"]["beams"].extend([["rigidifier", n] for n in ("n1", "n2", "n3", "n4")])
    plan, _ = planned(documents)
    assert plan.positions["rigidifier"] == (-1.1, .2, .2)


def test_rigidifier_with_an_external_dependency_is_not_silently_adopted():
    documents = window_net()
    documents["net"]["nodes"].append(["rigidifier", 1.1, .2, .2, {"group": ""}])
    documents["net"]["beams"].extend([["rigidifier", n] for n in ("n1", "n2", "n3", "a")])
    plan, _ = planned(documents)
    assert not plan.positions


def spring_pair():
    nodes = [NODE_HEADER]
    for sign, side in [(1, "a"), (-1, "b")]:
        nodes.extend([{"group": side, "nodeWeight": 1},
                      [side+"1", sign, 0, 0], [side+"2", sign, 0, 1], [side+"3", sign, 1, 1]])
    return {
        "suspension": {"slotType": "main", "nodes": nodes,
                       "flexbodies": [["mesh", "[group]:"], ["damper_a", ["a"]], ["damper_b", ["b"]]],
                       "beams": [BEAM_HEADER, {"beamSpring": 100, "beamDamp": 5},
                                 ["a1", "a2", {"breakGroup": "damage_a"}], ["a2", "a3"],
                                 ["b1", "b2", {"breakGroup": "damage_b"}], ["b2", "b3"]]},
        "spring": {"slotType": "spring", "flexbodies": [["mesh", "[group]:"], ["spring_mesh", ["a"]]]},
    }


def test_spring_rebinds_to_matching_live_opposite_group_without_moving_suspension():
    documents = spring_pair()
    plan, context = planned(documents, modes={"spring_mesh": core.MODE_MIRROR})
    assert not plan.positions
    assert plan.required_parts == {"spring"}
    assert rewritten(plan, context, "spring")["flexbodies"][1][1] == ["b"]
    assert rewritten(plan, context, "suspension") == documents["suspension"]
    assert any(d["status"] == "rebound" for d in plan.decisions)


@pytest.mark.parametrize("problem", ["stiffness", "mass", "ambiguous", "actuator", "mesh_damage"])
def test_rebinding_requires_unambiguous_matching_physical_support(problem):
    documents = spring_pair()
    if problem == "stiffness":
        documents["suspension"]["beams"][4][-1]["beamSpring"] = 200
    elif problem == "mass":
        documents["suspension"]["nodes"][5]["nodeWeight"] = 2
    elif problem == "ambiguous":
        documents["suspension"]["nodes"][5]["group"] = ["b", "duplicate"]
    elif problem == "actuator":
        documents["suspension"]["hydros"] = [BEAM_HEADER, ["a1", "a2"], ["b1", "b2"]]
    else:
        documents["spring"]["flexbodies"][1].append({"deformGroup": "spring_damage"})
    plan, _ = planned(documents, modes={"spring_mesh": core.MODE_MIRROR})
    assert not plan.edits


@pytest.mark.parametrize("device,config", [
    ("hydraulicPump", {"pumpLoopNode": "rigidifier"}),
    ("electricMotor", {"torqueReactionNodes:": ["rigidifier"]}),
])
def test_identified_point_only_powertrain_consumers_follow_rigidifier(device, config):
    documents = window_net()
    documents["net"]["nodes"].append(["rigidifier", 1.1, .2, .2, {"group": ""}])
    documents["net"]["beams"].extend([["rigidifier", n] for n in ("n1", "n2", "n3", "n4")])
    documents["drive"] = {"slotType": "drive", "powertrain": [["type", "name"], [device, "device1"]], "device1": config}
    original = copy.deepcopy(documents["drive"])
    plan, context = planned(documents)
    assert "rigidifier" in plan.positions
    assert rewritten(plan, context, "drive") == original


def test_motor_reaction_triad_is_not_treated_as_a_point_sound_source():
    documents = window_net()
    documents["drive"] = {"slotType": "drive", "powertrain": [["type", "name"], ["electricMotor", "device1"]],
                          "device1": {"torqueReactionNodes:": ["n1", "n2", "n3"]}}
    plan, _ = planned(documents)
    assert not plan.positions
    assert "Unsupported node consumer" in reasons(plan)
