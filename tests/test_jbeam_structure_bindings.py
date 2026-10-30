from __future__ import annotations

import copy

import pytest
from test_jbeam_structures import (
    BEAM_HEADER,
    NODE_HEADER,
    mock_surface_cloud,
    planned,
    reasons,
    rewritten,
    window_net,
)

from beamxp import hand_drive_core as core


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


def test_unnamed_counterpart_gets_private_binding_without_moving_nodes():
    documents = spring_pair()
    documents['suspension']['nodes'][5]['group'] = 'chassis'
    documents['suspension']['nodes'].append(['extra', -3, 2, 0])
    plan, context = planned(documents, modes={'spring_mesh': core.MODE_MIRROR})
    assert not plan.positions
    target = rewritten(plan, context, 'spring')['flexbodies'][1][1][0]
    assert target.startswith('beamxp_binding_')
    node_rows = rewritten(plan, context, 'suspension')['nodes']
    for row in node_rows[6:9]:
        assert set(row[-1]['group']) == {'chassis', target}
    assert node_rows[9] == ['extra', -3, 2, 0]
    assert rewritten(plan, context, 'suspension')['beams'] == documents['suspension']['beams']


def test_unnamed_counterpart_does_not_bypass_spring_mismatch():
    documents = spring_pair()
    documents['suspension']['nodes'][5]['group'] = 'chassis'
    documents['suspension']['nodes'].append(['extra', -3, 2, 0])
    documents['suspension']['beams'][4][-1]['beamSpring'] = 200
    plan, _ = planned(documents, modes={'spring_mesh': core.MODE_MIRROR})
    assert not plan.edits


def test_explicit_default_precompression_matches_absent_default():
    documents = spring_pair()
    documents['suspension']['beams'][4][-1]['beamPrecompression'] = 1
    plan, context = planned(documents, modes={'spring_mesh': core.MODE_MIRROR})
    assert rewritten(plan, context, 'spring')['flexbodies'][1][1] == ['b']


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


def near_symmetric_cab(offset=0.028):
    # 2026-10-25: the Percheron cab's c21ll/c21rr sit 28 mm off each other's
    # mirror image; a reflected trim mesh on that cage should still count it.
    return {
        "cab": {"slotType": "main",
                "nodes": [NODE_HEADER, {"group": "cab", "nodeWeight": 5},
                          ["c1l", 1, 0, 0], ["c1r", -1, 0, 0], ["c2l", 1, 1, 0], ["c2r", -1, 1, 0],
                          ["c21ll", 1, 0, 1], ["c21rr", -1 - offset, 0, 1]],
                "flexbodies": [["mesh", "[group]:"], ["cab_mesh", ["cab"]]],
                "beams": [BEAM_HEADER, ["c1l", "c1r"], ["c2l", "c2r"], ["c21ll", "c21rr"]]},
        "trim": {"slotType": "trim", "flexbodies": [["mesh", "[group]:"], ["trim_mesh", ["cab"]]]},
    }


def test_near_symmetric_cage_needs_the_users_tolerance_and_reports_what_it_used():
    modes = {"trim_mesh": core.MODE_MIRROR}
    plan, _ = planned(near_symmetric_cab(), modes=modes)
    assert not any(d["status"] == "existing" and d["meshes"] == ["trim_mesh"] for d in plan.decisions)

    plan, context = planned(near_symmetric_cab(), modes=modes, symmetry_tolerance=0.03)
    [decision] = [d for d in plan.decisions if d["meshes"] == ["trim_mesh"]]
    assert decision["status"] == "existing"
    assert decision["mirrorDeviations"] == {"c21ll": pytest.approx(0.028), "c21rr": pytest.approx(0.028)}
    assert not plan.positions
    assert rewritten(plan, context, "trim") == near_symmetric_cab()["trim"]


def test_tolerance_does_not_accept_a_cage_further_off_than_it_allows():
    plan, _ = planned(near_symmetric_cab(offset=0.05), modes={"trim_mesh": core.MODE_MIRROR}, symmetry_tolerance=0.03)
    assert not any(d["status"] == "existing" and d["meshes"] == ["trim_mesh"] for d in plan.decisions)


def test_own_symmetric_group_is_existing_support_beside_an_untransformed_mesh():
    # 2026-10-25: the Percheron's front fender shares its symmetric group with
    # markers that stay put; its own nodes already cover the reflection.
    documents = {"fenders": {"slotType": "main",
                             "nodes": [NODE_HEADER, {"group": "fenders", "nodeWeight": 2},
                                       ["f1l", 1, 0, 0], ["f1r", -1, 0, 0], ["f2l", 1, 1, 0], ["f2r", -1, 1, 0]],
                             "flexbodies": [["mesh", "[group]:"], ["fender_L", ["fenders"]], ["marker", ["fenders"]]],
                             "beams": [BEAM_HEADER, ["f1l", "f1r"], ["f2l", "f2r"]]}}
    plan, _ = planned(documents, modes={"fender_L": core.MODE_MIRROR})
    [decision] = [d for d in plan.decisions if d["meshes"] == ["fender_L"]]
    assert decision["status"] == "existing"
    assert "mirrorDeviations" not in decision
    assert not plan.edits


def knuckle_pair():
    # 2026-10-25: the Percheron's off-road knuckles: exactly mirrored groups on
    # the axle part that also owns the meshes, each with a collision triangle.
    nodes = [NODE_HEADER]
    for sign, side in [(1, "l"), (-1, "r")]:
        nodes.extend([{"group": "knuckle_" + side, "nodeWeight": 20},
                      ["a" + side, sign, 0, 0], ["b" + side, sign, 0.3, 0], ["c" + side, sign, 0, 0.3]])
    return {"axle": {"slotType": "main", "nodes": nodes,
                     "flexbodies": [["mesh", "[group]:"], ["knuckle_L", ["knuckle_l"]], ["knuckle_R", ["knuckle_r"]],
                                    ["brake_L", ["knuckle_l"]]],
                     "beams": [BEAM_HEADER, ["al", "bl"], ["bl", "cl"], ["ar", "br"], ["br", "cr"]],
                     "triangles": [["id1:", "id2:", "id3:"], ["al", "bl", "cl"], ["ar", "cr", "br"]]}}


def test_own_part_meshes_swap_onto_exactly_mirrored_groups():
    documents = knuckle_pair()
    plan, context = planned(documents, modes={"knuckle_L": core.MODE_MIRROR, "knuckle_R": core.MODE_MIRROR})
    assert not plan.positions
    flexbodies = rewritten(plan, context, "axle")["flexbodies"]
    assert flexbodies[1][1] == ["knuckle_r"] and flexbodies[2][1] == ["knuckle_l"]
    assert flexbodies[3][1] == ["knuckle_l"]  # the untransformed brake keeps its own side
    assert {d["meshes"][0] for d in plan.decisions if d["status"] == "rebound"} == {"knuckle_L", "knuckle_R"}


def test_an_actuator_inside_the_group_still_blocks_the_swap():
    documents = knuckle_pair()
    documents["axle"]["hydros"] = [BEAM_HEADER, ["al", "cl"], ["ar", "cr"]]
    plan, _ = planned(documents, modes={"knuckle_L": core.MODE_MIRROR, "knuckle_R": core.MODE_MIRROR})
    assert not any(d["status"] == "rebound" for d in plan.decisions)


def door_pair(offset=0.0):
    # 2026-10-25: the Percheron's doors: one part per side, mirrored nodes,
    # and collision triangles labelled with their own side's group.
    documents = {"cab": {"slotType": "main", "slots": [["type", "default"], ["door_L", "door_L"], ["door_R", "door_R"]]}}
    for sign, side in [(1, "L"), (-1, "R")]:
        tag = side.lower()
        x = sign + (0 if sign > 0 else -offset)
        documents["door_" + side] = {
            "slotType": "door_" + side,
            "nodes": [NODE_HEADER, {"group": "door_" + side, "nodeWeight": 2},
                      ["d1" + tag, sign, 0, 0], ["d2" + tag, sign, 1, 0], ["d3" + tag, x, 0, 1]],
            "flexbodies": [["mesh", "[group]:"], ["door_" + side + "_mesh", ["door_" + side], {"deformGroup": "door_" + tag}]],
            "beams": [BEAM_HEADER, ["d1" + tag, "d2" + tag], ["d2" + tag, "d3" + tag]],
            "triangles": [["id1:", "id2:", "id3:", "group"], ["d1" + tag, "d2" + tag, "d3" + tag, "door_" + side]],
        }
    return documents


SWAPPED_DOORS = {"door_L_mesh": "door_R_mesh", "door_R_mesh": "door_L_mesh"}


def test_swap_mesh_on_mirrored_handed_parts_is_existing_support():
    modes = dict.fromkeys(SWAPPED_DOORS, core.MODE_MIRROR_STRUCTURAL)
    plan, _ = planned(door_pair(), modes=modes, swap_sources=SWAPPED_DOORS)
    decisions = {d["meshes"][0]: d for d in plan.decisions}
    assert decisions["door_L_mesh"]["status"] == "existing"
    assert decisions["door_L_mesh"]["sourceGroups"] == ["door_R"]
    assert decisions["door_L_mesh"]["targetGroups"] == ["door_L"]
    assert decisions["door_R_mesh"]["status"] == "existing"
    assert not plan.edits and not plan.positions


def test_swap_mesh_off_mirror_needs_the_tolerance_and_reports_the_miss():
    modes = dict.fromkeys(SWAPPED_DOORS, core.MODE_MIRROR_STRUCTURAL)
    plan, _ = planned(door_pair(offset=0.02), modes=modes, swap_sources=SWAPPED_DOORS)
    decision = next(d for d in plan.decisions if d["meshes"] == ["door_L_mesh"])
    assert decision["status"] == "visual-only"
    assert decision["mirrorMiss"] == pytest.approx(0.02)

    plan, _ = planned(door_pair(offset=0.02), modes=modes, swap_sources=SWAPPED_DOORS, symmetry_tolerance=0.03)
    decision = next(d for d in plan.decisions if d["meshes"] == ["door_L_mesh"])
    assert decision["status"] == "existing"
    assert decision["mirrorDeviations"] == {"d3r": pytest.approx(0.02)}


def test_swap_mesh_without_its_twin_in_the_trim_is_visual_only():
    documents = door_pair()
    documents["door_R"]["flexbodies"] = [["mesh", "[group]:"]]
    plan, _ = planned(documents, modes={"door_L_mesh": core.MODE_MIRROR_STRUCTURAL},
                      swap_sources={"door_L_mesh": "door_R_mesh"})
    [decision] = [d for d in plan.decisions if d["meshes"] == ["door_L_mesh"]]
    assert decision["status"] == "visual-only"
    assert "not bound" in decision["reason"]


def planned_trim(monkeypatch, documents, art, **options):
    def cloud(context, mesh, placement, max_points=350):
        if mesh != "trim_mesh":
            return None
        offset = [placement.matrices[0][axis][3] for axis in range(3)]
        return [tuple(point[axis] + offset[axis] for axis in range(3)) for point in art]

    mock_surface_cloud(monkeypatch, cloud)
    return planned(documents, modes={"trim_mesh": core.MODE_MIRROR}, **options)


def test_mirrored_trim_whose_art_still_sits_on_its_handed_group_is_existing(monkeypatch):
    # 2026-10-25: the Percheron's cab trim; its cab group is not its own mirror
    # image, but the trim sits on the part of it that is.
    plan, _ = planned_trim(monkeypatch, near_symmetric_cab(offset=0.05), [(0.9, 0, 0)], symmetry_tolerance=0.03)
    [decision] = [d for d in plan.decisions if d["meshes"] == ["trim_mesh"]]
    assert decision["status"] == "existing"
    assert decision["targetGroups"] == ["cab"]
    assert not plan.edits


def test_every_placement_of_a_mesh_must_keep_its_support(monkeypatch):
    # 2026-10-25: the U-bolts sit on two axles; each row is measured where it
    # places the mesh. This second row lands by the off-mirror c21 nodes.
    documents = near_symmetric_cab(offset=0.05)
    documents["trim"]["flexbodies"].append(["trim_mesh", ["cab"], {"pos": {"x": 0, "y": 0, "z": 1}}])
    # A heavier c21rr keeps the whole-group mirror check out of it at 6 cm.
    documents["cab"]["nodes"].insert(7, {"nodeWeight": 6})
    plan, _ = planned_trim(monkeypatch, documents, [(0.9, 0, 0)], symmetry_tolerance=0.03)
    assert not any(d["status"] == "existing" and d["meshes"] == ["trim_mesh"] for d in plan.decisions)

    plan, _ = planned_trim(monkeypatch, documents, [(0.9, 0, 0)], symmetry_tolerance=0.06)
    [decision] = [d for d in plan.decisions if d["meshes"] == ["trim_mesh"]]
    assert decision["status"] == "existing"
    assert decision["sourceGroups"] == ["cab", "cab"]
    assert decision["supportChange"] == pytest.approx(0.05)


def test_meshes_of_separately_converted_parts_are_not_visual_only():
    # 2026-10-25: the Percheron 8x8's mirror parts are replaced by Equivalent
    # Parts; the structure pass excludes them and must not report them.
    modes = dict.fromkeys(SWAPPED_DOORS, core.MODE_MIRROR_STRUCTURAL)
    plan, _ = planned(door_pair(offset=0.2), modes=modes, swap_sources=SWAPPED_DOORS,
                      excluded_parts=("door_L", "door_R"))
    assert sorted((d["meshes"], d["status"]) for d in plan.decisions) == [
        (["door_L_mesh"], "separate"), (["door_R_mesh"], "separate")]
