from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from beamxp import hand_drive_core as core
from beamxp import jbeam_structures
from beamxp.core import sjson

NODE_HEADER = ["id", "posX", "posY", "posZ"]
BEAM_HEADER = ["id1:", "id2:"]


def window_net():
    return {
        "frame": {
            "slotType": "main",
            "nodes": [
                NODE_HEADER,
                {"group": "frame", "nodeWeight": 10},
                ["a", 1, 0, 0], ["a_target", -1, 0, 0],
                ["b", 1, 0, 0.5], ["b_target", -1, 0, 0.5],
                ["c", 1, 0.5, 0], ["c_target", -1, 0.5, 0],
            ],
            "flexbodies": [["mesh", "[group]:"], ["frame_mesh", ["frame"]]],
        },
        "net": {
            "slotType": "net",
            "nodes": [
                NODE_HEADER,
                {"group": "net", "nodeWeight": 0.1, "selfCollision": False},
                ["n1", 1, 0.1, 0.1], ["n2", 1, 0.3, 0.1],
                ["n3", 1, 0.3, 0.3], ["n4", 1, 0.1, 0.3],
            ],
            "flexbodies": [["mesh", "[group]:"], ["net_mesh", ["net"]]],
            "beams": [
                BEAM_HEADER,
                {"beamSpring": 1200, "beamDamp": 15, "beamStrength": 200},
                ["n1", "a"], ["n2", "b"], ["n3", "c"],
                ["n1", "n2", {"beamPrecompression": 0.97}],
                ["n2", "n3"], ["n3", "n4"], ["n4", "n1"],
            ],
            "triangles": [
                ["id1:", "id2:", "id3:"],
                {"dragCoef": 3, "triangleType": "NONCOLLIDABLE"},
                ["n1", "n2", "n3"],
            ],
            "quads": [
                ["id1:", "id2:", "id3:", "id4:"],
                ["n1", "n2", "n3", "n4", {"dragCoef": 2}],
            ],
        },
    }


def context_for(documents, *, inherited=None):
    inherited = inherited or {}
    selected = {
        "part_instances": [
            {
                "instance_id": f"/{part}/",
                "part_id": part,
                "slot_id": part,
                "slot_path": f"/{part}/",
                "inherited_options": tuple(inherited.get(part, ())),
            }
            for part in documents
        ],
    }
    context = core.VehicleContext(
        source_zip=Path("synthetic.zip"),
        vehicle_id="synthetic",
        vehicle_path="vehicles/synthetic/",
        dae_paths=[],
        variants={},
        objects={},
        preview_by_id={},
        jbeam_texts={},
        node_positions={},
        project_dir=Path("synthetic-project"),
        part_body_index={
            part: (json.dumps({part: document}), f"{part}.jbeam")
            for part, document in documents.items()
        },
    )
    context.selected_parts_cache["config"] = selected
    return context, selected


def planned(documents, *, modes=None, magnitudes=None, inherited=None, excluded_parts=()):
    context, selected = context_for(documents, inherited=inherited)
    plan = jbeam_structures.plan_jbeam_structures(
        core, context, "config", selected,
        {"net_mesh": core.MODE_MIRROR} if modes is None else modes,
        magnitudes or {}, core.HAND_RHD, excluded_parts,
    )
    return plan, context


def rewritten(plan, context, part="net"):
    source = context.part_body_index[part][0]
    return sjson.decode(plan.rewrite(part, source))[part]


def reasons(plan):
    return " ".join(decision["reason"] for decision in plan.decisions)


def test_reflected_window_net_reconnects_and_preserves_physical_properties():
    documents = window_net()
    original = copy.deepcopy(documents)
    plan, context = planned(documents)

    assert set(plan.positions) == {"n1", "n2", "n3", "n4"}
    assert plan.required_parts == {"net"}
    assert plan.positions["n1"] == (-1, 0.1, 0.1)
    result = rewritten(plan, context)
    assert result["beams"][2:5] == [
        ["n1", "a_target"], ["n2", "b_target"], ["n3", "c_target"],
    ]
    assert result["beams"][1] == original["net"]["beams"][1]
    assert result["beams"][5] == original["net"]["beams"][5]
    assert result["nodes"][1] == original["net"]["nodes"][1]
    assert result["triangles"][2] == ["n1", "n3", "n2"]
    assert result["quads"][1] == ["n1", "n4", "n3", "n2", {"dragCoef": 2}]
    assert plan.rewrite("frame", context.part_body_index["frame"][0]) == context.part_body_index["frame"][0]
    assert documents == original


@pytest.mark.parametrize("other_mode", [core.MODE_SKIP, core.MODE_TRANSLATE])
def test_shared_binding_requires_every_mesh_to_agree(other_mode):
    documents = window_net()
    documents["net"]["flexbodies"].append(["other_mesh", ["net"]])
    plan, context = planned(documents, modes={"net_mesh": core.MODE_MIRROR, "other_mesh": other_mode})
    assert not plan.positions
    assert not plan.edits
    assert "shared" in reasons(plan)
    assert rewritten(plan, context) == documents["net"]


@pytest.mark.parametrize("problem", ["missing", "ambiguous"])
def test_attachments_need_a_unique_destination(problem):
    documents = window_net()
    if problem == "missing":
        documents["frame"]["nodes"] = [row for row in documents["frame"]["nodes"] if not isinstance(row, list) or row[0] != "a_target"]
    else:
        documents["frame"]["nodes"].append(["coincident_anchor", -1, 0, 0])
    plan, _ = planned(documents)
    assert not plan.edits
    assert "unique equivalent" in reasons(plan)


def test_coincident_anchor_in_another_part_does_not_override_ownership():
    documents = window_net()
    documents["other"] = {"slotType": "other", "nodes": [NODE_HEADER, {"nodeWeight": 10}, ["coincident_anchor", -1, 0, 0]]}
    plan, context = planned(documents)
    assert rewritten(plan, context)["beams"][2] == ["n1", "a_target"]


@pytest.mark.parametrize("inherited_move", [False, True])
def test_node_move_is_inverted_when_writing_reflected_coordinates(inherited_move):
    documents = window_net()
    for row in documents["net"]["nodes"][2:]:
        row[1] = 0.75
    directive = {"nodeMove": {"x": 0.25, "y": 0, "z": 0}}
    if inherited_move:
        inherited = {"net": [json.dumps(directive)]}
    else:
        for row in documents["net"]["nodes"][2:]:
            row.append(copy.deepcopy(directive))
        inherited = None
    plan, context = planned(documents, inherited=inherited)
    assert plan.positions["n1"] == (-1, 0.1, 0.1)
    assert rewritten(plan, context)["nodes"][2][1] == -1.25


def test_disagreement_with_selected_node_positions_is_left_unchanged():
    documents = window_net()
    documents["net"]["nodes"][1]["nodeMove"] = {"x": 0.25, "y": 0, "z": 0}
    plan, _ = planned(documents)
    assert not plan.edits
    assert "unresolved" in reasons(plan)


def test_unknown_controller_keeps_the_whole_assembly():
    documents = window_net()
    documents["net"]["customLatch"] = {"couplerNodes": [["cid1", "cid2"], ["n1", "n2"]]}
    plan, context = planned(documents)
    assert not plan.edits
    assert "Unsupported" in reasons(plan)
    assert rewritten(plan, context) == documents["net"]


def test_reflected_actuator_reconnects_and_preserves_steering_response():
    documents = window_net()
    documents["net"]["torsionHydros"] = [["id1:", "id2:", "id3:", "id4:"], ["n1", "n2", "n3", "a", {"factor": 0.2}]]
    plan, context = planned(documents)
    assert plan.positions
    assert rewritten(plan, context)["torsionHydros"][1] == ["n1", "n2", "n3", "a_target", {"factor": 0.2}]


def test_unproven_actuator_response_keeps_the_complete_assembly_visual_only():
    documents = window_net()
    documents["net"]["torsionHydros"] = [["id1:", "id2:", "id3:", "id4:"], ["n1", "n2", "n3", "a", {"factor": 0.2, "inputCenter": 0.3}]]
    plan, context = planned(documents)
    assert not plan.edits
    assert "symmetric input" in reasons(plan)
    assert rewritten(plan, context) == documents["net"]


def test_controller_latch_and_ungrouped_actuator_arm_follow_the_moving_assembly():
    documents = window_net()
    documents["net"]["nodes"].extend([
        ["latch", 1, 0.1, 0.1, {"group": ""}],
        ["arm", 1.1, 0.1, 0.2, {"group": ""}],
    ])
    documents["net"]["beams"].extend([["latch", "n2"], ["latch", "n3"], ["arm", "n1"]])
    documents["net"]["torsionHydros"] = [["id1:", "id2:", "id3:", "id4:"], ["arm", "n1", "n2", "n3", {"factor": 0.2, "inputSource": "latch"}]]
    documents["net"]["controller"] = [["fileName"], ["advancedCouplerControl", {"name": "adjuster"}]]
    documents["net"]["adjuster"] = {"couplerNodes": [["cid1", "cid2"], ["latch", "n1"]], "soundNode:": ["n1"]}
    plan, context = planned(documents)
    assert set(plan.positions) == {"n1", "n2", "n3", "n4", "latch", "arm"}
    result = rewritten(plan, context)
    assert result["adjuster"] == documents["net"]["adjuster"]
    assert result["controller"] == documents["net"]["controller"]
    assert result["torsionHydros"][1][-1]["factor"] == -0.2


def latched_net(break_group):
    documents = window_net()
    documents["net"]["nodes"].append(["latch", 1, 0.1, 0.1, {"group": ""}])
    documents["net"]["beams"].extend([["latch", "n2", {"breakGroup": break_group}], ["latch", "n3"]])
    documents["net"]["controller"] = [["fileName"], ["advancedCouplerControl", {"name": "adjuster"}]]
    documents["net"]["adjuster"] = {
        "couplerNodes": [["cid1", "cid2", "breakGroup"], ["latch", "n1", break_group]],
        "soundNode:": ["n1"],
    }
    return documents


def test_coupler_break_group_kept_by_the_moving_assembly_is_supported():
    # 2026-10-24: the Percheron mixer's folding stairs latch on breakGroup
    # "mixer_ladder", carried only by the ladder's own beams.
    documents = latched_net("ladder")
    plan, context = planned(documents)
    assert {"n1", "latch"} <= set(plan.positions)
    result = rewritten(plan, context)
    assert result["adjuster"] == documents["net"]["adjuster"]
    assert result["beams"][-2][-1] == {"breakGroup": "ladder"}


def test_coupler_break_group_renamed_by_its_counterpart_keeps_the_assembly():
    documents = latched_net("ladder")
    documents["net"]["beams"][2].append({"breakGroup": "ladder"})
    documents["frame"]["beams"] = [BEAM_HEADER, ["a", "b", {"breakGroup": "ladder"}], ["a_target", "b_target", {"breakGroup": "cloud"}]]
    plan, context = planned(documents)
    assert not plan.edits
    assert "coupler's breakGroup" in reasons(plan)
    assert rewritten(plan, context) == documents["net"]


def test_moving_coupler_node_shares_its_break_group_with_its_own_beams():
    # 2026-10-24: the mixer chute's couplerWeld nodes carry "mixer_chute",
    # the group of the chute's own swing beams.
    documents = window_net()
    documents["net"]["nodes"][2].append({"couplerTag": "hinge", "couplerWeld": True, "breakGroup": "swing"})
    documents["net"]["beams"][3].append({"breakGroup": "swing"})
    plan, context = planned(documents)
    assert set(plan.positions) == {"n1", "n2", "n3", "n4"}
    assert rewritten(plan, context)["nodes"][2][-1]["breakGroup"] == "swing"


def test_moving_node_break_group_that_needs_renaming_keeps_the_assembly():
    documents = window_net()
    documents["net"]["nodes"][2].append({"couplerTag": "hinge", "couplerWeld": True, "breakGroup": "banana"})
    documents["net"]["beams"][2].append({"breakGroup": "banana"})
    documents["frame"]["beams"] = [BEAM_HEADER, ["a", "b", {"breakGroup": "banana"}], ["a_target", "b_target", {"breakGroup": "cloud"}]]
    plan, _ = planned(documents)
    assert not plan.edits
    assert "moving node's breakGroup" in reasons(plan)


def test_damage_group_reconnects_by_physical_counterpart_without_name_patterns():
    documents = window_net()
    documents["net"]["beams"][2].append({"breakGroup": "banana", "breakGroupType": 1})
    documents["frame"]["beams"] = [BEAM_HEADER, ["a", "b", {"breakGroup": "banana"}], ["a_target", "b_target", {"breakGroup": "cloud"}]]
    plan, context = planned(documents)
    assert plan.positions
    assert rewritten(plan, context)["beams"][2] == ["n1", "a_target", {"breakGroup": "cloud", "breakGroupType": 1}]


def asymmetric_mounts():
    documents = window_net()
    documents["frame"]["nodes"][3][2] = 0.02
    documents["frame"]["beams"] = [BEAM_HEADER, ["a", "b"], ["b", "c"], ["c", "a"],
                                    ["a_target", "b_target"], ["b_target", "c_target"], ["c_target", "a_target"]]
    return documents


def test_small_asymmetric_mount_is_reattached_with_explicit_rest_length_evidence():
    plan, context = planned(asymmetric_mounts())
    assert plan.positions
    assert rewritten(plan, context)["beams"][2] == ["n1", "a_target"]
    evidence = next(d["attachments"] for d in plan.decisions if d["status"] == "fixed")
    assert evidence["changedMountingRows"] == [["net", "beams", 2]]
    assert evidence["mountingBeams"][0]["afterLength"] == pytest.approx((0.08 ** 2 + 0.1 ** 2) ** 0.5)


@pytest.mark.parametrize("problem", ["connectivity", "hydro", "bounded", "too_far"])
def test_approximate_mounts_do_not_relax_mechanism_or_connectivity_checks(problem):
    documents = asymmetric_mounts()
    if problem == "connectivity":
        del documents["frame"]["beams"]
    elif problem == "hydro":
        documents["net"]["hydros"] = [BEAM_HEADER, ["n1", "a", {"inputSource": "latch"}]]
    elif problem == "bounded":
        documents["net"]["beams"][2].append({"beamType": "|SUPPORT"})
    else:
        documents["frame"]["nodes"][3][2] = 0.21
    plan, _ = planned(documents)
    assert not plan.edits


def test_window_net_reattaches_to_opposite_articulated_door_and_follows_its_swing():
    documents = window_net()
    frame = documents.pop("frame")
    for side, ids in (("one", {"a", "b", "c"}), ("two", {"a_target", "b_target", "c_target"})):
        names = sorted(ids)
        documents[side] = {
            "slotType": side,
            "nodes": [NODE_HEADER, {"nodeWeight": 10}, *[row for row in frame["nodes"][2:] if row[0] in ids]],
            "beams": [BEAM_HEADER, [names[0], names[1]], [names[1], names[2]], [names[2], names[0]]],
            "doorControl": {"hingeNodes": names[:2]},
        }
    plan, context = planned(documents)
    assert plan.positions
    result = rewritten(plan, context)

    def swing(point, side, angle):
        x, y, z = point
        x -= side
        return (side + math.cos(angle) * x - math.sin(angle) * y,
                math.sin(angle) * x + math.cos(angle) * y, z)

    positions = {**plan.before_positions, **plan.positions}
    for degrees in (0, 15, 65):
        angle = math.radians(degrees)
        for source, target in zip(documents["net"]["beams"][2:5], result["beams"][2:5]):
            assert target[1] in {"a_target", "b_target", "c_target"}
            source_length = math.dist(*(swing(plan.before_positions[name], 1, angle) for name in source))
            target_length = math.dist(*(swing(positions[name], -1, -angle) for name in target))
            assert target_length == pytest.approx(source_length)
    for side in ("one", "two"):
        assert plan.rewrite(side, context.part_body_index[side][0]) == context.part_body_index[side][0]


def test_physical_clone_ids_are_trim_specific_but_visual_clone_ids_stay_shared():
    documents = window_net()
    context, selected = context_for(documents)
    selected.update(parts=set(documents), main_part="frame")
    modes = {"net_mesh": core.MODE_MIRROR}
    planner = core.write_generated_jbeam_and_configs.__globals__["_generated_clone_plan"]

    def clone_plan(config, required=()):
        return planner(context, selected, core.HAND_RHD, config, modes, {}, set(), required_structure_parts=set(required))
    assert clone_plan("trim_a") == clone_plan("trim_b")
    assert clone_plan("trim_a", {"net"})["net"] != clone_plan("trim_b", {"net"})["net"]


def test_disabled_visual_and_beam_rows_do_not_block_a_supported_structure():
    documents = window_net()
    documents["net"]["flexbodies"].append(["inactive_mesh", ["net"], {"disable": True}])
    documents["net"]["beams"].append(["n1", "absent_anchor", {"disable": True}])
    plan, context = planned(documents)
    assert set(plan.positions) == {"n1", "n2", "n3", "n4"}
    assert rewritten(plan, context)["beams"][-1] == ["n1", "absent_anchor", {"disable": True}]


def test_disabled_actuator_does_not_make_a_passive_candidate_unsupported():
    documents = window_net()
    documents["net"]["torsionHydros"] = [["id1:", "id2:", "id3:", "id4:"], ["n1", "n2", "n3", "a", {"factor": 0.2, "disable": True}]]
    plan, _ = planned(documents)
    assert set(plan.positions) == {"n1", "n2", "n3", "n4"}


def test_single_axis_lever_sound_follows_its_moved_node():
    documents = window_net()
    documents["net"]["controller"] = [["fileName"], ["propAnimation/singleAxisLever", {"name": "selector"}]]
    documents["net"]["selector"] = {"shiftSoundNode:": ["n1"], "gearCoordinates": [["gearIndex", "value"], [1, 1]]}
    plan, context = planned(documents)
    assert set(plan.positions) == {"n1", "n2", "n3", "n4"}
    assert rewritten(plan, context)["selector"] == documents["net"]["selector"]
    documents["net"]["selector"]["unknownFrameNode"] = "n2"
    rejected, _ = planned(documents)
    assert not rejected.positions
    assert "Unsupported node consumer: selector" in reasons(rejected)


@pytest.mark.parametrize("group_key", ["breakGroup", "deformGroup"])
def test_shared_damage_group_prevents_reconnecting_to_the_wrong_side(group_key):
    documents = window_net()
    documents["net"]["beams"][1][group_key] = "left_panel"
    documents["frame"]["beams"] = [BEAM_HEADER, ["a", "b", {group_key: "left_panel"}]]
    plan, context = planned(documents)
    assert not plan.edits
    assert f"Shared {group_key}" in reasons(plan)
    assert rewritten(plan, context) == documents["net"]


def test_candidates_cannot_use_another_moving_candidate_as_a_fixed_anchor():
    documents = {
        "first": {
            "slotType": "first",
            "nodes": [NODE_HEADER, ["p", 1, 0, 0, {"group": "first"}], ["p_fixed", 0, 0, 0]],
            "flexbodies": [["mesh", "[group]:"], ["first_mesh", ["first"]]],
            "beams": [BEAM_HEADER, ["p", "q"]],
        },
        "second": {
            "slotType": "second",
            "nodes": [NODE_HEADER, {"group": "second"}, ["q", 2, 0, 0], ["q_target", -2, 0, 0]],
            "flexbodies": [["mesh", "[group]:"], ["second_mesh", ["second"]]],
            "beams": [BEAM_HEADER, ["q", "q_target"]],
        },
    }
    plan, _ = planned(documents, modes={"first_mesh": core.MODE_MIRROR, "second_mesh": core.MODE_TRANSLATE}, magnitudes={"second_mesh": 1})
    assert not plan.edits
    assert len(plan.decisions) == 2
    assert all("conflicts" in decision["reason"] for decision in plan.decisions)


def test_already_relocated_parts_are_not_transformed_twice():
    plan, _ = planned(window_net(), excluded_parts={"net"})
    assert not plan.edits
    assert "ownership" in reasons(plan)


def test_header_node_links_override_colliding_inline_options():
    documents = window_net()
    documents["net"]["beams"].append(["n1", "c", {"id1:": "not_a_node"}])
    plan, context = planned(documents)
    assert plan.positions
    assert rewritten(plan, context)["beams"][-1] == ["n1", "c_target", {"id1:": "not_a_node"}]


@pytest.mark.parametrize("section", ["table_with_link", "table_without_link", "object"])
def test_unknown_node_consumers_are_preserved(section):
    documents = window_net()
    consumers = {
        "table_with_link": [["id1:", "id2:"], ["n1", "a"]],
        "table_without_link": [["attachment", "mode"], ["n1", "active"]],
        "object": {"controllerAnchor": "n1"},
    }
    documents["net"]["customMechanism"] = consumers[section]
    plan, _ = planned(documents)
    assert not plan.edits
    assert "Unsupported" in reasons(plan)


def test_expression_authored_node_coordinates_are_not_baked_to_literals():
    documents = window_net()
    documents["net"]["nodes"][2][1] = "$=1"
    plan, context = planned(documents)
    assert not plan.edits
    assert rewritten(plan, context)["nodes"][2][1] == "$=1"


def test_node_links_hidden_in_row_options_are_not_partially_rewritten():
    documents = window_net()
    documents["net"]["beams"][2].append({"id3:": "b"})
    plan, _ = planned(documents)
    assert not plan.edits
    assert "row options" in reasons(plan)


@pytest.mark.parametrize("missing_part", [False, True])
def test_incomplete_selected_graph_disables_physical_edits(missing_part):
    documents = window_net()
    documents["dependent"] = {"slotType": "dependent", "unknown": {"anchor": "n1"}}
    context, selected = context_for(documents)
    if missing_part:
        del context.part_body_index["dependent"]
    else:
        context.part_body_index["dependent"] = ('"dependent": { broken!', "dependent.jbeam")
    plan = jbeam_structures.plan_jbeam_structures(
        core, context, "config", selected, {"net_mesh": core.MODE_MIRROR}, {}, core.HAND_RHD,
    )
    assert not plan.edits
    assert "fully read" in reasons(plan)


def test_an_unrelated_authored_animation_is_preserved_by_source_row_edits():
    documents = window_net()
    documents["net"]["nodes"].insert(2, ["unrelated", 0.1, 2, 2, {"group": "other"}])
    documents["net"]["nodes"].insert(3, ["unrelated_axis", 0.1, 2, 3, {"group": "other"}])
    documents["net"]["beams"].insert(2, ["unrelated", "unrelated_axis"])
    plan, context = planned(documents)
    result = rewritten(plan, context)
    assert plan.positions
    assert result["nodes"][2:4] == documents["net"]["nodes"][2:4]
    assert result["beams"][2] == documents["net"]["beams"][2]
    assert result["beams"][3] == ["n1", "a_target"]


@pytest.mark.parametrize("section", ["triangles", "quads"])
def test_explicit_node_section_link_headers_preserve_surface_winding(section):
    documents = window_net()
    table = documents["net"][section]
    table[0] = [key + "nodes" for key in table[0]]
    plan, context = planned(documents)
    assert plan.positions
    result = rewritten(plan, context)[section]
    assert result[0] == table[0]
    row_index = 2 if section == "triangles" else 1
    assert result[row_index][:3] == (["n1", "n3", "n2"] if section == "triangles" else ["n1", "n4", "n3"])


def test_unresolved_node_in_a_shared_group_cannot_be_silently_omitted():
    documents = window_net()
    documents["net"]["nodes"].append(["unresolved", "$missing", 0.2, 0.2])
    plan, _ = planned(documents)
    assert not plan.edits
