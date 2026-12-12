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


def mock_surface_cloud(monkeypatch, reader):
    # 2026-10-30: Support fixtures declare which points are indexed by faces.
    # Degenerate triangles keep these point-only fixtures' original semantics.
    import numpy as np
    def triangles(context, mesh, placement):
        points = reader(context, mesh, placement, max_points=2**63 - 1)
        return None if points is None else np.repeat(np.asarray(points)[:, None, :], 3, axis=1)
    monkeypatch.setattr(core, "surface_triangles_for_resolved_placement", triangles)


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


def planned(documents, *, modes=None, magnitudes=None, inherited=None, excluded_parts=(), symmetry_tolerance=0.0,
            swap_sources=None):
    context, selected = context_for(documents, inherited=inherited)
    plan = jbeam_structures.plan_jbeam_structures(
        core, context, "config", selected,
        {"net_mesh": core.MODE_MIRROR} if modes is None else modes,
        magnitudes or {}, core.HAND_RHD, excluded_parts, symmetry_tolerance, swap_sources,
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
    # 2026-10-25: a real Move distance; a Move of 0 maps the net onto itself
    # and is honestly existing support for that mesh.
    plan, context = planned(documents, modes={"net_mesh": core.MODE_MIRROR, "other_mesh": other_mode},
                            magnitudes={"other_mesh": 0.3})
    if other_mode == core.MODE_TRANSLATE:
        # 2026-10-25: a reflection now outranks a translation on shared nodes
        # (Ashley's ruling for the Percheron dash cage); the Move mesh rides.
        assert set(plan.positions) == {"n1", "n2", "n3", "n4"}
        assert jbeam_structures.RIDES_ON_MOVED_REASON in reasons(plan)
        return
    assert not plan.positions
    assert not plan.edits
    assert "shared" in reasons(plan)
    assert all("other_mesh" not in d["meshes"] for d in plan.decisions)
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
    assert ("no compatible node within" if problem == "missing" else "ambiguous destination") in reasons(plan)


def test_coincident_anchor_in_another_part_does_not_override_ownership():
    documents = window_net()
    documents["other"] = {"slotType": "other", "nodes": [NODE_HEADER, {"nodeWeight": 10}, ["coincident_anchor", -1, 0, 0]]}
    plan, context = planned(documents)
    assert rewritten(plan, context)["beams"][2] == ["n1", "a_target"]


@pytest.mark.parametrize("difference", [None, "parent", "spring", "missing", "too_few", "coincident", "node_property"])
def test_single_node_siblings_require_matching_parent_mounts(difference):
    documents = window_net()
    frame = documents["frame"]
    frame["nodes"].extend([["d", 1, 1, 1], ["d_target", -1, 1, 1]])
    frame["beams"] = [BEAM_HEADER]
    for index, side in enumerate(("", "_target")):
        child = "child" + side
        # 2026-11-26: Tograc's quarterglass overrides one parent node on
        # each side. Both sets of mounting springs belong to the fitted body.
        documents[child] = {"slotType": child, "nodes": [NODE_HEADER, frame["nodes"][1], frame["nodes"][2 + index]]}
        for name in ("b", "c", "d"):
            if name == "d" and (difference == "too_few" or side and difference == "missing"):
                continue
            spring = 400 if side and difference == "spring" and name == "b" else 500
            frame["beams"].append(["a" + side, name + side, {"beamSpring": spring, "deformGroup": child}])
    if difference == "coincident":
        for side in ("", "_target"):
            frame["nodes"].append(["duplicate" + side, -1 if side else 1, 1, 1])
            frame["beams"].append(["a" + side, "duplicate" + side, {"beamSpring": 500}])
    if difference == "node_property":
        documents["child_target"]["nodes"][-1] = ["a_target", -1, 0, 0, {"frictionCoef": 0.5}]
    context, selected = context_for(documents)
    for instance in selected["part_instances"]:
        if instance["part_id"] in {"child", "child_target"}:
            other_parent = difference == "parent" and instance["part_id"] == "child_target"
            instance["parent_instance_id"] = "/net/" if other_parent else "/frame/"
    plan = jbeam_structures.plan_jbeam_structures(core, context, "config", selected,
                                                   {"net_mesh": core.MODE_MIRROR}, {}, core.HAND_RHD)
    if difference:
        assert not plan.positions and not plan.edits
    else:
        assert set(plan.positions) == {"n1", "n2", "n3", "n4"}
        assert rewritten(plan, context)["beams"][2] == ["n1", "a_target"]
        assert plan.required_parts == {"net"}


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


def test_disagreement_with_selected_node_positions_is_left_unchanged(monkeypatch):
    documents = window_net()
    documents["net"]["nodes"][1]["nodeMove"] = {"x": 0.25, "y": 0, "z": 0}
    resolve = core.selected_node_positions_for_config

    def disagree(*args):
        positions = dict(resolve(*args))
        positions['n1'] = (1., .1, .1)
        return positions

    # 2026-11-17: Section nodeMove is now resolved by both readers. Supply a
    # real disagreement so this still tests the unresolved-coordinate guard.
    monkeypatch.setattr(core, 'selected_node_positions_for_config', disagree)
    plan, _ = planned(documents)
    assert not plan.edits
    assert "unresolved" in reasons(plan)


def test_missing_fitted_node_position_is_named_in_the_graph_error(monkeypatch):
    resolve = core.selected_node_positions_for_config
    monkeypatch.setattr(core, 'selected_node_positions_for_config',
                        lambda *args: {n: point for n, point in resolve(*args).items() if n != 'n1'})
    plan, _ = planned(window_net())
    assert plan.graph_errors == [{'parts': ['net'], 'missingNodes': ['n1']}]
    assert not plan.edits


@pytest.mark.parametrize("header", [["id1:", "id2:"], ["id1:nodes", "id2:nodes"]])
@pytest.mark.parametrize("optional", [False, True])
def test_engine_discarded_beam_does_not_block_active_attachments(header, optional):
    documents = window_net()
    documents["obsolete_mount"] = {
        "slotType": "mount", "beams": [header, ["n1", "absent", {"optional": optional}]],
    }
    plan, context = planned(documents)
    assert set(plan.positions) == {"n1", "n2", "n3", "n4"}, reasons(plan)
    assert rewritten(plan, context)["beams"][2] == ["n1", "a_target"]
    assert "obsolete_mount" not in plan.required_parts
    assert plan.report()["inactiveSourceRows"] == [{
        "part": "obsolete_mount", "section": "beams", "index": 1, "missingNodes": ["absent"],
        "reason": "BeamNG discards this beam during required-link resolution.",
    }]
    source = context.part_body_index["obsolete_mount"][0]
    assert plan.rewrite("obsolete_mount", source) == source


def test_discarded_beam_cannot_supply_fixed_attachment_evidence():
    documents = window_net()
    documents["net"]["beams"] = [BEAM_HEADER, ["n1", "absent"], ["n1", "n2"]]
    plan, _ = planned(documents)
    assert not plan.positions
    assert "No fixed attachment evidence" in reasons(plan)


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


def fixed_receiver_net():
    documents = window_net()
    # 2026-12-02: The Sandero lid's lock and its fixed receiver coincide
    # when closed. Other nodes on the lid are braced to the same receiver.
    for node in documents["frame"]["nodes"][2:4]:
        node[2:] = [0.1, 0.1]
    door = documents["net"]
    door["beams"][2] = ["n2", "a"]
    door["controller"] = [["fileName"], ["advancedCouplerControl", {"name": "lidLatch"}]]
    door["lidLatch"] = {
        "couplerNodes": [
            ["cid1", "cid2", "autoCouplingLockRadius", "breakGroup"],
            ["a", "n1", 0.03, "a"],
        ],
        "soundNode:": ["a"],
        "openForceMagnitude": 2,
    }
    return documents


@pytest.mark.parametrize("mode", [core.MODE_MIRROR, core.MODE_TRANSLATE])
def test_moving_lid_rebinds_fixed_receiver_and_sound_in_exported_controller(mode):
    documents = fixed_receiver_net()
    offsets = {"net_mesh": 2} if mode == core.MODE_TRANSLATE else {}
    plan, context = planned(documents, modes={"net_mesh": mode}, magnitudes=offsets)
    assert set(plan.positions) == {"n1", "n2", "n3", "n4"}
    assert plan.required_parts == {"net"}
    result = rewritten(plan, context)
    expected = copy.deepcopy(documents["net"]["lidLatch"])
    expected["couplerNodes"][1][0] = "a_target"
    expected["soundNode:"] = ["a_target"]
    assert result["lidLatch"] == expected
    assert result["beams"][2] == ["n2", "a_target"]
    assert result["controller"] == documents["net"]["controller"]
    assert documents["frame"]["nodes"][3] == ["a_target", *plan.positions["n1"]]
    assert rewritten(plan, context, "frame") == documents["frame"]


def test_indexed_latch_keeps_clone_fragment_and_ignores_nested_names():
    documents = fixed_receiver_net()
    plan, _ = planned(documents)
    shadow = 'metadata = { /* author note */ "lidLatch": {"soundNode:": ["a"]} }'
    text = json.dumps({"net": documents["net"]})[:-2] + ',' + shadow + '}}'
    source = core.build_part_body_index({'doors.jbeam': text})['net'][0]
    physical = plan.rewrite('net', source)
    clone = core.clone_part_for_target(physical, 'net', core.HAND_RHD, 'net_rhd', {}, {}, {}, {}, {}, {})
    assert clone.lstrip().startswith('"net_rhd"')
    assert shadow in clone
    body = sjson.decode('{' + clone + '}')['net_rhd']
    assert body['lidLatch']['soundNode:'] == ['a_target']
    assert body['lidLatch']['couplerNodes'][1][:2] == ['a_target', 'n1']
    assert body['metadata']['lidLatch']['soundNode:'] == ['a']


def test_multipoint_latch_preserves_pair_order_force_nodes_and_stationary_controller():
    documents = fixed_receiver_net()
    door = documents["net"]
    door["lidLatch"] = {
        "groupType": "manualCloseMultiPoint",
        "couplerNodes": [
            ["cid1", "cid2", "forceCid1", "forceCid2"],
            ["n1", ["a", "b"], "n2", "c"],
            ["c", "n3", "b", "n4"],
        ],
        "soundNode:nodes": ["b"],
    }
    door["controller"].append(["advancedCouplerControl", {"name": "fixedLatch"}])
    door["fixedLatch"] = {"couplerNodes": [["cid1", "cid2"], ["a", "c"]], "soundNode:": ["b"]}
    plan, context = planned(documents)
    assert set(plan.positions) == {"n1", "n2", "n3", "n4"}
    result = rewritten(plan, context)
    assert result["lidLatch"]["couplerNodes"][1:] == [
        ["n1", ["a_target", "b_target"], "n2", "c_target"],
        ["c_target", "n3", "b_target", "n4"],
    ]
    assert result["lidLatch"]["soundNode:nodes"] == ["b_target"]
    assert result["fixedLatch"] == door["fixedLatch"]


@pytest.mark.parametrize("quoted", [True, False])
def test_only_part_level_latch_definition_changes(quoted):
    docs = fixed_receiver_net()
    door = docs["net"]
    latch = door.pop("lidLatch")
    door["information"] = {
        "shadow": {"lidLatch": {"couplerNodes": [["cid1", "cid2"], ["a", "b"]], "soundNode:": ["a"]}},
        "example": {"lidLatch": [["name"], ["unrelated"]]},
    }
    door["lidLatch"] = latch
    plan, context = planned(docs)
    source = context.part_body_index["net"][0]
    if not quoted:
        source = source.replace('"lidLatch":', "lidLatch:")
    result = sjson.decode(plan.rewrite("net", source))["net"]
    assert result["lidLatch"]["couplerNodes"][1] == ["a_target", "n1", 0.03, "a"]
    assert result["lidLatch"]["soundNode:"] == ["a_target"]
    assert result["information"] == door["information"]


def test_fixed_receiver_already_used_by_another_fitted_latch_is_preserved():
    docs = fixed_receiver_net()
    frame = docs["frame"]
    frame["controller"] = [["fileName"], ["advancedCouplerControl", {"name": "otherDoor"}]]
    frame["otherDoor"] = {"couplerNodes": [["cid1", "cid2"], ["a_target", "b_target"]]}
    plan, context = planned(docs)
    assert not plan.positions and not plan.edits
    assert "another latch" in reasons(plan)
    assert rewritten(plan, context) == docs["net"]
    assert rewritten(plan, context, "frame") == frame


def test_fixed_latch_uses_effective_inline_break_group_for_damage_coupling():
    docs = fixed_receiver_net()
    pair = docs["net"]["lidLatch"]["couplerNodes"][1]
    pair.append({"breakGroup": "source_damage"})
    docs["net"]["beams"][2].append({"breakGroup": "source_damage"})
    docs["frame"]["beams"] = [BEAM_HEADER, ["a", "b", {"breakGroup": "source_damage"}],
                              ["a_target", "b_target", {"breakGroup": "opposite_damage"}]]
    plan, context = planned(docs)
    assert not plan.positions and not plan.edits
    assert "coupler's breakGroup" in reasons(plan)
    assert rewritten(plan, context) == docs["net"]


@pytest.mark.parametrize("problem", [None, "missing", "ambiguous", "property_mismatch", "inexact", "unresolved_force"])
def test_controller_only_force_pin_requires_a_unique_exact_compatible_mount(problem):
    documents = fixed_receiver_net()
    nodes = documents["frame"]["nodes"]
    nodes.extend([["force_pin", 1.1, 0.1, 0.1], ["opposite_pin", -1.1, 0.1, 0.1]])
    table = documents["net"]["lidLatch"]["couplerNodes"]
    table[0].append("forceCid1")
    table[1].append("force_pin")
    if problem == "missing":
        nodes.pop()
    elif problem == "ambiguous":
        nodes.append(["another_pin", *nodes[-1][1:]])
    elif problem == "property_mismatch":
        nodes[-1].append({"nodeWeight": 5})
    elif problem == "inexact":
        nodes[-1][2] += 0.005
    elif problem == "unresolved_force":
        table[1][-1] = "missing_force_node"
    plan, context = planned(documents, symmetry_tolerance=0.1)
    if problem is None:
        assert rewritten(plan, context)["lidLatch"]["couplerNodes"][1][-1] == "opposite_pin"
        assert set(plan.positions) == {"n1", "n2", "n3", "n4"}
        return
    assert not plan.positions and not plan.edits
    assert rewritten(plan, context) == documents["net"]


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


@pytest.mark.parametrize('problem', [None, 'other_consumer', 'external_actuator'])
def test_actuator_base_with_chassis_braces_is_one_complete_assembly(problem):
    documents = window_net()
    net = documents['net']
    net['nodes'].extend([['base1', 1.05, .2, .2, {'group': ''}],
                         ['base2', 1.05, .3, .2, {'group': ''}]])
    net['beams'].extend([['base1', 'base2'], ['base1', 'n1'], ['base2', 'n2'],
                         ['base2', 'n3'], ['base1', 'a'], ['base2', 'b']])
    net['torsionHydros'] = [['id1:', 'id2:', 'id3:', 'id4:'],
                            ['n1', 'base1', 'base2', 'n2', {'factor': .2, 'inputSource': 'gear'}]]
    if problem == 'other_consumer':
        net['props'] = [['func', 'mesh', 'idRef:', 'idX:', 'idY:'],
                        ['constant', 'unmoved', 'base1', 'base2', 'n2']]
    elif problem == 'external_actuator':
        net['torsionHydros'].append(['base1', 'a', 'b', 'c', {'factor': .2, 'inputSource': 'gear'}])
    plan, context = planned(documents, modes={'net_mesh': core.MODE_TRANSLATE}, magnitudes={'net_mesh': 2})
    if problem:
        assert not plan.positions
    else:
        assert set(plan.positions) == {'n1', 'n2', 'n3', 'n4', 'base1', 'base2'}
        result = rewritten(plan, context)
        assert result['torsionHydros'] == net['torsionHydros']
        assert result['beams'][-2:] == [['base1', 'a_target'], ['base2', 'b_target']]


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


@pytest.mark.parametrize("problem", ["connectivity", "hydro", "bounded", "support_extent", "precompression_range", "too_far"])
def test_approximate_mounts_do_not_relax_mechanism_or_connectivity_checks(problem):
    documents = asymmetric_mounts()
    if problem == "connectivity":
        del documents["frame"]["beams"]
    elif problem == "hydro":
        documents["net"]["hydros"] = [BEAM_HEADER, ["n1", "a", {"inputSource": "latch"}]]
    elif problem == "bounded":
        # 2026-10-25: was |SUPPORT, which now remounts (see the test below).
        documents["net"]["beams"][2].append({"beamType": "|BOUNDED"})
    elif problem == "support_extent":
        documents["net"]["beams"][2].append({"beamType": "|SUPPORT", "beamLongExtent": 0.1})
    elif problem == "precompression_range":
        documents["net"]["beams"][2].append({"precompressionRange": .02})
    else:
        documents["frame"]["nodes"][3][2] = 0.21
    plan, _ = planned(documents)
    assert not plan.edits


def test_a_support_beam_remounts_like_an_ordinary_spring():
    # 2026-10-25: stage2.lua sets |SUPPORT as anisotropic with no expansion
    # stiffness; its beamLongBound is a ratio of the new rest length. The
    # Percheron blind-spot mirror braces onto the cab's off-mirror c21rr.
    documents = asymmetric_mounts()
    documents["net"]["beams"][2].append({"beamType": "|SUPPORT", "beamLongBound": 4})
    plan, context = planned(documents)
    assert rewritten(plan, context)["beams"][2][:2] == ["n1", "a_target"]
    evidence = next(d["attachments"] for d in plan.decisions if d["status"] == "fixed")
    assert evidence["changedMountingRows"] == [["net", "beams", 2]]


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


@pytest.mark.parametrize("controller", ["propAnimation/singleAxisLever", "propAnimation/hPattern", "propAnimation/sequentialLever"])
def test_shifter_sound_follows_its_moved_node(controller):
    documents = window_net()
    documents["net"]["controller"] = [["fileName"], [controller, {"name": "selector"}]]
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
    # 2026-10-25: was the ownership refusal; an excluded part's mesh is now
    # recorded as converted by its own path rather than as visual-only.
    assert [(d["meshes"], d["status"]) for d in plan.decisions] == [(["net_mesh"], "separate")]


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


def test_a_reflection_outranks_a_translation_riding_on_the_same_cage():
    # 2026-10-25: the Percheron dash cage carries the dashboard (Mirror) and
    # the gauges (Move) on one group; the cage follows the reflection.
    documents = window_net()
    documents["gauges"] = {"slotType": "gauges", "flexbodies": [["mesh", "[group]:"], ["gauge_mesh", ["net"]]]}
    plan, _ = planned(documents, modes={"net_mesh": core.MODE_MIRROR, "gauge_mesh": core.MODE_TRANSLATE},
                      magnitudes={"gauge_mesh": 1.5})
    assert plan.positions["n1"] == (-1, 0.1, 0.1)
    [gauge] = [d for d in plan.decisions if d["meshes"] == ["gauge_mesh"]]
    assert gauge["status"] == "visual-only"
    assert gauge["reason"] == jbeam_structures.RIDES_ON_MOVED_REASON


def test_an_untouched_consumer_still_holds_a_reflected_cage():
    documents = window_net()
    documents["trim"] = {"slotType": "trim", "flexbodies": [["mesh", "[group]:"], ["trim_mesh", ["net"]]]}
    plan, _ = planned(documents, modes={"net_mesh": core.MODE_MIRROR})
    assert not plan.positions
    assert jbeam_structures.SHARED_BINDING_REASON in reasons(plan)


def test_a_translated_structure_in_the_same_part_is_reflected_with_it():
    # 2026-10-25: the Percheron dashboard part also owns the steering column
    # (Move, from the wheel), beamed to its cage; both are reflected together.
    documents = window_net()
    net = documents["net"]
    net["nodes"].extend([{"group": "column"}, ["k1", 1, 0.2, 0.5], ["k2", 1, 0.25, 0.5], ["k3", 1, 0.2, 0.6]])
    net["beams"].extend([["k1", "n3"], ["k2", "n3"], ["k3", "n4"], ["k1", "k2"], ["k2", "k3"]])
    net["flexbodies"].append(["wheel_mesh", ["column"]])
    plan, _ = planned(documents, modes={"net_mesh": core.MODE_MIRROR, "wheel_mesh": core.MODE_TRANSLATE},
                      magnitudes={"wheel_mesh": 2.0})
    assert plan.positions["k2"] == (-1, 0.25, 0.5)
    [decision] = [d for d in plan.decisions if d["status"] == "fixed"]
    assert set(decision["meshes"]) == {"net_mesh", "wheel_mesh"}


@pytest.mark.parametrize("move,tolerance,status", [(0.3, 0.0, "visual-only"), (1.98, 0.03, "existing")])
def test_a_merged_move_mesh_must_validate_its_support(monkeypatch, move, tolerance, status):
    documents = window_net()
    net = documents["net"]
    points = [(1, 0.2, 0.5), (1, 0.25, 0.5), (1, 0.2, 0.6)]
    net["nodes"].extend([{"group": "column"}, *[[f"k{i}", *point] for i, point in enumerate(points)]])
    net["beams"].extend([["k0", "n3"], ["k1", "n3"], ["k2", "n4"], ["k0", "k1"], ["k1", "k2"]])
    net["flexbodies"].append(["wheel_mesh", ["column"]])
    measured = []

    def cloud(context, mesh, placement, max_points=350):
        measured.append(mesh)
        return points if mesh == "wheel_mesh" else None

    mock_surface_cloud(monkeypatch, cloud)
    plan, _ = planned(documents, modes={"net_mesh": core.MODE_MIRROR, "wheel_mesh": core.MODE_TRANSLATE},
                      magnitudes={"wheel_mesh": move}, symmetry_tolerance=tolerance)
    assert plan.positions["k1"] == (-1, 0.25, 0.5)
    assert "wheel_mesh" in measured
    [wheel] = [decision for decision in plan.decisions if "wheel_mesh" in decision["meshes"]]
    assert wheel["status"] == status
    if status == "visual-only":
        assert wheel["reason"] == jbeam_structures.RIDES_ON_MOVED_REASON
    else:
        assert wheel["supportChange"] == pytest.approx(0.02)


def test_a_collision_triangle_across_near_mirror_mounts_does_not_block():
    # 2026-10-25: stage2.lua/processTriangles stores no rest shape. The
    # Percheron cab's c21ll/c21rr sit 30.9 mm off mirror under the dash cage.
    documents = window_net()
    frame = documents["frame"]
    frame["nodes"][7] = ["c_target", -1, 0.52, 0]
    frame["beams"] = [BEAM_HEADER, ["a", "c"], ["b", "c"], ["a_target", "c_target"], ["b_target", "c_target"]]
    documents["net"]["triangles"].append(["n1", "a", "c"])
    plan, _ = planned(documents)
    assert plan.positions["n1"] == (-1, 0.1, 0.1)
    [decision] = [d for d in plan.decisions if d["status"] == "fixed"]
    anchors = {a["source"]: a for a in decision["attachments"]["anchors"]}
    assert anchors["c"]["target"] == "c_target"
    assert anchors["c"]["error"] == pytest.approx(0.02)


def rider_net(z=(-1, 0.3, 0.12)):
    # 2026-10-25: a Move mesh ("gauge") on a group that mixes the reflected
    # net with an untouched frame node; the net alone moves with its art.
    documents = window_net()
    documents["net"]["nodes"][1]["group"] = ["net", "wide"]
    documents["frame"]["nodes"].extend([{"group": ["frame", "wide"]}, ["z", *z]])
    documents["gauges"] = {"slotType": "gauges", "flexbodies": [["mesh", "[group]:"], ["gauge_mesh", ["wide"]]]}
    return documents


GAUGE_ART = [(1, 0.12, 0.1), (1, 0.3, 0.12), (1, 0.28, 0.3), (1, 0.1, 0.28)]


def planned_rider(monkeypatch, documents, art=GAUGE_ART, move=2.0, **options):
    mock_surface_cloud(monkeypatch,
                        lambda context, mesh, placement, max_points=350: art if mesh == "gauge_mesh" else None)
    return planned(documents, modes={"net_mesh": core.MODE_MIRROR, "gauge_mesh": core.MODE_TRANSLATE},
                   magnitudes={"gauge_mesh": move}, **options)


def test_a_rider_rebinds_onto_the_group_that_moved_with_its_art(monkeypatch):
    plan, context = planned_rider(monkeypatch, rider_net())
    [gauge] = [d for d in plan.decisions if d["meshes"] == ["gauge_mesh"]]
    assert gauge["status"] == "rebound"
    assert gauge["sourceGroups"] == ["wide"] and gauge["targetGroups"] == ["net"]
    assert "supportChange" not in gauge
    assert rewritten(plan, context, "gauges")["flexbodies"][1][1] == ["net"]


def test_a_rider_whose_own_group_moved_with_it_is_existing(monkeypatch):
    # The untouched node is never the nearest one, before or after.
    plan, _ = planned_rider(monkeypatch, rider_net(z=(1, 3, 3)))
    [gauge] = [d for d in plan.decisions if d["meshes"] == ["gauge_mesh"]]
    assert gauge["status"] == "existing"
    assert ("gauges", "flexbodies", 1) not in plan.edits


def test_a_rider_off_its_new_support_needs_the_tolerance(monkeypatch):
    # A 2.02 m Move lands the art 20 mm past the mirrored net: 8.3 mm of
    # support change on the net, 20 mm on its current group.
    documents = rider_net(z=(-1.02, 0.3, 0.12))
    plan, _ = planned_rider(monkeypatch, documents, move=2.02)
    [gauge] = [d for d in plan.decisions if d["meshes"] == ["gauge_mesh"]]
    assert gauge["status"] == "visual-only"
    assert gauge["reason"] == jbeam_structures.RIDES_ON_MOVED_REASON

    plan, _ = planned_rider(monkeypatch, documents, move=2.02, symmetry_tolerance=0.015)
    [gauge] = [d for d in plan.decisions if d["meshes"] == ["gauge_mesh"]]
    assert gauge["status"] == "rebound" and gauge["targetGroups"] == ["net"]
    assert gauge["supportChange"] == pytest.approx(0.0083, abs=1e-4)


def test_a_rider_is_not_rebound_onto_support_much_further_from_its_art(monkeypatch):
    documents = rider_net()
    documents["net"]["nodes"] = [NODE_HEADER, {"group": ["net", "wide"], "nodeWeight": 0.1, "selfCollision": False},
                                 ["n1", 1, 0.1, 0.1], ["n2", 1, 0.3, 0.1], ["n3", 1, 0.3, 0.3], ["n4", 1, 0.1, 0.3]]
    # The far-side node is the gauge's nearest support before conversion;
    # the net sits well over 110% as far away.
    documents["frame"]["nodes"][-1] = ["z", 1, 0.2, 0.2]
    plan, _ = planned_rider(monkeypatch, documents, art=[(1, 0.2, 0.21)])
    [gauge] = [d for d in plan.decisions if d["meshes"] == ["gauge_mesh"]]
    assert gauge["status"] == "visual-only"


def test_a_rider_inside_the_tolerance_still_takes_a_better_fitting_group(monkeypatch):
    # 2026-10-25: the Percheron shift base fits its dash group within 50 mm
    # (22.7 mm) but its console moved with it exactly.
    plan, _ = planned_rider(monkeypatch, rider_net(), symmetry_tolerance=0.05)
    [gauge] = [d for d in plan.decisions if d["meshes"] == ["gauge_mesh"]]
    assert gauge["status"] == "rebound" and gauge["targetGroups"] == ["net"]
