from __future__ import annotations

import math

import pytest
from test_jbeam_structures import BEAM_HEADER, NODE_HEADER, planned, rewritten

from beamxp import hand_drive_core as core


def connected_assemblies():
    return {
        "frame": {"slotType": "main", "nodes": [NODE_HEADER, {"nodeWeight": 20, "group": "frame"},
                                                       ["f", 1, 0, 0], ["f_target", -1, 0, 0]],
                  "flexbodies": [["mesh", "[group]:"], ["frame_mesh", ["frame"]]]},
        "first": {"slotType": "first", "nodes": [NODE_HEADER, {"nodeWeight": 1, "group": "first"},
                                                       ["a1", .8, .2, .1], ["a2", .9, .4, .1], ["a3", .8, .2, .3]],
                  "flexbodies": [["mesh", "[group]:"], ["first_mesh", ["first"]]],
                  "beams": [BEAM_HEADER, {"beamSpring": 1000, "beamDamp": 10},
                            ["a1", "a2"], ["a2", "a3"], ["a3", "a1"], ["a1", "f"]]},
        "second": {"slotType": "second", "nodes": [NODE_HEADER, {"nodeWeight": 2, "group": "second"},
                                                         ["b1", .4, .5, .1], ["b2", .5, .5, .1], ["b3", .4, .5, .3]],
                   "flexbodies": [["mesh", "[group]:"], ["second_mesh", ["second"]]],
                   "beams": [BEAM_HEADER, {"beamSpring": 1000, "beamDamp": 10},
                             ["b1", "b2"], ["b2", "b3"], ["b3", "b1"], ["b1", "f"], ["a1", "b1"]]},
    }


def plan_connected(documents, delta=.9):
    return planned(documents, modes={"first_mesh": core.MODE_MIRROR, "second_mesh": core.MODE_TRANSLATE},
                   magnitudes={"second_mesh": delta})


def test_connected_assemblies_keep_their_distinct_transforms_and_shared_brace():
    documents = connected_assemblies()
    plan, context = plan_connected(documents)
    assert set(plan.positions) == {"a1", "a2", "a3", "b1", "b2", "b3"}
    assert plan.positions["a1"] == (-.8, .2, .1)
    assert plan.positions["b1"] == (-.5, .5, .1)
    assert plan.positions["b2"] == (-.4, .5, .1)
    second = rewritten(plan, context, "second")
    assert second["beams"][-1] == ["a1", "b1"]
    assert second["beams"][-2] == ["b1", "f_target"]
    assert second["beams"][1:5] == documents["second"]["beams"][1:5]
    fixed = [d for d in plan.decisions if d["status"] == "fixed"]
    assert len(fixed) == 2
    for decision in fixed:
        evidence = decision["attachments"]
        assert set(evidence["coordinatedNodes"]) == set(plan.positions)
        brace = next(b for b in evidence["mountingBeams"] if b["sourceNodes"] == ["a1", "b1"])
        assert brace["targetNodes"] == ["a1", "b1"]
        assert brace["beforeLength"] == pytest.approx(.5)
        assert brace["afterLength"] == pytest.approx(math.sqrt(.18))


@pytest.mark.parametrize("problem", ["bounded", "absolute_preload", "preload", "actuator", "surface", "unknown_controller", "ungrounded"])
def test_incomplete_or_unsupported_connected_assemblies_do_not_move_partially(problem):
    documents = connected_assemblies()
    delta = .9
    if problem == "bounded":
        documents["second"]["beams"][-1].append({"beamType": "|BOUNDED"})
    elif problem == "absolute_preload":
        documents["second"]["beams"][-1].append({"beamPrecompressionRange": .1})
    elif problem == "preload":
        documents["second"]["beams"][-1].append({"beamPrecompression": .5})
        delta = 1.3
    elif problem == "actuator":
        documents["second"]["hydros"] = [BEAM_HEADER, ["a1", "b1", {"factor": .1}]]
    elif problem == "surface":
        documents["second"]["triangles"] = [["id1:", "id2:", "id3:"], ["a1", "b1", "b2"]]
    elif problem == "unknown_controller":
        documents["second"]["unknownController"] = {"axisNode": "b1"}
    else:
        documents["first"]["beams"].pop()
        documents["second"]["beams"].pop(-2)
    plan, _ = plan_connected(documents, delta)
    assert not plan.positions
    assert not plan.edits


def test_multiple_moving_anchors_keep_node_ids_without_collapsing_them():
    documents = connected_assemblies()
    documents["second"]["beams"].append(["a2", "b2"])
    plan, context = plan_connected(documents)
    assert len(plan.positions) == 6
    assert rewritten(plan, context, "second")["beams"][-2:] == [["a1", "b1"], ["a2", "b2"]]
