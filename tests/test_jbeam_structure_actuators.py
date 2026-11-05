"""2026-11-02: A moved stalk must keep its axis and signed angular response."""

import copy

import numpy as np
import pytest
from test_jbeam_structures import mock_surface_cloud, planned, rewritten

from beamxp import hand_drive_core as core
from beamxp.jbeam_structure_actuators import reversed_reference_arm
from scripts.check_jbeam_structures import compare


def frame():
    source = np.array([[.592, -.036, 1.061], [.395, .012, 1.081],
                       [.395, -.105, 1.029], [0, -.105, 1.029]])
    target = source.copy()
    target[:3, 0] -= .79
    return source, target


def test_opposite_reference_preserves_axis_leverage_and_relative_angle():
    source, target = frame()
    assert reversed_reference_arm("torsionHydros", source, target)
    axis = source[2] - source[1]
    axis /= np.linalg.norm(axis)
    def angle(points, rotation):
        arm = points[0] - points[1]
        arm -= axis * np.dot(axis, arm)
        arm = arm * np.cos(rotation) + np.cross(axis, arm) * np.sin(rotation)
        reference = points[3] - points[2]
        return np.arctan2(np.dot(axis, np.cross(reference, arm)), np.dot(reference, arm))
    def wrap(value):
        return np.arctan2(np.sin(value), np.cos(value))
    for rotation in np.linspace(-.3, .3, 31):
        assert wrap(angle(source, rotation) - angle(source, 0)) == pytest.approx(
            wrap(angle(target, rotation) - angle(target, 0)), abs=1e-12)
        assert np.linalg.norm(source[0] - source[1]) == pytest.approx(np.linalg.norm(target[0] - target[1]))
        assert np.linalg.norm(source[3] - source[2]) == pytest.approx(np.linalg.norm(target[3] - target[2]))


@pytest.mark.parametrize("node", range(4))
def test_stretched_or_skewed_frames_are_rejected(node):
    source, target = frame()
    target[node, 2] += .001
    assert not reversed_reference_arm("torsionHydros", source, target)


def test_other_constraints_and_degenerate_frames_are_rejected():
    source, target = frame()
    assert not reversed_reference_arm("torsionbars", source, target)
    source[0] = source[1]
    assert not reversed_reference_arm("torsionHydros", source, target)


def column_fixture():
    return {
        "frame": {"slotType": "main", "nodes": [
            ["id", "posX", "posY", "posZ"], {"nodeWeight": 1},
            ["brace", .395, -.2, 1], ["opposite", -.395, -.2, 1],
            ["p", 1, 0, 0], ["x", -1, 0, 0], ["y", 1, 1, 0]],
        },
        "column": {"slotType": "column", "nodes": [
            ["id", "posX", "posY", "posZ"], {"group": "dash", "nodeWeight": 1},
            ["left", .395, -.105, 1.029], ["right", -.395, -.105, 1.029],
            ["centre", 0, -.105, 1.029], ["pivot", .395, .012, 1.081],
            ["arm", .592, -.036, 1.061, {"group": ""}]],
            "flexbodies": [["mesh", "[group]:"], ["dashboard", ["dash"]], ["console", ["dash"]]],
            "props": [["func", "mesh", "idRef:", "idX:", "idY:", "rotation", "translation"],
                      ["turnsignal", "lever", "p", "x", "y", {}, {}]],
            "beams": [["id1:", "id2:"], {"beamSpring": 100, "beamDamp": 1},
                      ["pivot", "left"], ["pivot", "centre"], ["arm", "pivot"], ["arm", "left"]],
            "torsionbars": [["id1:", "id2:", "id3:", "id4:"],
                            ["pivot", "left", "centre", "brace", {"spring": 20000}]],
            "torsionHydros": [["id1:", "id2:", "id3:", "id4:"],
                              ["arm", "pivot", "left", "centre", {"inputSource": "turnsignal", "factor": -.15, "spring": 100}]],
            "triggers2": [["id", "idRef:", "idX:", "idY:"],
                          ["control", "pivot", "arm", "left", {"type": "sphere", "size": .025}],
                          ["dashboard_switch", "left", "centre", "pivot", {"type": "sphere", "size": .025}]],
        },
    }


def test_column_and_moved_control_are_planned_atomically(monkeypatch):
    mock_surface_cloud(monkeypatch, lambda context, mesh, *args, **kwargs:
                       [(.395, .012, 1.081)] if mesh == "dashboard" else [(0, -.105, 1.029)])
    documents = column_fixture()
    plan, context = planned(documents, modes={"dashboard": core.MODE_MIRROR, "lever": core.MODE_TRANSLATE},
                            magnitudes={"lever": .79})
    assert plan.positions["pivot"] == pytest.approx((-.395, .012, 1.081))
    assert plan.positions["arm"] == pytest.approx((-.198, -.036, 1.061))
    output = rewritten(plan, context, "column")
    assert output["torsionHydros"][1] == ["arm", "pivot", "right", "centre", documents["column"]["torsionHydros"][1][4]]
    assert output["beams"][-1][:2] == ["arm", "right"]
    fixed = next(d for d in plan.decisions if d["status"] == "fixed")
    assert fixed["attachments"]["triggerFrames"]
    assert any(c.get("referenceArmReversed") for c in fixed["attachments"]["constraints"])


@pytest.mark.parametrize("problem", ["different_control", "other_brace", "unknown_consumer", "skew_reference"])
def test_column_refuses_unproven_control_dependencies(monkeypatch, problem):
    mock_surface_cloud(monkeypatch, lambda context, mesh, *args, **kwargs:
                       [(.395, .012, 1.081)] if mesh == "dashboard" else [(0, -.105, 1.029)])
    documents = column_fixture()
    if problem == "different_control":
        documents["column"]["props"][1][0] = "unrelated"
    elif problem == "other_brace":
        documents["column"]["beams"].append(["arm", "brace"])
    elif problem == "unknown_consumer":
        documents["column"]["unknownController"] = {"anchor": "arm"}
    else:
        documents["column"]["nodes"][4][2] += .01
    plan, _ = planned(documents, modes={"dashboard": core.MODE_MIRROR, "lever": core.MODE_TRANSLATE},
                      magnitudes={"lever": .79})
    assert not any(c.get("referenceArmReversed") for d in plan.decisions
                   for c in d.get("attachments", {}).get("constraints", []))
    if "arm" in plan.positions:
        assert plan.positions["arm"][0] != pytest.approx(-.198)


def test_regression_compares_trigger_corner_multisets_without_hiding_displacement():
    corners = [[x, y, z] for x in (-1, 1) for y in (-2, 2) for z in (-3, 3)]
    baseline = {"sourceConfig": "test", "sourceZip": "test.zip", "original": {}, "plan": {}, "files": {},
                "generated": {"nodes": {}, "placements": {}, "unresolvedNodeReferences": [], "constraints": [],
                              "triggers": {"control": [corners]}}}
    current = copy.deepcopy(baseline)
    current["generated"]["triggers"]["control"][0].reverse()
    assert not compare(baseline, current)["changedTriggerShapes"]
    current["generated"]["triggers"]["control"][0][0][0] += .001
    assert compare(baseline, current)["changedTriggerShapes"] == ["control"]
