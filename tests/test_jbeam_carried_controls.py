"""2026-11-14: Moved controls retain their mechanism on a mirrored carrier."""

import copy

import numpy as np
import pytest
from test_jbeam_structures import (
    context_for,
    mock_surface_cloud,
    planned,
    rewritten,
    window_net,
)

from beamxp import hand_drive_core as core
from beamxp.jbeam_structure_actuators import (
    reoriented_reference_arm,
    reversed_reference_arm,
)
from beamxp.jbeam_structure_assemblies import recover_assemblies
from beamxp.jbeam_structures import StructurePlan
from beamxp.source_structure_cache import source_graph_for_selection
from scripts.check_jbeam_structures import compare, snapshot


@pytest.mark.parametrize("move,shared,expected", [(-1.48, False, {"x", "y"}), (-1.4, False, set()),
                                                (-1.48, True, set())])
def test_translated_steering_wheel_requires_a_coincident_hub_and_private_basis(move, shared, expected):
    from types import SimpleNamespace

    from beamxp.jbeam_structure_assemblies import _carried_steering_frame

    nodes = {n: SimpleNamespace(part="column", editable=True, position=(x, y, z), groups=()) for n, x, y, z in
             [("hub", .74, 0, 0), ("x", .82, .02, 0), ("y", .74, .02, .1)]}
    prop = SimpleNamespace(section="props", refs=("hub", "x", "y"),
                           effective={"func": "steering", "idRef:": "hub", "mesh": "rim"})
    consumers = {"x": {"rim", "other"} if shared else {"rim"}, "y": {"rim"}}
    assert _carried_steering_frame([prop], nodes, {"hub"}, (-1, 0), lambda m: (1, move),
                                   {"hub": {"x", "y"}}, consumers, set()) == expected


def frame():
    source = np.array([[1.654, -3.292, 3.197], [1.464, -3.259, 3.2],
                       [1.464, -3.451, 2.921], [1.124, -3.396, 3.04]])
    target = source.copy()
    target[:3, 0] -= 2.928
    target[3, 0] *= -1
    return source, target


def test_oblique_reference_preserves_leverage_and_signed_response():
    source, target = frame()
    assert not reversed_reference_arm("torsionHydros", source, target)
    assert reoriented_reference_arm("torsionHydros", source, target)
    axis = source[2] - source[1]
    axis /= np.linalg.norm(axis)
    def angle(points, rotation):
        arm, ref = points[0] - points[1], points[3] - points[2]
        arm -= axis * np.dot(axis, arm)
        arm = arm * np.cos(rotation) + np.cross(axis, arm) * np.sin(rotation)
        return np.arctan2(np.dot(axis, np.cross(ref, arm)), np.dot(ref, arm))
    for rotation in np.linspace(-1, 1, 41):
        responses = [angle(points, rotation) - angle(points, 0) for points in (source, target)]
        assert np.sin(responses[0]) == pytest.approx(np.sin(responses[1]), abs=1e-12)
        assert np.cos(responses[0]) == pytest.approx(np.cos(responses[1]), abs=1e-12)
    for a, b in [(0, 1), (0, 2), (1, 2), (2, 3)]:
        assert np.linalg.norm(source[a] - source[b]) == pytest.approx(np.linalg.norm(target[a] - target[b]))


@pytest.mark.parametrize("node", range(4))
def test_stretched_oblique_frame_is_rejected(node):
    source, target = frame()
    target[node, 2] += .001
    assert not reoriented_reference_arm("torsionHydros", source, target)


def test_other_constraint_or_degenerate_reference_is_rejected():
    source, target = frame()
    assert not reoriented_reference_arm("torsionbars", source, target)
    source[3] = source[2] + (source[2] - source[1])
    assert not reoriented_reference_arm("torsionHydros", source, target)


def carrier():
    source, _ = frame()
    return {"frame": window_net()["frame"], "carrier": {
        "slotType": "carrier",
        "nodes": [["id", "posX", "posY", "posZ"], {"nodeWeight": 1},
                  ["arm", *source[0]],
                  ["pivot", *source[1], {"group": "column"}],
                  ["axis", *source[2], {"group": "column"}],
                  ["reference", *source[3], {"group": "cage"}],
                  ["brace", 1.2, -3.6, 3.5, {"group": "cage"}],
                  ["base", 1.3, -3.8, 3.1, {"group": "cage"}]],
        "flexbodies": [["mesh", "[group]:"], ["cab", ["cage"]], ["column", ["column"]]],
        "props": [["func", "mesh", "idRef:", "idX:", "idY:", "rotation", "translation"],
                  ["turnsignal", "lever", "axis", "brace", "pivot", {}, {}]],
        "beams": [["id1:", "id2:"], {"beamSpring": 100, "beamDamp": 1},
                  ["reference", "brace"], ["brace", "base"], ["base", "reference"],
                  ["reference", "a"], ["brace", "b"], ["base", "c"],
                  ["pivot", "reference"], ["axis", "reference"], ["pivot", "axis"],
                  ["arm", "pivot"], ["arm", "axis"]],
        "torsionHydros": [["id1:", "id2:", "id3:", "id4:"],
                          ["arm", "pivot", "axis", "reference", {"inputSource": "turnsignal", "factor": -.18,
                                                                  "spring": 100, "damp": 1, "strength": 1000}]],
        "triggers2": [["id", "idRef:", "idX:", "idY:"],
                      ["control", "pivot", "arm", "axis", {"type": "sphere", "size": .025}]],
    }}


def plan_carrier(monkeypatch, documents, **options):
    source, _ = frame()
    context, selected = context_for(documents)
    positions = core.selected_node_positions_for_config(context, "config")
    nodes, rows, docs, repeated, unreadable = source_graph_for_selection(core, context, selected, positions)
    assert not unreadable
    plan = StructurePlan(before_positions=positions, decisions=[
        {"meshes": ["cab"], "status": "visual-only", "reason": "Unresolved carrier attachment."}])
    transforms = {"cab": (-1, 0), "column": (1, -2.928592), "lever": (1, -2.928592)}
    recover_assemblies(core, nodes, rows, docs, repeated, plan, transforms.get,
                       lambda row, **kwargs: source[1:3] if row.effective.get("mesh") == "column" else source[3:],
                       options.get("excluded_parts", ()), [], {}, tolerance=.01)
    return plan, context


def test_control_frame_and_carrier_are_accepted_together(monkeypatch):
    documents = carrier()
    plan, context = plan_carrier(monkeypatch, documents)
    _, target = frame()
    for index, node in enumerate(("arm", "pivot", "axis", "reference")):
        assert plan.positions[node] == pytest.approx(target[index])
    output = rewritten(plan, context, "carrier")
    assert output["torsionHydros"] == documents["carrier"]["torsionHydros"]
    evidence = [c for d in plan.decisions for c in d.get("attachments", {}).get("constraints", [])]
    assert any(c.get("referenceArmReoriented") for c in evidence)
    assert output["triggers2"] == documents["carrier"]["triggers2"]
    for node in output["triggers2"][1][1:4]:
        assert np.asarray(plan.positions[node]) - plan.before_positions[node] == pytest.approx((-2.928, 0, 0))


@pytest.mark.parametrize("damage", [None, "lever_length", "axis_projection", "actuation_sign"])
def test_exported_control_geometry_is_independently_checked(monkeypatch, damage):
    documents = carrier()
    plan, context = plan_carrier(monkeypatch, documents)
    emitted = {part: rewritten(plan, context, part) for part in documents}
    def native_snapshot(parts):
        loaded, selected = context_for(parts)
        selected["parts"] = list(parts)
        loaded.part_body_index = {name: (body[1:-1], path) for name, (body, path) in loaded.part_body_index.items()}
        return snapshot(core, loaded, "config")
    source = native_snapshot(documents)
    if damage == "lever_length":
        emitted["carrier"]["nodes"][2][1] += .001
    elif damage == "axis_projection":
        emitted["carrier"]["nodes"][5][2] += .001
    elif damage == "actuation_sign":
        emitted["carrier"]["torsionHydros"][1][4]["factor"] *= -1
    actual = native_snapshot(emitted)
    baseline = {"sourceConfig": "config", "sourceZip": "synthetic.zip", "original": source,
                "plan": {}, "files": {}, "generated": source}
    current = {**baseline, "generated": actual,
               "structureFixes": {"configs": {"config": {"candidates": plan.decisions}}}}
    check = compare(baseline, current)
    assert bool(check["constraintLengthViolations"]) == (damage in {"lever_length", "axis_projection"})
    assert bool(any(check["constraintRowViolations"].values())) == (damage == "actuation_sign")
    # 2026-11-14: The trigger frame has translated without changing shape.
    translated = copy.deepcopy(source["triggers"])
    for instances in translated.values():
        for corners in instances:
            for point in corners:
                point[0] -= 2.928
    if damage is None:
        key = "carrier/triggers2/control"
        assert np.asarray(actual["triggers"][key]) == pytest.approx(np.asarray(translated[key]))


@pytest.mark.parametrize("problem", ["other_control", "other_brace", "unknown_consumer", "stationary_consumer",
                                     "skew_axis", "other_owner", "excluded", "wrong_displacement"])
def test_control_fallback_keeps_dependency_guards(monkeypatch, problem):
    documents = carrier()
    part = documents["carrier"]
    options = {}
    if problem == "other_control":
        part["props"][1][0] = "unrelated"
    elif problem == "other_brace":
        part["beams"].append(["arm", "brace"])
    elif problem == "unknown_consumer":
        part["unrecognisedController"] = {"node": "pivot"}
    elif problem == "stationary_consumer":
        part["flexbodies"].append(["cover", ["column"]])
    elif problem == "skew_axis":
        part["nodes"][4][1] += .001
    elif problem == "other_owner":
        documents["other"] = {"slotType": "other", "props": part.pop("props")}
    elif problem == "excluded":
        options["excluded_parts"] = {"carrier"}
    else:
        part["nodes"][3][1] += .1
        part["nodes"][4][1] += .1
    plan, _ = plan_carrier(monkeypatch, documents, **options)
    assert not any(c.get("referenceArmReoriented") for d in plan.decisions
                   for c in d.get("attachments", {}).get("constraints", []))


def test_already_valid_control_plan_remains_on_original_path(monkeypatch):
    source, _ = frame()
    mock_surface_cloud(monkeypatch, lambda ctx, mesh, *args, **kwargs:
                       source[1:3].tolist() if mesh == "column" else [source[3].tolist()])
    plan, _ = planned(carrier(), modes={"cab": core.MODE_MIRROR, "column": core.MODE_TRANSLATE,
                                       "lever": core.MODE_TRANSLATE},
                      magnitudes={"column": 2.928592, "lever": 2.928592}, symmetry_tolerance=.01)
    assert plan.positions["arm"] == pytest.approx((-1.654, -3.292, 3.197))
    assert not any(c.get("referenceArmReoriented") for d in plan.decisions
                   for c in d.get("attachments", {}).get("constraints", []))
