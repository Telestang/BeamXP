import json
import math
from collections import Counter

import pytest

from beamxp import hand_drive_core as core
from beamxp.core import sjson
from beamxp.jbeam_structure_visuals import preserve_structure_visuals
from beamxp.jbeam_structures import _table_rows, plan_jbeam_structures
from scripts.check_jbeam_structures import compare, rail_constraint_snapshots
from tests.test_jbeam_structures import NODE_HEADER, context_for, rewritten


def selector():
    return {
        "floor": {"slotType": "main", "nodes": [NODE_HEADER, ["end", -.33, 0, 0], ["other", .33, 0, 0],
                                               ["back", -.33, .5, 0]]},
        "lever": {
            "slotType": "control", "nodes": [NODE_HEADER, ["pin", 0, 0, 0]],
            "controller": [["fileName"], ["propAnimation/dualAxisLever", {"name": "selector"}]],
            "selector": {"moveSoundNode:": ["pin"], "electricsNameXAxis": "across", "electricsNameYAxis": "along"},
            "rails": {"track": {"links:": ["end", "other"], "capped": True}},
            "slidenodes": [["id:", "railName"], ["pin", "track"]],
            "hydros": [["id1:", "id2:"], ["end", "pin", {"inputSource": "across", "factor": -.065}]],
            "props": [["func", "mesh", "idRef:", "idX:", "idY:", "baseRotation", "rotation", "translation",
                       "min", "max", "offset", "multiplier"],
                      ["along", "handle", "end", "pin", "back", {"x": 87}, {}, {"y": -.06}, -2, 2, -1, 1]],
        },
    }


def plan(doc, move=.068):
    ctx, selected = context_for(doc)
    ctx.mesh_pivots["handle"] = (.04, -.15, .15)
    return plan_jbeam_structures(core, ctx, "config", selected, {"handle": core.MODE_TRANSLATE},
                                 {"handle": move}, core.HAND_RHD), ctx


@pytest.mark.parametrize("absolute", [False, True])
def test_slider_moves_with_the_same_signed_travel_and_rates(absolute):
    doc = selector()
    hydro = doc["lever"]["hydros"][1][-1]
    if absolute:
        hydro["extentFactor"] = -.02145
    hydro["outRate"] = 1.2
    result, ctx = plan(doc)
    assert result.positions == {"pin": (-.068, 0, 0)}
    evidence, = [d["attachments"]["sliderTravel"] for d in result.decisions if d["status"] == "fixed"]
    assert evidence["strokeEachWay"] == pytest.approx(.02145)
    assert evidence["axisWeight"] == pytest.approx(.37/.33)
    output = rewritten(result, ctx, "lever")
    opts = output["hydros"][1][-1]
    assert (opts["extentFactor"] if absolute else opts["factor"]*.262) == pytest.approx(-.02145)
    for key, rate in (("inRate", 2), ("outRate", 1.2), ("autoCenterRate", 2)):
        assert opts[key]*.262 == pytest.approx(rate*.33)
    for section in ("rails", "slidenodes", "selector"):
        assert output[section] == doc["lever"][section]
    # 2026-11-29: The visual conversion writes its desired rest pivot before the physical
    # pass. Verify the complete emitted frame at rest and under lateral input.
    output["props"][1].append({"baseTranslationGlobal": {"x": -.028, "y": -.15, "z": .15}})
    before = result.before_positions
    after = {**before, **result.positions}
    body = preserve_structure_visuals(core, json.dumps({"lever": output}), before, after,
                                      slider_frames={tuple(evidence["frame"]): evidence["axisWeight"]})
    row = json.dumps(sjson.decode(body)["lever"]["props"][1])
    for x in (-.02145, 0, .02145):
        frame = {**after, "pin": (after["pin"][0]+x, 0, 0)}
        mat = core.prop_row_world_matrix(row, frame, (0, 0, 0))
        assert [mat[i][3] for i in range(3)] == pytest.approx((-.028 + .37/.33*x, -.15, .15))


@pytest.mark.parametrize("failure", ["rail end", "extra slider", "extra beam", "skew", "different channel",
                                     "preload", "variable rate", "rigid prop", "other node consumer"])
def test_unproven_slider_is_left_for_review(failure):
    doc = selector()
    lever = doc["lever"]
    move = .325 if failure == "rail end" else .068
    if failure == "extra slider":
        lever["slidenodes"].append(["back", "track"])
    elif failure == "extra beam":
        lever["beams"] = [["id1:", "id2:"], ["pin", "back"]]
    elif failure == "skew":
        doc["floor"]["nodes"][2][2] = .015
    elif failure == "different channel":
        lever["selector"]["electricsNameXAxis"] = "unused"
    elif failure == "preload":
        lever["hydros"][1][-1]["precompressionRange"] = .001
    elif failure == "variable rate":
        lever["hydros"][1][-1]["inRate"] = "$rate"
    elif failure == "rigid prop":
        lever["props"][1].append({"baseTranslationGlobalRigid": {"x": .04}})
    elif failure == "other node consumer":
        lever["selector"]["otherNode:"] = ["pin"]
    result, _ = plan(doc, move)
    assert not result.positions and not result.edits
    assert any(d["status"] == "visual-only" and "handle" in d["meshes"] for d in result.decisions)


def test_export_checker_measures_slider_travel_independently_of_the_plan():
    doc = selector()
    result, ctx = plan(doc)
    converted = rewritten(result, ctx, "lever")

    def capture(part, nodes):
        slider = next(_table_rows(part["slidenodes"]))[-1]
        rows = rail_constraint_snapshots([("lever", "rails", "track", part["rails"]["track"]),
                                          ("lever", "slidenodes", None, slider)], nodes, Counter())
        hydro = next(_table_rows(part["hydros"]))[-1]
        ends = [hydro["id1:"], hydro["id2:"]]
        rows.append({"part": "lever", "section": "hydros", "nodes": ends,
                     "options": {k: v for k, v in hydro.items() if k not in ("id1:", "id2:")},
                     "distances": [math.dist(*(nodes[n] for n in ends))]})
        return {"sourceConfig": "test", "sourceZip": "vehicle.zip", "plan": {}, "original": {}, "files": {},
                "structureFixes": {"configs": {"test": result.report()}},
                "generated": {"nodes": nodes, "constraints": rows, "placements": {}, "triggers": {},
                              "unresolvedNodeReferences": []}}

    stock = capture(doc["lever"], result.before_positions)
    after = {**result.before_positions, **result.positions}
    assert not compare(stock, capture(converted, after))["constraintLengthViolations"]
    converted["hydros"][1][-1]["inRate"] = 2
    proof = next(d["attachments"] for d in result.decisions if d["status"] == "fixed")
    next(c for c in proof["constraints"] if c["section"] == "hydros")["optionUpdates"]["inRate"] = 2
    assert compare(stock, capture(converted, after))["constraintLengthViolations"]
